"""STAND-IN geometry source until our photos-only predictor [B] is trained.

Produces what [B] will produce: per-camera, per-pixel (strided) depth -> Gaussians coloured by the camera,
with a static/dynamic label, track id and velocity. Depth: latest LiDAR sweep projected into each camera,
densified by inverse-depth interpolation between beams (exact for planes; gated at depth edges), walls
extended upward to the sky line. Static/dynamic + velocity: ground-truth 3D boxes. Strictly causal, but
LiDAR + GT boxes don't exist on Tesla footage; these outputs are the supervision targets for [B].
"""

from __future__ import annotations

from dataclasses import dataclass

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import os

import torch
import torch.nn.functional as F

from rv.data.harness import FrameSet, ReplayHarness
from rv.geometry.se3 import quat_to_rot
from rv.splat.stream_map import Gaussians

DYNAMIC_CATEGORIES = {
    "REGULAR_VEHICLE", "LARGE_VEHICLE", "BUS", "BOX_TRUCK", "TRUCK", "TRUCK_CAB", "VEHICULAR_TRAILER",
    "ARTICULATED_BUS", "SCHOOL_BUS", "MOTORCYCLE", "MOTORCYCLIST", "BICYCLE", "BICYCLIST", "PEDESTRIAN",
    "WHEELCHAIR", "STROLLER", "DOG", "WHEELED_DEVICE", "WHEELED_RIDER",
}
DEFORMABLE = {"PEDESTRIAN", "BICYCLIST", "MOTORCYCLIST", "WHEELED_RIDER", "DOG", "STROLLER", "WHEELCHAIR"}
BIG = 1e6
_POOL = ThreadPoolExecutor(max_workers=8)


def _t(x, dev, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=dev)


@dataclass
class Boxes:
    """Moving boxes in world coordinates at time t_ref (seconds)."""

    uuids: list[str]
    deformable: torch.Tensor  # B bool (pedestrians etc.: short memory)
    c: torch.Tensor  # B x 3
    R: torch.Tensor  # B x 3 x 3 (box -> world)
    half: torch.Tensor  # B x 3
    v: torch.Tensor  # B x 3
    t_ref: float
    w: torch.Tensor | None = None  # B yaw rate (rad/s, about world z): turning cars

    def __len__(self) -> int:
        return len(self.uuids)

    def near_mask(self, p: torch.Tensor, t: float, cell: float = 0.5) -> torch.Tensor:
        """Cheap BEV pre-filter: points in coarse grid cells touched by any (padded, advected) box."""
        dev = p.device
        c = self.c + self.v * (t - self.t_ref)
        r = (self.half[:, :2].norm(dim=1) + 3.0)  # circumscribed radius + margin (>= the 0.7 m shadow zone)
        n = int(torch.ceil(r.max() / cell).item()) if len(self) else 0
        g = torch.arange(-n, n + 1, device=dev)
        off = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(-1, 2)  # K x 2
        cc = torch.floor(c[:, :2] / cell).long()
        cells = cc[:, None] + off[None]  # B x K x 2
        inside = (off[None].float() * cell).norm(dim=-1) <= r[:, None] + cell
        cells = cells[inside]
        key = lambda ij: (ij[:, 0] + (1 << 20)) * (1 << 21) + (ij[:, 1] + (1 << 20))  # noqa: E731
        ks = torch.unique(key(cells))
        kp = key(torch.floor(p[:, :2] / cell).long())
        pos = torch.searchsorted(ks, kp).clamp(max=ks.numel() - 1)
        return ks[pos] == kp

    def label(self, p: torch.Tensor, t, prefilter: bool = True, margin: float = 0.15, ground: bool = False) -> torch.Tensor:
        """Box index for each world point observed at time t (float or per-point tensor), -1 if none.

        margin: horizontal padding (m). ground=False skips the bottom 12 cm (road under the object);
        ground=True includes it and 30 cm below (the object's shadow/contact zone)."""
        idx = torch.full((p.shape[0],), -1, dtype=torch.long, device=p.device)
        if len(self) == 0 or p.shape[0] == 0:
            return idx
        if prefilter and p.shape[0] > 100_000:  # pre-filter large point sets with the coarse BEV grid
            t0 = float(t.mean()) if torch.is_tensor(t) else t
            sel = torch.nonzero(self.near_mask(p, t0, cell=1.0)).squeeze(1)
            if sel.numel():
                idx[sel] = self.label(p[sel], t[sel] if torch.is_tensor(t) else t, False,
                                      margin[sel] if torch.is_tensor(margin) else margin, ground)
            return idx
        if p.shape[0] * len(self) > 200_000_000:  # crowded scene (hundreds of boxes): in chunks, bounded memory
            step = max(200_000_000 // len(self), 1)
            for i in range(0, p.shape[0], step):
                sl = slice(i, i + step)
                idx[sl] = self.label(p[sl], t[sl] if torch.is_tensor(t) else t, False,
                                     margin[sl] if torch.is_tensor(margin) else margin, ground)
            return idx
        dt = (t - self.t_ref).float()[:, None] if torch.is_tensor(t) else (t - self.t_ref)
        # candidates by distance to the box EDGE, not its centre (W45): a point at the front of a 12 m bus is 6 m
        # from the bus centre but can be < 3 m from a parked car's centre, so the bus was never tested and its
        # front / back slices went into the static map every frame (the stretched, sliced bus)
        cen = self.c[:, :2] + self.v[:, :2] * (float(dt.mean()) if torch.is_tensor(dt) else dt)
        d_edge = torch.cdist(p[:, :2], cen) - self.half[:, :2].norm(dim=1)[None]
        cand = d_edge.topk(min(3, len(self)), largest=False).indices
        for k in range(cand.shape[1]):  # each point vs its 2 nearest boxes (BEV)
            b = cand[:, k]
            local = torch.einsum("nji,nj->ni", self.R[b], p - (self.c[b] + self.v[b] * dt))
            hb = self.half[b]
            z_lo = -hb[:, 2] - 0.3 if ground else -hb[:, 2] + 0.12
            inside = (local[:, 0].abs() < hb[:, 0] + margin) & (local[:, 1].abs() < hb[:, 1] + margin) \
                & (local[:, 2] > z_lo) & (local[:, 2] < hb[:, 2] + 0.25)
            idx = torch.where(inside & (idx < 0), b, idx)
        return idx


def _interp_along(D: torch.Tensor, dim: int, max_gap: int, gate) -> torch.Tensor:
    """Fill empty cells by inverse-depth interpolation between the nearest valid cells along `dim`."""
    n = D.shape[dim]
    shape = [1] * D.dim()
    shape[dim] = n
    r = torch.arange(n, device=D.device).view(shape).expand_as(D)
    valid = D < BIG
    prev_i = torch.cummax(torch.where(valid, r, torch.full_like(r, -1)), dim=dim).values
    nxt_i = n - 1 - torch.cummax(torch.where(valid, n - 1 - r, torch.full_like(r, -1)).flip(dim), dim=dim).values.flip(dim)
    has = (prev_i >= 0) & (nxt_i < n) & ~valid & (nxt_i - prev_i <= max_gap)
    i0, i1 = prev_i.clamp(0, n - 1), nxt_i.clamp(0, n - 1)
    d0, d1 = torch.gather(D, dim, i0), torch.gather(D, dim, i1)
    ok = has & gate(d0, d1, i0, i1)
    a = (r - prev_i).float() / (nxt_i - prev_i).clamp(min=1).float()
    inv = (1 - a) / d0 + a / d1
    return torch.where(ok, 1.0 / inv.clamp(min=1e-6), D)


class LidarOracleSource:
    name = "LiDAR-depth oracle (stand-in for photos-only predictor [B])"

    def __init__(self, harness: ReplayHarness, device: torch.device, max_range_m: float = 80.0,
                 min_box_speed: float = 1.0, move_dist_m: float = 1.0, stride: int = 4,
                 max_gap_v: int = 10, max_gap_h: int = 4, wall_extend: int = 80, accumulate_sweeps: int = 6,
                 fusion=None):
        self.h = harness
        self.dev = device
        self.max_range = max_range_m
        self.min_speed = min_box_speed
        self.move_dist = move_dist_m
        self.stride = stride
        # gap limits are tuned for stride 4; keep them constant in pixels for other strides
        self.max_gap_v = max_gap_v * 4 // stride
        self.max_gap_h = max_gap_h * 4 // stride
        self.wall_extend = wall_extend * 4 // stride
        self.lidar_h = 1.64  # up_lidar mount height (calibration), metres above ground
        self.lidar_top_deg = 25.0  # measured: lasers 32-63 reach +25 deg, lasers 0-31 +15 deg
        self._sweep_ts = -1
        self._lidar_w = self._lidar_v = None
        self._boxes: Boxes | None = None
        self._ego_masks: dict[tuple[str, int, int], np.ndarray] = {}
        self.harmonize = False
        self.occlusion_test = False
        self.ego_shadow_pad = 0.0
        self.ego_pad_fill = 0.0
        self.glass_planes = 0.0  # r32: > 0 = min share of wall support round a pane (see _camera_gaussians)
        self.edge_filter = 0.0  # r25: > 0 drops mixed pixels at depth edges (relative depth step per pixel)
        self.edge_filter_movers = False
        self.far_live_m = 0.0
        self.far_ai_drop_m = 0.0
        self.far_consensus_m = 0.0  # r42: > 0 = far AI-depth surfaces are placed by agreement over time (cell size, m)
        self.far_consensus_hits = 6
        self._fc = None  # (sorted cell keys, hits, mean xy, last seen)
        self.mover_soft_zone = 0.0
        self.sky_thin_filter = False
        self.keep_view_colors = False
        self.change_detect, self.map_ref, self.change_radius_m = False, None, 60.0
        self.last_transient, self.last_changed = None, None
        self.ego_body_mask = False
        self.cam_gain: dict[str, torch.Tensor] = {}
        self._ref = None  # road colour reference: (sorted keys, rgb, cam index, time)
        self.near_ground_m = 0.0  # > 0: ground-plane depth below the lowest road LiDAR return (blind ring, W38)
        self._ever_moved: set[str] = set()
        self._first_pos: dict[str, np.ndarray] = {}
        self.debug_color_by_camera = False
        self._sweep_hist: deque = deque(maxlen=accumulate_sweeps)
        self.fusion = fusion  # MonoDepthFusion or None (LiDAR-only interpolation)
        self._track_hist: dict[str, deque] = {}
        self.range_margin = 0.0
        self.halo_filter = False
        self.sky_from_depth = False
        self.long_boxes = False
        self.started_moving: list = []  # past box poses of tracks that just started moving (to carve)
        self.shadow_margin = 0.7  # shadow/contact zone around moving objects (m)
        self.last_views = None  # per-camera depth of the latest update, for free-space carving
        self.dense_movers = False  # pixel-dense pedestrians / cars (per-object re-scaled AI depth inside the box)

    def _ego_mask(self, cam: str, K: np.ndarray, T_ego_cam: np.ndarray, gh: int, gw: int, pad: float | None = None) -> np.ndarray:
        """Grid cells looking at the ego car itself (hood/trunk). Calibration-only, cached.

        The camera sits on the body, so test where each ray would meet the ground: inside the padded
        footprint means the car's own body is in the way."""
        pad_ = self.ego_shadow_pad if pad is None else pad
        key = (cam, gh, gw, pad_)
        if key not in self._ego_masks:
            s = self.stride
            jj, ii = np.meshgrid(np.arange(gw), np.arange(gh))
            rays = np.stack([((jj + 0.5) * s - K[0, 2]) / K[0, 0], ((ii + 0.5) * s - K[1, 2]) / K[1, 1], np.ones_like(jj, float)], -1)
            d = rays.reshape(-1, 3) @ T_ego_cam[:3, :3].T
            o = T_ego_cam[:3, 3]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = -o[2] / d[:, 2]
            g = o[None, :2] + t[:, None] * d[:, :2]
            pad = pad_  # W49: + our own shadow zone (it moves with us, so it was baked behind the car)
            hit = (d[:, 2] < 0) & (g[:, 0] > -3.6 - pad) & (g[:, 0] < 5.5 + pad) & (np.abs(g[:, 1]) < 2.0 + pad)
            if self.ego_body_mask:  # rays grazing our glossy body (mirror the sky) that land on the road next to
                from rv.splat.learned_source import ego_body_hit  # the car: light-blue blobs round the ego (W40)

                near = (d[:, 2] < 0) & (g[:, 0] > -6.0) & (g[:, 0] < 8.0) & (np.abs(g[:, 1]) < 4.5)
                hit |= near & ego_body_hit(d, o)
            self._ego_masks[key] = hit.reshape(gh, gw)
        return self._ego_masks[key]

    # ---- per LiDAR sweep (10 Hz) ----
    def _prepare_sweep(self, ts_l: int, df) -> None:
        dev = self.dev
        pts = df[["x", "y", "z"]].values.astype(np.float32)
        rng = np.linalg.norm(pts[:, :2], axis=1)
        # own car incl. the roof sensor rack (W51: returns from the rack above 2.2 m showed as a dark blob on the trunk)
        ego_body = (pts[:, 0] > -1.5) & (pts[:, 0] < 4.5) & (np.abs(pts[:, 1]) < 1.4) & (pts[:, 2] < 2.8)
        pts = pts[(rng < self.max_range) & ~ego_body]
        T = self.h.ego_pose(ts_l)
        cur = _t(pts, dev) @ _t(T[:3, :3], dev).T + _t(T[:3, 3], dev)
        self._boxes = self._moving_boxes(ts_l, T)
        b = self._boxes.label(cur, ts_l / 1e9)
        vel = torch.zeros_like(cur)
        static_now = b < 0
        if len(self._boxes):
            vel = torch.where((b >= 0)[:, None], self._boxes.v[b.clamp(min=0)], vel)
            static_now &= self._boxes.label(cur, ts_l / 1e9, margin=self.shadow_margin, ground=True) < 0
        # multi-sweep accumulation (causal): static points of the last few sweeps are still valid in world
        # coordinates and land between this sweep's rings -> several times denser, more accurate depth maps
        hist = list(self._sweep_hist)
        self._lidar_w = torch.cat([cur] + hist)
        self._lidar_v = torch.cat([vel] + [torch.zeros_like(h_) for h_ in hist])
        self._sweep_hist.append(cur[static_now])
        self._sweep_ts = ts_l

    def _moving_boxes(self, ts_l: int, T_we: np.ndarray) -> Boxes:
        dev = self.dev
        z3 = torch.zeros(0, 3, device=dev)
        empty = Boxes([], torch.zeros(0, dtype=torch.bool, device=dev), z3, torch.zeros(0, 3, 3, device=dev), z3, z3, ts_l / 1e9)
        ann = self.h.recent_annotations(2)
        if not ann or ann[0][0] != ts_l:
            return empty
        a0 = ann[0][1]
        a0 = a0[a0.category.isin(DYNAMIC_CATEGORIES)]
        if len(a0) == 0:
            return empty
        c = a0[["tx_m", "ty_m", "tz_m"]].values @ T_we[:3, :3].T + T_we[:3, 3]
        v = np.zeros_like(c)
        if len(ann) > 1:
            ts1, a1 = ann[1]
            T1 = self.h.ego_pose(ts1)
            p1 = a1.set_index("track_uuid")[["tx_m", "ty_m", "tz_m"]].reindex(a0.track_uuid.values).values
            seen = ~np.isnan(p1[:, 0])
            v[seen] = (c[seen] - (p1[seen] @ T1[:3, :3].T + T1[:3, 3])) / ((ts_l - ts1) / 1e9)
        # moving = displaced > move_dist from where the track was first seen, or clearly fast. Box jitter
        # (a few cm per sweep) makes instantaneous speed unreliable for parked cars. Once moving, always dynamic.
        speed = np.linalg.norm(v[:, :2], axis=1)
        uuids = a0.track_uuid.values
        for u, ci in zip(uuids, c):
            self._first_pos.setdefault(u, ci[:2].copy())
        disp = np.array([np.linalg.norm(ci[:2] - self._first_pos[u]) for u, ci in zip(uuids, c)])
        # remember each track's recent box poses: when it starts moving, everything it left in the static
        # map while it was standing still must be cleared (otherwise a copy stays behind)
        R_all = T_we[:3, :3] @ quat_to_rot(a0[["qw", "qx", "qy", "qz"]].values)
        half_all = a0[["length_m", "width_m", "height_m"]].values / 2
        for k, u in enumerate(uuids):
            h_ = self._track_hist.setdefault(u, deque(maxlen=40))
            h_.append((c[k], R_all[k], half_all[k]))
        newly = set(uuids[(disp > self.move_dist) | (speed > self.min_speed)]) - self._ever_moved
        self._ever_moved.update(newly)
        self.started_moving = [b for u in newly for b in self._track_hist.get(u, [])]
        deform = a0.category.isin(DEFORMABLE).values
        moving = a0.track_uuid.isin(self._ever_moved).values | deform
        w = np.zeros(len(a0))  # yaw rate from the two latest boxes (turning cars)
        if len(ann) > 1:
            q1 = a1.set_index("track_uuid")[["qw", "qx", "qy", "qz"]].reindex(a0.track_uuid.values).values
            ok = ~np.isnan(q1[:, 0])
            if ok.any():
                R0w = T_we[:3, :3] @ quat_to_rot(a0[["qw", "qx", "qy", "qz"]].values[ok])
                R1w = T1[:3, :3] @ quat_to_rot(q1[ok])
                d = np.arctan2(R0w[:, 1, 0], R0w[:, 0, 0]) - np.arctan2(R1w[:, 1, 0], R1w[:, 0, 0])
                w[ok] = np.arctan2(np.sin(d), np.cos(d)) / ((ts_l - ts1) / 1e9)
        w[np.abs(w) < 0.05] = 0.0
        v[speed < 0.2] = 0.0  # don't let jitter drift stopped objects
        # cars only: a box body for buses / trucks (W68) hid the real bus behind a plain brown box (W69: removed)
        car = a0.category.isin({"REGULAR_VEHICLE", "LARGE_VEHICLE"} | ({"BUS", "SCHOOL_BUS", "BOX_TRUCK", "TRUCK"} if self.long_boxes
                                                                       else set())).values  # all cars, parked or moving
        self.vehicle_boxes = {"c": _t(c[car], dev), "R": _t(R_all[car], dev), "half": _t(half_all[car], dev),
                              "v": _t(v[car], dev), "w": _t(w[car], dev), "uuid": list(a0.track_uuid.values[car])}
        self.vehicle_boxes_t = ts_l / 1e9  # W67: boxes are at the SWEEP time (10 Hz), not the geometry tick (20 Hz)
        a0, c, v, deform, w = a0[moving], c[moving], v[moving], deform[moving], w[moving]
        R = T_we[:3, :3] @ quat_to_rot(a0[["qw", "qx", "qy", "qz"]].values)
        return Boxes(list(a0.track_uuid.values), _t(deform, dev, torch.bool), _t(c, dev), _t(R, dev),
                     _t(a0[["length_m", "width_m", "height_m"]].values / 2, dev), _t(v, dev), ts_l / 1e9, _t(w, dev))

    def moving_boxes(self) -> Boxes | None:
        return self._boxes

    # ---- per update: all cameras batched on a padded stride grid ----
    def _densify(self, D: torch.Tensor, rz: torch.Tensor, rxy: torch.Tensor, cam_h: torch.Tensor,
                 sky: torch.Tensor) -> torch.Tensor:
        """D: C x GH x GW sparse depth (BIG = empty). rz / rxy: world vertical / horizontal extent per unit depth."""
        ch = cam_h.view(-1, 1, 1)

        def gate_v(d0, d1, i0, i1):  # along columns: planes in inverse depth; ground may change faster
            ratio = torch.maximum(d0, d1) / torch.minimum(d0, d1)
            ground = ((ch + d0 * torch.gather(rz, 1, i0)).abs() < 0.35) & ((ch + d1 * torch.gather(rz, 1, i1)).abs() < 0.35)
            return (ratio < 1.12) | (ground & (ratio < 1.6))

        def gate_ground(d0, d1, i0, i1):  # both ends on the ground plane
            ratio = torch.maximum(d0, d1) / torch.minimum(d0, d1)
            ground = ((ch + d0 * torch.gather(rz, 1, i0)).abs() < 0.3) & ((ch + d1 * torch.gather(rz, 1, i1)).abs() < 0.3)
            return ground & (ratio < 2.5)

        def gate_h(d0, d1, i0, i1):
            return torch.maximum(d0, d1) / torch.minimum(d0, d1) < 1.12

        D = _interp_along(D, 1, self.max_gap_v, gate_v)
        D = _interp_along(D, 1, self.max_gap_v * 3, gate_ground)  # near ground: LiDAR rings are far apart
        D = _interp_along(D, 2, self.max_gap_h, gate_h)
        D = _interp_along(D, 1, max(3, 12 // self.stride), gate_h)  # close the last small holes

        # extend walls above the LiDAR's vertical FOV (~+25 deg): only into cells the LiDAR could not observe,
        # only from columns whose LiDAR coverage already reached the FOV edge, constant depth up an upright
        # wall, stopping at the sky line. Prevents columns sprouting from car roofs, poles and bushes.
        C, GH, GW = D.shape
        r = torch.arange(GH, device=D.device).view(1, GH, 1).expand_as(D)
        valid = D < BIG
        top = torch.where(valid, r, torch.full_like(r, GH)).min(dim=1, keepdim=True).values  # C x 1 x GW
        tc = top.clamp(max=GH - 1)
        d_top = torch.gather(D, 1, tc)
        d_below = torch.gather(D, 1, (top + 3).clamp(max=GH - 1))

        def lidar_elev(d, rz_, rxy_):  # elevation of the point at depth d as seen from the LiDAR (deg)
            return torch.rad2deg(torch.atan2(ch + d * rz_ - self.lidar_h, (d * rxy_).clamp(min=1e-3)))

        e_top = lidar_elev(d_top, torch.gather(rz, 1, tc), torch.gather(rxy, 1, tc))
        wall = (top < GH) & (d_below < BIG) & ((d_below - d_top).abs() < 0.05 * d_top) & (e_top > self.lidar_top_deg - 7)
        e_cell = lidar_elev(d_top.expand_as(D), rz, rxy)
        h_cell = ch + d_top.expand_as(D) * rz
        above = (r < top) & (e_cell > self.lidar_top_deg - 1) & (h_cell < 30.0)
        okc = (~sky | (r >= top)).flip(1).float().cumprod(1).flip(1).bool()  # contiguous non-sky run upward
        D = torch.where(above & okc & wall, d_top.expand_as(D), D)
        if self.near_ground_m > 0:
            # LiDAR blind ring next to the car (W38): below the lowest LiDAR return of a column, if that return is on
            # the road, the road continues towards the car -> exact ground-plane depth (no grey disc round the ego)
            valid = D < BIG
            bot = torch.where(valid, r, torch.full_like(r, -1)).max(dim=1, keepdim=True).values  # lowest valid row
            bc = bot.clamp(min=0)
            d_bot = torch.gather(D, 1, bc)
            on_road = (bot >= 0) & ((ch + d_bot * torch.gather(rz, 1, bc)).abs() < 0.3)
            d_plane = -ch / rz.clamp(max=-1e-4)  # depth where each cell's ray meets the ground plane
            fill = (r > bot) & on_road & (rz < -1e-3) & (d_plane < self.near_ground_m) & ~sky & ~valid
            D = torch.where(fill, d_plane, D)
        return D

    def _mover_depth(self, D, lid, dense, ray_w, T_wc, t_img, D_lidar):
        """Dense pixel-level depth on moving objects (pedestrians, cars): each camera ray is intersected with every
        moving box; the AI depth is re-scaled per object with that object's own LiDAR hits (the global fusion is fit
        to the static scene and can be metres off on a mover); pixels whose re-scaled depth falls inside the box are
        object pixels (silhouette from the depth discontinuity), depth clamped into the box. Returns (D, mask)."""
        b = self._boxes
        C = D.shape[0]
        o = T_wc[:, :3, 3]
        obj = torch.zeros_like(D, dtype=torch.bool)
        best = torch.full_like(D, BIG)
        rw = torch.stack(ray_w, -1)  # C x GH x GW x 3 (world direction per unit camera depth)
        for k in range(len(b)):
            for c in range(C):
                ctr = b.c[k] + b.v[k] * t_img[c]
                Rk, hk = b.R[k], b.half[k] + 0.05
                ol = (o[c] - ctr) @ Rk  # ray origin / direction in the box frame
                dl = rw[c] @ Rk
                inv = 1.0 / torch.where(dl.abs() < 1e-6, torch.full_like(dl, 1e-6), dl)
                t1 = (-hk - ol) * inv
                t2 = (hk - ol) * inv
                t_in = torch.minimum(t1, t2).amax(-1).clamp(min=0.3)
                t_out = torch.maximum(t1, t2).amin(-1)
                hit = t_out > t_in
                if not bool(hit.any()):
                    continue
                ld = lid[c]
                m = hit & (ld > 0) & (ld > t_in - 0.2) & (ld < t_out + 0.2) & (dense[c] < BIG)
                if int(m.sum()) >= 3:
                    scale = (ld[m] / dense[c][m]).median()
                else:  # no LiDAR on it: trust the depth already there (LiDAR-densified / globally fused)
                    scale = torch.tensor(1.0, device=D.device)
                d = dense[c] * scale
                inside = hit & (dense[c] < BIG) & (d > t_in - 0.4) & (d < t_out + 0.4) & (D_lidar[c] >= BIG)
                d = torch.minimum(torch.maximum(d, t_in), t_out)
                take = inside & (d < best[c])
                best[c] = torch.where(take, d, best[c])
                obj[c] |= take
        return torch.where(obj, best, D), obj

    def _lap(self, name):
        cb = getattr(self, "prof_cb", None)
        if cb is None:
            return
        import time

        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        now = time.perf_counter()
        if name is not None:
            cb(name, (now - self._lap_t) * 1e3)
        self._lap_t = now

    def _camera_gaussians(self, fs: FrameSet):
        dev, s = self.dev, self.stride
        self._lap(None)
        cams = list(fs.images)
        C = len(cams)
        sizes = [(fs.images[c].shape[0] // s, fs.images[c].shape[1] // s) for c in cams]
        GH, GW = max(g[0] for g in sizes), max(g[1] for g in sizes)
        T_wc_np = np.stack([fs.T_world_ego_at_image[c] @ fs.T_ego_cam[c] for c in cams])
        T_cw = _t(np.linalg.inv(T_wc_np), dev)
        T_wc = _t(T_wc_np, dev)
        Ks = _t(np.stack([fs.K[c] for c in cams]), dev)
        t_img = _t([fs.image_ts_ns[c] / 1e9 - self._sweep_ts / 1e9 for c in cams], dev)  # relative to sweep
        lim = _t(sizes, dev, torch.long)

        # project LiDAR (advected to each camera's image time) into every camera at once: C x N
        p = self._lidar_w[None] + self._lidar_v[None] * t_img[:, None, None]
        p = torch.einsum("cij,cnj->cni", T_cw[:, :3, :3], p) + T_cw[:, None, :3, 3]
        z = p[..., 2]
        zc = z.clamp(min=1e-3)
        u = (Ks[:, None, 0, 0] * p[..., 0] / zc + Ks[:, None, 0, 2]) / s
        v = (Ks[:, None, 1, 1] * p[..., 1] / zc + Ks[:, None, 1, 2]) / s
        ok = (z > 0.5) & (u >= 0) & (v >= 0) & (u < lim[:, None, 1]) & (v < lim[:, None, 0])
        cidx = torch.arange(C, device=dev)[:, None].expand_as(z)
        cell = (cidx * GH + v.long().clamp(0, GH - 1)) * GW + u.long().clamp(0, GW - 1)
        D = torch.full((C * GH * GW,), BIG, device=dev).scatter_reduce_(0, cell[ok], z[ok], "amin").view(C, GH, GW)

        self._lap("lidar_proj")
        # per-cell colours (area average of full-res pixels), sky mask, ego mask, ray geometry
        col = np.zeros((C, GH, GW, 3), np.uint8)
        ego = np.ones((C, GH, GW), bool)
        ego_soft = np.zeros((C, GH, GW), bool)

        def prep(i):
            c = cams[i]
            gh, gw = sizes[i]
            col[i, :gh, :gw] = cv2.resize(fs.images[c], (gw, gh), interpolation=cv2.INTER_AREA)
            ego[i, :gh, :gw] = self._ego_mask(c, fs.K[c], fs.T_ego_cam[c], gh, gw)
            if self.ego_pad_fill > 0:
                # W72: the padded zone round our car (our own shadow) was never observed by ANY camera at close
                # range: where a mover had hidden the road earlier (the lane next to us behind a car ahead) the map
                # stayed empty for good. Now only the body itself (+0.3 m) is excluded; the rest of the pad is
                # observed at reduced quality, so it fills gaps and gives way to every cleaner view of the same road.
                hard = self._ego_mask(c, fs.K[c], fs.T_ego_cam[c], gh, gw, pad=0.3)
                ego_soft[i, :gh, :gw] = ego[i, :gh, :gw] & ~hard
                ego[i, :gh, :gw] = hard

        list(_POOL.map(prep, range(C)))
        rgb_grid = torch.from_numpy(col).to(dev).float() / 255.0
        bright = rgb_grid.mean(-1)
        sat = rgb_grid.max(-1).values - rgb_grid.min(-1).values
        sky = (bright > 0.5) & ((rgb_grid[..., 2] > rgb_grid[..., 0] + 0.04) | ((sat < 0.1) & (bright > 0.72)))
        jj = torch.arange(GW, device=dev).float().view(1, 1, GW) + 0.5
        ii = torch.arange(GH, device=dev).float().view(1, GH, 1) + 0.5
        rx = (jj * s - Ks[:, 0, 2].view(C, 1, 1)) / Ks[:, 0, 0].view(C, 1, 1)
        ry = (ii * s - Ks[:, 1, 2].view(C, 1, 1)) / Ks[:, 1, 1].view(C, 1, 1)
        R = T_wc[:, :3, :3]
        ray_w = [R[:, k, 0].view(C, 1, 1) * rx + R[:, k, 1].view(C, 1, 1) * ry + R[:, k, 2].view(C, 1, 1) for k in range(3)]
        rz = ray_w[2]  # world z per unit depth
        rxy = torch.sqrt(ray_w[0] ** 2 + ray_w[1] ** 2)
        ego_z = float(fs.T_world_ego_at_tick[2, 3])
        cam_h = T_wc[:, 2, 3] - ego_z

        if self.fusion is not None:  # dense pixel-level depth: AI depth model fused with multi-sweep LiDAR
            lid = torch.where(D < BIG, D, torch.zeros_like(D))
            dense = torch.zeros_like(D)
            for portrait in (False, True):
                idx = [i for i in range(C) if (sizes[i][0] > sizes[i][1]) == portrait]
                if not idx:
                    continue
                gh, gw = sizes[idx[0]]
                imgs = rgb_grid[idx, :gh, :gw].permute(0, 3, 1, 2)
                from rv.runtime.thermal import ensure_headroom

                ensure_headroom(20.0)  # depth AI burst on all cameras
                disp = self.fusion.relative_disparity(imgs)
                if self.sky_from_depth:
                    # W71: the colour test alone calls every bright bluish / white surface "sky" (a light-blue wall, a
                    # white facade): it was then left out of the map above 2.5 m and replaced by the far field at
                    # 300 m (dotted, see-through, stretched building tops). Real sky has ~zero disparity in the depth
                    # model; anything with clear disparity is a surface.
                    q98 = torch.quantile(disp.flatten(1)[:, ::16].float(), 0.98, dim=1).view(-1, 1, 1)
                    sky[idx, :gh, :gw] = sky[idx, :gh, :gw] & ~(disp > 0.04 * q98)
                dense[idx, :gh, :gw] = self.fusion.fuse(disp, lid[idx, :gh, :gw])
            self._lap("colour_depth_ai")
            dense = torch.where(dense > 0, dense, torch.full_like(D, BIG))
            dmax = F.max_pool2d(dense[:, None], 3, 1, 1)[:, 0]
            dmin = -F.max_pool2d(-dense[:, None], 3, 1, 1)[:, 0]
            dense = torch.where(dmax <= dmin * 1.08, dense, torch.full_like(D, BIG))  # drop depth-edge pixels
            # hybrid: LiDAR-derived depth wherever it exists (accurate, frame-to-frame consistent); the AI depth
            # only fills what LiDAR cannot see (above its FOV, thin structures, sparse areas)
            D_lidar = self._densify(D, rz, rxy, cam_h, sky)
            from_ai = (D_lidar >= BIG) & (dense < BIG)  # cells whose depth comes from the AI model, not LiDAR
            D = torch.where(D_lidar < BIG, D_lidar, dense)
            if self.halo_filter:
                # W70a: a thin thing the LiDAR beams missed (pole, sign, branch): the beam interpolation put the
                # background's depth on its pixels, so its dark colour landed on the wall / pavement behind as dots.
                # Where the AI depth sees something clearly nearer than an INTERPOLATED LiDAR depth, the AI wins.
                thin = (D_lidar < BIG) & (lid <= 0) & (dense < D_lidar * 0.85)
                D = torch.where(thin, dense, D)
                from_ai = from_ai | thin
            self._lap("densify")
            if self.dense_movers and len(self._boxes):
                D, obj_dense = self._mover_depth(D, lid, dense, ray_w, T_wc, t_img, D_lidar)
                from_ai = from_ai & ~obj_dense
        else:
            D = self._densify(D, rz, rxy, cam_h, sky)
            from_ai = torch.zeros_like(D, dtype=torch.bool)
        if self.halo_filter:
            # W70b: far side of every depth step (1-2 cells): those pixels carry the foreground's colour at the
            # background's depth (camera / depth edges never line up exactly) = pepper round poles, trees, cars.
            # Inverse depth is linear across a plane, so a positive second difference marks the far side of a step
            # (and never the road at grazing angles). The near side (the thin object itself) is kept.
            inv = torch.where(D < BIG, 1.0 / D.clamp(min=1e-3), torch.zeros_like(D))
            halo = torch.zeros_like(D, dtype=torch.bool)
            for k in (1, 2):
                for dim in (1, 2):
                    a_ = torch.roll(inv, k, dim)
                    b_ = torch.roll(inv, -k, dim)
                    halo |= (a_ > 0) & (b_ > 0) & (inv > 0) & ((a_ + b_ - 2 * inv) > 0.12 * inv)
            D = torch.where(halo, torch.full_like(D, BIG), D)
        self._lap("mover_halo")
        if self.glass_planes > 0:
            # r32: glass. Through / on a window the depth is whatever the pane shows (the room behind, the reflected
            # street or sky), so the pane's pixels scatter behind the facade or are called sky: speckled windows.
            # A facade is a plane, and the inverse depth of a plane is an affine function of the pixel position:
            # fit that plane robustly to the wall around (frames, mullions, plaster) and put every enclosed pixel
            # that lies BEHIND it, or has no depth, on the plane. The pane then carries the photo, like a real window.
            ds, kw = 4, 31
            have = (D < BIG) & ~sky
            inv_ = torch.where(have, 1.0 / D.clamp(min=1e-3), torch.zeros_like(D))
            GH_, GW_ = D.shape[1:]
            yy_, xx_ = torch.meshgrid(torch.arange(GH_, device=dev) / GW_, torch.arange(GW_, device=dev) / GW_, indexing="ij")

            def fit(wt):
                def mom(q):  # windowed sums on a coarse grid
                    return F.avg_pool2d(F.avg_pool2d((q * wt)[:, None], ds), kw, 1, kw // 2, count_include_pad=True)[:, 0]
                m1, mx, my = mom(torch.ones_like(D)), mom(xx_.expand_as(D)), mom(yy_.expand_as(D))
                A = torch.stack([torch.stack([m1, mx, my], -1), torch.stack([mx, mom(xx_ * xx_), mom(xx_ * yy_)], -1),
                                 torch.stack([my, mom(xx_ * yy_), mom(yy_ * yy_)], -1)], -2)
                rhs = torch.stack([mom(inv_), mom(inv_ * xx_), mom(inv_ * yy_)], -1)
                A = A + 1e-9 * torch.eye(3, device=dev)
                co = torch.linalg.solve(A.double(), rhs.double()[..., None])[..., 0].float()
                co = F.interpolate(co.permute(0, 3, 1, 2), size=(GH_, GW_), mode="bilinear", align_corners=False)
                sup = F.interpolate(m1[:, None], size=(GH_, GW_), mode="bilinear", align_corners=False)[:, 0]
                return co[:, 0] + co[:, 1] * xx_ + co[:, 2] * yy_, sup
            p1, _ = fit(have.float())
            inl = have & ((inv_ - p1).abs() < 0.08 * p1.abs())
            p2, sup = fit(inl.float())
            ok_p = (sup > self.glass_planes) & (p2 > 1.0 / self.max_range)
            Dp = 1.0 / p2.clamp(min=1e-3)
            behind = have & (inv_ < p2 * 0.94) & (D - Dp > 0.3)
            snap = ok_p & (behind | (D >= BIG) | sky) & (cam_h.view(C, 1, 1) + Dp * rz > 0.5) & ~torch.from_numpy(ego).to(dev)
            D = torch.where(snap, Dp, D)
            sky = sky & ~snap
            self._lap("glass_planes")
        valid = (D < self.max_range) & ~torch.from_numpy(ego).to(dev)
        # remaining LiDAR hits on overhead wires sit on sky pixels: drop high sky-coloured cells
        valid = valid & ~(sky & (cam_h.view(C, 1, 1) + D * rz > 2.5))
        if self.sky_thin_filter:
            # r5: thin things against the sky above 4 m (overhead wires, twig tips) were mapped as strings of loose
            # dark dots. A non-sky cell whose 9 x 9 neighbourhood is mostly sky is such a thin thing: not mapped.
            frac_ = F.avg_pool2d(sky.float()[:, None], 9, 1, 4)[:, 0]
            valid = valid & ~((~sky) & (frac_ > 0.6) & (cam_h.view(C, 1, 1) + D * rz > 4.0))

        ci, gi, gj = torch.nonzero(valid, as_tuple=True)
        zz = D[ci, gi, gj]
        K = Ks[ci]
        x = ((gj.float() + 0.5) * s - K[:, 0, 2]) / K[:, 0, 0] * zz
        y = ((gi.float() + 0.5) * s - K[:, 1, 2]) / K[:, 1, 1] * zz
        pw = torch.einsum("nij,nj->ni", T_wc[ci, :3, :3], torch.stack([x, y, zz], 1)) + T_wc[ci, :3, 3]
        rgb = rgb_grid[ci, gi, gj]
        if self.harmonize:  # cross-camera colour matching (W39): one consistent world instead of camera patches
            rgb = self._harmonize(pw, rgb, ci, cams, float(fs.T_world_ego_at_tick[2, 3]) - getattr(self, "ground_off", 0.0),
                                  fs.tick_ts_ns / 1e9)
        radius = zz * s / K[:, 0, 0] * 0.7
        if self.ego_pad_fill > 0:
            radius = torch.where(torch.from_numpy(ego_soft).to(dev)[ci, gi, gj], radius * self.ego_pad_fill, radius)
        # grazing angle: a surface seen obliquely spreads one pixel over a long strip. stretch = footprint on the
        # surface / footprint across the ray, from the depth gradient of the camera's depth map
        Dg = torch.where(D < BIG, D, torch.zeros_like(D))
        gx = torch.zeros_like(Dg)
        gy = torch.zeros_like(Dg)
        gx[:, :, 1:-1] = (Dg[:, :, 2:] - Dg[:, :, :-2]).abs() / 2
        gy[:, 1:-1] = (Dg[:, 2:] - Dg[:, :-2]).abs() / 2
        pix = (Dg * s / Ks[:, 0, 0].view(C, 1, 1)).clamp(min=1e-4)
        stretch = torch.sqrt(1 + (torch.maximum(gx, gy) / pix) ** 2).clamp(max=20.0)
        self.last_q = radius * stretch[ci, gi, gj]
        self.last_fly = None
        if self.edge_filter > 0:
            # r25: mixed pixels at depth edges (round poles, trunks, car outlines): the densified depth ramps from the
            # thin thing to the background over 1-3 pixels and every pixel of the ramp becomes a loose dot in between.
            # A ramp is steep at the pixel but flat two pixels to either side; a wall seen at a grazing angle is
            # equally steep everywhere and is kept.
            thr = self.edge_filter * Dg + 0.05
            val = D < BIG

            def mixed(dim):
                sh = lambda x, k: torch.roll(x, k, dim)  # noqa: E731  (k > 0: value of the pixel k steps before)
                d1, d2 = Dg - sh(Dg, 1), sh(Dg, -1) - Dg  # steps into / out of the pixel
                o1, o2 = (sh(Dg, 1) - sh(Dg, 2)).abs(), (sh(Dg, -2) - sh(Dg, -1)).abs()  # steps one further out
                ok = val & sh(val, 1) & sh(val, -1) & sh(val, 2) & sh(val, -2)
                steep = ok & (d1 * d2 > 0) & (d1.abs() > thr) & (d2.abs() > thr)  # strictly between its neighbours
                core = steep & (torch.minimum(o1, o2) < torch.minimum(d1.abs(), d2.abs()) / 3)
                grow = F.max_pool2d(core[:, None].float(), 3, 1, 1)[:, 0] > 0  # middle pixels of a 3-pixel ramp
                return steep & grow
            fly = mixed(2) | mixed(1)
            self.last_fly = fly[ci, gi, gj]
        if self.debug_color_by_camera:
            palette = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], device=dev)
            rgb = palette[ci].float()
        self._lap("points_harmonize")
        t_abs = self._sweep_ts / 1e9 + t_img[ci].double()  # float64: absolute seconds (~3e8)
        box = self._boxes.label(pw, t_abs)
        if self.occlusion_test and len(self._boxes):
            # W63: a pixel whose line of sight passes THROUGH a moving object before reaching its depth shows that
            # object (interpolated / AI depth put it on the road behind the car): never a static point. This was the
            # chain of car-coloured chunks left on the road behind passing cars.
            occl = self._behind_mover(T_wc[ci, :3, 3], pw, t_abs, range_margin=self.range_margin)
            box = torch.where((box == -1) & occl, torch.full_like(box, -2), box)
        # shadow / contact zone around moving objects: neither object nor trustworthy static surface
        # W70: the zone widens with range (1 m per 100 m): box timing / calibration error and depth bleed are angular,
        # so far movers left car-coloured dashes and smears just outside a fixed 0.7 m zone
        rng_cam = (pw - T_wc[ci, :3, 3]).norm(dim=1)
        zone = self._boxes.label(pw, t_abs, margin=self.shadow_margin + self.range_margin * rng_cam, ground=True) \
            if len(self._boxes) else box
        box = torch.where((box < 0) & (zone >= 0), torch.full_like(box, -2), box)
        if self.mover_soft_zone > 0 and len(self._boxes):
            # W74: road seen right next to a moving car (its dark contact shadow, bumper pixels bleeding onto the road)
            # was written into the map as the car drove on: a trail of dark specks behind every car. Within this
            # wider ring an observation only fills road that has no better view (low priority: 4x footprint).
            soft = self._boxes.label(pw, t_abs, margin=self.mover_soft_zone + self.range_margin * rng_cam, ground=True) >= 0
            soft &= box == -1
            radius = torch.where(soft, radius * 4.0, radius)
            self.last_q = torch.where(soft, self.last_q * 4.0, self.last_q)
        self._lap("labels_zone")
        self.last_from_ai = from_ai[ci, gi, gj]
        self.last_changed = None
        if self.change_detect and self.map_ref is not None and len(self.map_ref.static):
            # category-free movers (W47): something now in front of map surface seen earlier = moved in -> -3
            from rv.splat.change_detect import changed_mask, map_depth, map_points_near

            ego_xyz = torch.tensor(fs.T_world_ego_at_tick[:3, 3], dtype=torch.float32, device=dev)
            mxyz = map_points_near(self.map_ref, ego_xyz, radius=self.change_radius_m)
            Kg = Ks / s * torch.tensor([1, 1, s], device=dev).view(1, 3, 1)
            from rv.splat.change_detect import grow_region

            chg = []
            for i in range(D.shape[0]):
                Di = torch.where(D[i] < BIG, D[i], torch.zeros_like(D[i]))
                seed = changed_mask(Di, map_depth(mxyz, T_cw[i], Kg[i], D.shape[1], D.shape[2]))
                hgt = cam_h[i] + Di * rz[i]  # height above the road
                body = (hgt > 0.2) & (hgt < 4.5) & ~sky[i]  # above 4.5 m: trees / wires, not traffic
                chg.append(grow_region(seed & body, Di, allow=body))
            chg = torch.stack(chg)
            self.last_changed = chg
            dbg = os.environ.get("RV_DBG_CHANGE")
            if dbg and fs.tick_idx % 20 == 0:  # overlay: detected movers in red on every camera
                tiles = []
                for i in range(chg.shape[0]):
                    im = (rgb_grid[i].cpu().numpy() * 255).astype("uint8")[..., ::-1].copy()
                    m = chg[i].cpu().numpy()
                    im[m] = (0.4 * im[m] + 0.6 * np.array([40, 40, 255])).astype("uint8")
                    tiles.append(cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1]))))
                hmax = max(t.shape[0] for t in tiles)
                tiles = [np.pad(t, ((0, hmax - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
                os.makedirs(dbg, exist_ok=True)
                cv2.imwrite(f"{dbg}/chg_{fs.tick_idx:05d}.jpg", np.hstack(tiles))
            box = torch.where((box == -1) & chg[ci, gi, gj], torch.full_like(box, -3), box)
            box = self._promote_static(pw, box)
        self._lap("change_detect")
        if len(self._boxes) and bool(from_ai.any()):
            # AI-filled depth on a passing car can be off by metres (smeared it into the static map as a flat
            # trail): AI points within 2 m of a moving object are dropped; LiDAR depth always wins there
            ai_all = from_ai[ci, gi, gj]
            box = torch.where(ai_all & (box >= 0), torch.full_like(box, -2), box)  # objects: LiDAR depth only
            ai = ai_all & (box == -1)
            if bool(ai.any()):
                z2 = self._boxes.label(pw[ai], t_abs[ai], margin=2.0, ground=True)
                b_ai = box[ai]
                box[ai] = torch.where(z2 >= 0, torch.full_like(b_ai, -2), b_ai)
        dbg_l = os.environ.get("RV_DBG_LABEL")
        if dbg_l and fs.tick_idx % 20 == 0:  # per camera: photo tinted by label (red = mover zone / occluded: dropped,
            tiles = []                         # green = scene change, blue = object, dark = no depth)
            lab = torch.full(D.shape, -9, dtype=torch.long, device=dev)
            lab[ci, gi, gj] = box
            for i in range(D.shape[0]):
                im = (rgb_grid[i].cpu().numpy() * 255).astype("uint8")[..., ::-1].copy()
                l_ = lab[i].cpu().numpy()
                for v_, col_ in ((-2, (40, 40, 255)), (-3, (40, 255, 40)), (-9, (0, 0, 0))):
                    m = l_ == v_
                    im[m] = (0.4 * im[m] + 0.6 * np.array(col_)).astype("uint8")
                m = l_ >= 0
                im[m] = (0.4 * im[m] + 0.6 * np.array((255, 80, 40))).astype("uint8")
                tiles.append(cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1]))))
            hmax = max(t_.shape[0] for t_ in tiles)
            tiles = [np.pad(t_, ((0, hmax - t_.shape[0]), (0, 0), (0, 0))) for t_ in tiles]
            os.makedirs(dbg_l, exist_ok=True)
            cv2.imwrite(f"{dbg_l}/lab_{fs.tick_idx:05d}.jpg", np.hstack(tiles))
        valid_obs = (D < self.max_range) & ~torch.from_numpy(ego).to(dev)
        self.last_views = {"D": torch.where(valid_obs, D, torch.zeros_like(D)), "T_cw": T_cw,
                           "K": Ks / s * torch.tensor([1, 1, s], device=dev).view(1, 3, 1)}
        self.last_views["sky"] = sky
        self.last_views["t_cam"] = self._sweep_ts / 1e9 + t_img.double()  # absolute image time per camera
        if self.keep_view_colors:  # for the ground mosaic: per-camera colours (harmonised) + mover / shadow cells
            G = torch.stack([getattr(self, "cam_gain_eff", self.cam_gain).get(c, torch.ones(3, device=dev)) for c in cams]) if self.harmonize \
                else torch.ones(len(cams), 3, device=dev)
            mov = torch.zeros_like(D, dtype=torch.bool)
            nb = box != -1
            mov[ci[nb], gi[nb], gj[nb]] = True
            mov = F.max_pool2d(mov.float()[:, None], 5, 1, 2)[:, 0] > 0
            self.last_views["rgb"] = (rgb_grid * G[:, None, None, :]).clamp(0, 1)
            self.last_views["mov"] = mov
        self._lap("ai_margin_views")
        return pw, rgb, radius, box, t_abs

    def update(self, fs: FrameSet):
        """Returns (static Gaussians, dynamic observations, boxes, t_ref) or None before the first sweep.

        dynamic observations = (world xyz at observation time, rgb, radius, box index, observation time)."""
        lid = self.h.latest_lidar()
        if lid is None:
            return None
        if lid[0] != self._sweep_ts:
            self._prepare_sweep(*lid)
        pw, rgb, radius, box, t_obs = self._camera_gaussians(fs)
        st, dy = box == -1, box >= 0  # -2 = shadow zone of a moving object: dropped
        if getattr(self, "last_fly", None) is not None and self.last_fly.shape[0] == box.shape[0]:
            st = st & ~self.last_fly
            if self.edge_filter_movers:
                dy = dy & ~self.last_fly
        self._st_mask = st
        gen = box == -3  # moved in by scene change (any category): current-moment layer only
        self.last_transient = Gaussians(pw[gen], rgb[gen], radius[gen]) if bool(gen.any()) else None
        q = getattr(self, "last_q", None)
        static = Gaussians(pw[st], rgb[st], radius[st], q=q[st] if q is not None and q.shape[0] == pw.shape[0] else None)
        if self.far_consensus_m > 0 and bool((far_ := self._far_ai(static, fs)).any()):
            static = self._far_consensus(static, far_, fs)
        elif self.far_ai_drop_m > 0:
            # W74: AI depth beyond this range is not stable enough frame to frame to be drawn at all (current-frame
            # far points made the far half of the picture a patchwork that changed every frame). Far scenery comes
            # from ONE source, the live camera layer; LiDAR-derived far points (road, walls) are still remembered.
            ego_xy = torch.tensor(fs.T_world_ego_at_tick[:2, 3], dtype=torch.float32, device=pw.device)
            kf = ~(((static.xyz[:, :2] - ego_xy).norm(dim=1) > self.far_ai_drop_m) & self.last_from_ai[st])
            static = Gaussians(static.xyz[kf], static.rgb[kf], static.radius[kf], q=static.q[kf] if static.q is not None else None)
        elif self.far_live_m > 0:
            ego_xy = torch.tensor(fs.T_world_ego_at_tick[:2, 3], dtype=torch.float32, device=pw.device)
            # only depth from the AI model is unreliable at range; LiDAR-derived depth (road, walls) is remembered
            static.far = ((static.xyz[:, :2] - ego_xy).norm(dim=1) > self.far_live_m) & self.last_from_ai[st]
        dyn_obs = (pw[dy], rgb[dy], radius[dy], box[dy], t_obs[dy])
        return static, dyn_obs, self._boxes, fs.tick_ts_ns / 1e9


def _far_ai(self, static, fs):
    """Static points whose depth comes from the depth model and that lie beyond far_ai_drop_m of the car."""
    ego_xy = torch.tensor(fs.T_world_ego_at_tick[:2, 3], dtype=torch.float32, device=static.xyz.device)
    st = self._st_mask
    return ((static.xyz[:, :2] - ego_xy).norm(dim=1) > self.far_ai_drop_m) & self.last_from_ai[st]


def _far_consensus(self, static, far, fs):
    """r42: far surfaces from the depth model, placed by agreement over time instead of per frame.

    Depth-model depth beyond the LiDAR jumps by metres between frames, so such points never land in the same map
    voxel twice (never confirmed, r40) and drawn per frame they are a patchwork (W74). Sideways they are exact: the
    pixel fixes the direction. So each update the far points vote into coarse ground cells; a cell that collected
    votes in `far_consensus_hits` separate updates holds a surface, at the running mean of its votes (rays from the
    moving car cross there). Far points in such a cell are moved along their ray to that mean and drawn as a
    current-moment layer; far points in cells without agreement are dropped.
    """
    dev = static.xyz.device
    cell, t = self.far_consensus_m, fs.tick_ts_ns / 1e9
    ego = torch.tensor(fs.T_world_ego_at_tick[:3, 3], dtype=torch.float32, device=dev)
    P = static.xyz[far]
    q = torch.floor(P[:, :2].double() / cell).long()
    key = (q[:, 0] + (1 << 20)) * (1 << 21) + (q[:, 1] + (1 << 20))
    uq, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
    mxy = torch.zeros(len(uq), 2, device=dev).index_add_(0, inv, P[:, :2]) / cnt[:, None]
    vote = cnt >= 8
    uq_v, mxy_v = uq[vote], mxy[vote]
    if self._fc is None:
        self._fc = (uq_v, torch.ones(len(uq_v), device=dev), mxy_v, torch.full((len(uq_v),), t, device=dev, dtype=torch.float64))
    else:
        k0, n0, xy0, t0 = self._fc
        live = t0 > t - 3.0  # a cell nobody voted for in 3 s is forgotten
        k0, n0, xy0, t0 = k0[live], n0[live], xy0[live], t0[live]
        allk = torch.cat([k0, uq_v])
        k1, inv1 = torch.unique(allk, return_inverse=True)
        n1 = torch.zeros(len(k1), device=dev).index_add_(0, inv1[: len(k0)], n0)
        xy1 = torch.zeros(len(k1), 2, device=dev)
        xy1[inv1[: len(k0)]] = xy0
        t1 = torch.zeros(len(k1), device=dev, dtype=torch.float64)
        t1[inv1[: len(k0)]] = t0
        j = inv1[len(k0):]
        new = n1[j] == 0
        n1[j] += 1
        w = torch.where(new, torch.ones_like(n1[j]), (1.0 / n1[j]).clamp(min=0.1))[:, None]
        xy1[j] = xy1[j] + (mxy_v - xy1[j]) * w
        t1[j] = t
        self._fc = (k1, n1, xy1, t1)
    k, n, xy, _ = self._fc
    pos = torch.searchsorted(k, key).clamp(max=max(len(k) - 1, 0))
    ok = (k[pos] == key) & (n[pos] >= self.far_consensus_hits) if len(k) else torch.zeros_like(key, dtype=torch.bool)
    d = P - ego
    r = d[:, :2].norm(dim=1).clamp(min=1.0)
    r_new = ((xy[pos] - ego[:2]) * d[:, :2]).sum(1) / r if len(k) else r
    sc = r_new / r
    ok &= (sc > 0.8) & (sc < 1.25)
    near = ~far
    idx_far = torch.nonzero(far).squeeze(1)[ok]
    xyz = torch.cat([static.xyz[near], ego + d[ok] * sc[ok, None]])
    rgb = torch.cat([static.rgb[near], static.rgb[idx_far]])
    rad = torch.cat([static.radius[near], static.radius[idx_far] * sc[ok]])
    qq = torch.cat([static.q[near], static.q[idx_far]]) if static.q is not None else None
    out = Gaussians(xyz, rgb, rad, q=qq)
    out.far = torch.cat([torch.zeros(int(near.sum()), dtype=torch.bool, device=dev), torch.ones(int(ok.sum()), dtype=torch.bool, device=dev)])
    self.last_far_stats = (int(far.sum()), int(ok.sum()), len(k))
    return out


def _harmonize_impl(self, pw, rgb, ci, cams, ground_z, t, cell=0.3, keep_s=4.0, rate=0.05, ref_cam="ring_front_center"):
    """Per-camera RGB gains from road cells seen by two different cameras within keep_s (exposure / white-balance
    differences between cameras show as seams in the world). Gains move slowly (rate) toward the median ratio;
    the front centre camera is the fixed reference. Returns the corrected colours."""
    dev = rgb.device
    names = list(cams)
    for c in names:
        if c not in self.cam_gain:
            self.cam_gain[c] = torch.ones(3, device=dev)
    G = torch.stack([self.cam_gain[c] for c in names])
    if getattr(self, "harmonize_center", False):
        # W76: every camera was pulled to the front centre camera's colours. In the Miami clip that camera has a purple
        # cast (blue/green 1.13 on the road, the others 1.01-1.10), so the whole world turned purple. The common
        # colour is now the middle of all cameras: one global correction C = 1 / geometric mean of the colour gains.
        Gc = G / G.mean(1, keepdim=True)
        C = torch.exp(-torch.log(Gc.clamp(min=1e-3)).mean(0))
        self.cam_gain_eff = {c: self.cam_gain[c] * C for c in names}
        G = G * C
    else:
        self.cam_gain_eff = self.cam_gain
    if getattr(self, "harmonize_lum", False):
        # r21: brightness only (no colour cast), common level = middle of all cameras: in the bus clip the front
        # centre camera renders the road ~30 % darker than its neighbours -> a dark strip along our own path
        Gl = G.mean(1, keepdim=True)
        G = (Gl * torch.exp(-torch.log(Gl.clamp(min=1e-3)).mean())).expand(-1, 3)
        self.cam_gain_eff = {c: G[j] for j, c in enumerate(names)}
        rate = max(rate, 0.2)
    out = (rgb * G[ci]).clamp(0, 1)
    road = (pw[:, 2] - ground_z).abs() < 0.35
    if int(road.sum()) < 500:
        return out
    pr, cr, cc = pw[road], out[road], ci[road]
    ijk = torch.floor(pr[:, :2].double() / cell).long()
    key = ((ijk[:, 0] & 0xFFFFFF) << 24) | (ijk[:, 1] & 0xFFFFFF)
    kc = key * 16 + cc
    uk, inv, cnt = torch.unique(kc, return_inverse=True, return_counts=True)
    col = torch.zeros(uk.shape[0], 3, device=dev).index_add_(0, inv, cr) / cnt[:, None]
    ukey, ucam = uk // 16, uk % 16
    ok = cnt >= 3
    ukey, ucam, col = ukey[ok], ucam[ok], col[ok]
    if self._ref is not None and len(self._ref[0]) and len(ukey):
        rk, rcol, rcam, rt = self._ref
        pos = torch.searchsorted(rk, ukey).clamp(max=len(rk) - 1)
        hit = (rk[pos] == ukey) & (rcam[pos] != ucam) & (rt[pos] > t - keep_s)
        if bool(hit.any()):
            a, b = col[hit], rcol[pos[hit]]
            good = (a.mean(1) > 0.06) & (b.mean(1) > 0.06) & (a.mean(1) < 0.95) & (b.mean(1) < 0.95)
            lr = torch.log(b.clamp(min=1e-3) / a.clamp(min=1e-3))[good]  # >0: this camera is too dark
            cam_h = ucam[hit][good]
            for j, c in enumerate(names):
                if c == ref_cam:
                    continue
                m = cam_h == j
                if int(m.sum()) >= 50:
                    med = lr[m].median(0).values.clamp(-0.1, 0.1)
                    g = self.cam_gain[c] * torch.exp(rate * med)
                    # conservative (W48): brightness 0.8-1.25, colour cast at most +-5 % around it; the free
                    # version drifted to the 0.6 floor on the side cameras and tinted roads magenta
                    lum = g.mean().clamp(0.8, 1.25)
                    self.cam_gain[c] = lum * (g / g.mean()).clamp(0.88, 1.12)  # colour cast up to +-12 % (W49)
                    if getattr(self, "harmonize_lum", False):
                        self.cam_gain[c] = torch.full_like(g, float(g.mean().clamp(0.7, 1.4)))
    # reference table: newest colour per road cell (any camera)
    if len(ukey):
        order = torch.argsort(ukey)
        nk, ncol, ncam = ukey[order], col[order], ucam[order]
        first = torch.ones_like(nk, dtype=torch.bool)
        first[1:] = nk[1:] != nk[:-1]
        nk, ncol, ncam = nk[first], ncol[first], ncam[first]
        nt = torch.full((len(nk),), t, dtype=torch.float64, device=dev)
        if self._ref is not None:
            rk, rcol, rcam, rt = self._ref
            keep = (rt > t - keep_s) & ~torch.isin(rk, nk)
            nk, ncol, ncam, nt = (torch.cat([rk[keep], nk]), torch.cat([rcol[keep], ncol]),
                                   torch.cat([rcam[keep], ncam]), torch.cat([rt[keep], nt]))
            o2 = torch.argsort(nk)
            nk, ncol, ncam, nt = nk[o2], ncol[o2], ncam[o2], nt[o2]
        self._ref = (nk, ncol, ncam, nt)
    return out


LidarOracleSource._harmonize = _harmonize_impl
LidarOracleSource._far_ai = _far_ai
LidarOracleSource._far_consensus = _far_consensus


def _promote_static_impl(self, pw, box, cell=0.25, need=3, forget=3, count_update=True):
    """Changed points that stay at the same world cell for `need` consecutive updates are not movers: a parked car
    or a wall first seen in front of background the map knew from another angle. They become static (W47b)."""
    self._upd = getattr(self, "_upd", 0) + (1 if count_update else 0)
    gen = box == -3
    dev = pw.device
    if not bool(gen.any()):
        return box
    ijk = torch.floor(pw[gen].double() / cell).long() + (1 << 20)
    key = (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]
    uk = torch.unique(key)
    if getattr(self, "_cand_k", None) is None:
        self._cand_k = torch.zeros(0, dtype=torch.long, device=dev)
        self._cand_n = torch.zeros(0, dtype=torch.long, device=dev)
        self._cand_t = torch.zeros(0, dtype=torch.long, device=dev)
    k, n, t = self._cand_k, self._cand_n, self._cand_t
    alive = t >= self._upd - forget
    k, n, t = k[alive], n[alive], t[alive]
    pos = torch.searchsorted(k, uk).clamp(max=max(len(k) - 1, 0))
    hit = (k[pos] == uk) if len(k) else torch.zeros_like(uk, dtype=torch.bool)
    if bool(hit.any()):
        n[pos[hit]] += 1
        t[pos[hit]] = self._upd
    new = uk[~hit]
    k = torch.cat([k, new]); n = torch.cat([n, torch.ones_like(new)]); t = torch.cat([t, torch.full_like(new, self._upd)])
    o = torch.argsort(k)
    self._cand_k, self._cand_n, self._cand_t = k[o], n[o], t[o]
    pos = torch.searchsorted(self._cand_k, key).clamp(max=len(self._cand_k) - 1)
    steady = self._cand_n[pos] >= need
    idx = torch.nonzero(gen).squeeze(1)
    box = box.clone()
    box[idx[steady]] = -1
    return box


LidarOracleSource._promote_static = _promote_static_impl


def _behind_mover_impl(self, o, p, t_abs, margin=0.2, chunk=2_000_000, range_margin=0.0):
    """o, p: N x 3 ray origins / points (world). True where the segment o -> p enters a moving box (advected to each
    point's time) before reaching p (slab test in the box frame)."""
    b = self._boxes
    out = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
    for s0 in range(0, p.shape[0], chunk):
        P, O = p[s0:s0 + chunk], o[s0:s0 + chunk]
        dt = (t_abs[s0:s0 + chunk] - b.t_ref).float() if torch.is_tensor(t_abs) else (t_abs - b.t_ref)
        hit = torch.zeros(P.shape[0], dtype=torch.bool, device=p.device)
        dn = torch.nn.functional.normalize(P - O, dim=-1)
        for k in range(len(b)):
            c = b.c[k] + b.v[k] * (dt[:, None] if torch.is_tensor(dt) else dt)
            R, h = b.R[k], b.half[k] + margin
            cv_ = c - O
            dist_ = cv_.norm(dim=-1)
            if range_margin > 0:  # W70: angular tolerance (far movers smeared along their view rays into the map)
                h = h + range_margin * dist_[:, None]
            # W73: only rays that point into the box's bounding cone can hit it (exact test on that subset only)
            r_ = h.norm(dim=-1) if h.dim() > 1 else float(h.norm())
            sin2 = (r_ / dist_.clamp(min=1e-3)) ** 2
            sel = (sin2 >= 1.0) | (((dn * cv_).sum(-1) / dist_.clamp(min=1e-3)) >= torch.sqrt((1.0 - sin2).clamp(min=0.0)))
            ix = torch.nonzero(sel).squeeze(1)
            if ix.numel() == 0:
                continue
            ck = c[ix] if c.dim() > 1 else c
            hk = h[ix] if h.dim() > 1 else h
            lo = (O[ix] - ck) @ R
            lp = (P[ix] - ck) @ R
            d = lp - lo
            inv = 1.0 / torch.where(d.abs() < 1e-6, torch.full_like(d, 1e-6), d)
            t1, t2 = (-hk - lo) * inv, (hk - lo) * inv
            tmin = torch.minimum(t1, t2).amax(1)
            tmax = torch.maximum(t1, t2).amin(1)
            hit[ix] |= (tmax >= tmin) & (tmin > 0.0) & (tmin < 0.97)  # enters the box strictly before the point
        out[s0:s0 + chunk] = hit
    return out


LidarOracleSource._behind_mover = _behind_mover_impl


def inside_any_box(p: torch.Tensor, boxes: list, margin: float = 0.4) -> torch.Tensor:
    """Points inside any of the given world boxes (centre, R box->world, half extents); ground zone included."""
    dev = p.device
    out = torch.zeros(p.shape[0], dtype=torch.bool, device=dev)
    for c, R, half in boxes:
        c_t, R_t, h_t = _t(c, dev), _t(R, dev), _t(half, dev)
        near = (p[:, :2] - c_t[:2]).norm(dim=1) < float(np.linalg.norm(half[:2])) + margin + 0.5
        idx = torch.nonzero(near).squeeze(1)
        if idx.numel() == 0:
            continue
        local = (p[idx] - c_t) @ R_t
        ins = (local[:, 0].abs() < h_t[0] + margin) & (local[:, 1].abs() < h_t[1] + margin) \
            & (local[:, 2] > -h_t[2] - 0.3) & (local[:, 2] < h_t[2] + 0.3)
        out[idx[ins]] = True
    return out
