#!/usr/bin/env python
"""Drone fly-through of the saved full map of a drive (no replay, no movers: the persistent 3D map on its own).

The map is written by `run_live.py --save_world DIR` (DIR/world_map.npz). The camera flies low along the driven
route, climbs at the end, circles the whole map from above and comes back down to the start.

  python scripts/fly_map.py --world ~/data/worlds/miami --out miami_map.mp4 [--seconds 45] [--width 1920]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rv.compose.background import background  # noqa: E402
from rv.compose.cleanup import clean_render  # noqa: E402
from rv.compose.fill import ground_fill  # noqa: E402
from rv.geometry.camera import intrinsics_from_fov, look_at  # noqa: E402
from rv.runtime.device import pick_device  # noqa: E402
from rv.runtime.video import VideoWriter  # noqa: E402
from rv.splat.raster_metal import render  # noqa: E402
from rv.viz.full_map import clean_map, load_full_map, route  # noqa: E402


def _board_c() -> float:
    """Hottest thermal zone in deg C (Linux); 0 where it cannot be read."""
    t = 0.0
    for f in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            t = max(t, int(f.read_text()) / 1000.0)
        except (OSError, ValueError):
            pass
    return t


def orbit(T: np.ndarray, high_h: float):
    """One circle round the middle of the route, looking at it."""
    p = T[:, :3, 3]
    L = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    c = p[len(p) // 2]
    R = max(45.0, 0.38 * L)
    a = np.linspace(0, 2 * np.pi, 25) + np.arctan2(*(p[0] - c)[[1, 0]])
    eyes = c + np.stack([R * np.cos(a), R * np.sin(a), np.full_like(a, high_h)], 1)
    eyes[-1] = eyes[0]
    tgts = np.repeat((c + np.array([0, 0, 2.0]))[None], len(a), 0)
    u = np.linspace(0, 1, len(a)) * 2 * np.pi * R
    return CubicSpline(u, eyes, bc_type="periodic"), CubicSpline(u, tgts), float(u[-1]), p


def flight(T: np.ndarray, low_h: float, high_h: float):
    """Keyframes (eye, target) in world coordinates and their arc-length parameter."""
    p = T[:, :3, 3]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    L = float(s[-1])
    fwd0, fwd1 = T[0, :3, 0], T[-1, :3, 0]

    def at(d):  # route position at distance d, continued straight before the start and past the end
        if d < 0:
            return p[0] + fwd0 * d
        if d > L:
            return p[-1] + fwd1 * (d - L)
        return np.array([np.interp(d, s, p[:, k]) for k in range(3)])

    up = np.array([0, 0, 1.0])
    eyes, tgts = [], []
    for d in np.arange(-20.0, L - 10.0, 12.0):  # low along the route
        eyes.append(at(d) + up * low_h)
        tgts.append(at(d + 35.0) + up * 0.5)
    c = at(L / 2)
    R = max(60.0, 0.55 * L)
    a0 = np.arctan2(*(eyes[-1] - c)[[1, 0]])
    r0 = float(np.linalg.norm((eyes[-1] - c)[:2]))
    n = 14
    for k in range(1, n + 1):  # climb, then circle the whole map
        f = k / n
        a = a0 + f * 2 * np.pi * 0.85
        r = r0 + (R - r0) * min(1.0, f * 3)
        hgt = low_h + (high_h - low_h) * np.sin(np.pi * min(1.0, f * 1.15) / 2) ** 2
        if f > 0.75:
            hgt = high_h - (high_h - 3 * low_h) * (f - 0.75) / 0.25
        eyes.append(c + np.array([r * np.cos(a), r * np.sin(a), hgt]))
        tgts.append(c * (1 - 0.0) + up * 0.5)
    eyes, tgts = np.array(eyes), np.array(tgts)
    u = np.concatenate([[0], np.cumsum(np.maximum(np.linalg.norm(np.diff(eyes, axis=0), axis=1), 6.0))])
    return CubicSpline(u, eyes), CubicSpline(u, tgts), float(u[-1]), p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--low", type=float, default=5.0, help="height of the low pass along the route (m)")
    ap.add_argument("--high", type=float, default=70.0, help="height of the circle over the map (m)")
    ap.add_argument("--hfov", type=float, default=75.0)
    ap.add_argument("--no_parked", action="store_true", help="leave the parked vehicles out")
    ap.add_argument("--orbit", action="store_true", help="one circle round the map instead of the full flight")
    ap.add_argument("--raw_map", action="store_true", help="skip the map clean-up (loose points, thin areas)")
    ap.add_argument("--repair", action="store_true", help="run the one-step repair pass (NVIDIA Difix) over every "
                    "frame, with the temporal history of the drive pipeline; render width should be 1440")
    ap.add_argument("--frames_dir", default=None, help="keep the frames here as jpg and continue an interrupted "
                    "render from them; the video is encoded at the end")
    ap.add_argument("--stills", type=int, default=0, help="write this many evenly spaced jpg frames instead of a video")
    a = ap.parse_args()
    world = Path(a.world).expanduser()
    dev = pick_device()
    m = load_full_map(world, parked=not a.no_parked)
    if m is None:
        sys.exit(f"{world} has no world_map.npz (run run_live.py with --save_world)")
    xyz = torch.from_numpy(m[0]).to(dev)
    rgb = torch.from_numpy(m[1]).to(dev).float() / 255
    rad = torch.from_numpy(m[2].astype(np.float32)).to(dev)
    if not a.raw_map:
        n0 = len(xyz)
        xyz, rgb, rad = clean_map(xyz, rgb, rad)
        print(f"map clean-up: {n0 - len(xyz)} loose points removed ({100 * (n0 - len(xyz)) / n0:.1f} %)", flush=True)
    meta = np.load(world / "static.npz")
    T = route(world)
    eye_s, tgt_s, U, p = orbit(T, a.high) if a.orbit else flight(T, a.low, a.high)
    W = a.width // 16 * 16
    H = int(round(W * 9 / 16 / 2) * 2)
    K = torch.tensor(intrinsics_from_fov(W, H, a.hfov), dtype=torch.float32, device=dev)
    mr = max(2, int(round(int(meta["max_radius_px"]) * W / 1440)))
    n = int(a.seconds * a.fps)
    idx = range(n) if not a.stills else [int(i) for i in np.linspace(0, n - 1, a.stills)]
    fdir = Path(a.frames_dir).expanduser() if a.frames_dir and not a.stills else None
    if fdir is not None:
        fdir.mkdir(parents=True, exist_ok=True)
    wr = None if a.stills or fdir is not None else VideoWriter(str(Path(a.out).expanduser()), a.fps, (W, H))
    refiner = stab = None
    if a.repair:
        from rv.compose.temporal_stab import TemporalStabilizer
        from rv.generator.difix_refiner import DifixRefiner

        refiner = DifixRefiner(dev, width=W, height=(H + 15) // 16 * 16)
        if not a.stills:
            stab = TemporalStabilizer(alpha=0.8, alpha_mover=0.5, clamp_gamma=1.25)
    print(f"{len(xyz)} points, flight {U:.0f} m, {len(idx)} frames at {W}x{H}", flush=True)
    with torch.no_grad():
        duty = float(os.environ.get("RV_DUTY", 1.0))
        hot_c = float(os.environ.get("RV_PAUSE_ABOVE_C", 0))
        for j, i in enumerate(idx):
            wall = time.perf_counter()
            if fdir is not None and (fdir / f"{j:05d}.jpg").exists():
                continue
            f = i / max(1, n - 1)
            if not a.orbit:
                f = f * f * (3 - 2 * f) * 0.3 + f * 0.7  # ease in and out
            eye, tgt = eye_s(f * U), tgt_s(f * U)
            gz = float(p[np.argmin(np.linalg.norm(p[:, :2] - eye[:2], axis=1)), 2]) - 0.33
            eye[2] = max(eye[2], gz + 1.5)
            T_wc = look_at(eye, tgt)
            T_cw = torch.tensor(np.linalg.inv(T_wc), dtype=torch.float32, device=dev)
            out = render(xyz, rgb, rad, K, T_cw, W, H, max_radius_px=mr, fill_holes=int(meta["fill_holes"]), near=1.0)
            bg = background(K, T_wc, gz, H, W)
            T_wct = torch.tensor(T_wc, dtype=torch.float32, device=dev)
            al, de = clean_render(out.rgb, out.alpha, out.depth, K, T_wct, gz)
            img = ground_fill(out.rgb, al, de, K, T_wct, gz, bg, fade_m=250.0)
            if refiner is not None:
                hist = valid = mover = None
                if stab is not None:
                    hist, valid, mover = stab.warp(out.depth, torch.tensor(T_wc, dtype=torch.float64, device=dev), K, i / a.fps)
                img = refiner(img.clamp(0, 1))
                if stab is not None:
                    if hist is not None:
                        img = stab.blend(img, hist, valid, mover if mover is not None else torch.zeros_like(valid))
                    stab.push(img.clamp(0, 1))
            arr = (img.clamp(0, 1) * 255).byte().cpu().numpy()[..., ::-1]
            if fdir is not None:
                cv2.imwrite(str(fdir / f"{j:05d}.tmp.jpg"), arr, [cv2.IMWRITE_JPEG_QUALITY, 96])
                os.replace(fdir / f"{j:05d}.tmp.jpg", fdir / f"{j:05d}.jpg")
            elif wr is None:
                cv2.imwrite(f"{a.out}_{j:02d}.jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            else:
                wr.write(arr)
            if j % 100 == 0:
                print(f"frame {j}/{len(idx)}", flush=True)
            if duty < 1.0:  # thermal duty cycle, as in run_live.py
                time.sleep((time.perf_counter() - wall) * (1.0 / duty - 1.0))
            while hot_c > 0 and _board_c() > hot_c:  # shared or passively cooled machines: wait instead of overheating
                time.sleep(5.0)
    if fdir is not None:
        wr = VideoWriter(str(Path(a.out).expanduser()), a.fps, (W, H))
        for j in range(len(idx)):
            wr.write(cv2.imread(str(fdir / f"{j:05d}.jpg")))
    if wr is not None:
        wr.release()
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
