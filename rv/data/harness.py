"""Live replay harness: streams a recorded log one tick at a time, strictly causally.

Contract (docs/DESIGN.md section 6.4):
  - Ticks come from the reference camera (ring_front_center) at its native rate, or a lower `rate_hz`.
  - Frame set at tick t: for each camera, the latest frame with timestamp <= t, rejected if older than
    `max_skew_ms`. AV2 fires its ring cameras staggered over one 50 ms cycle (skews up to 42.5 ms), so
    the default limit is 55 ms (one period + margin), not 30 ms.
  - Ego pose is interpolated at each image's own timestamp using only pose samples <= t.
  - realtime=True sleeps to match the wall clock and drops ticks if the consumer falls behind.
  - Every data read goes through `CausalClock.check`, which raises FutureFrameAccess for ts > now.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from rv.data.av2_log import RING_CAMERAS, AV2Log


class FutureFrameAccess(RuntimeError):
    """Raised when anything tries to read data stamped after the current tick."""


class CausalClock:
    def __init__(self) -> None:
        self.now_ns: int | None = None
        self.max_read_ns: int = -1  # latest timestamp ever read; tests assert it never exceeds now
        self.n_reads = 0

    def check(self, ts_ns: int, what: str) -> None:
        if self.now_ns is None:
            raise FutureFrameAccess(f"{what} @ {ts_ns}: clock not started")
        if ts_ns > self.now_ns:
            raise FutureFrameAccess(f"{what} @ {ts_ns} is {(ts_ns - self.now_ns) / 1e6:.2f} ms in the future")
        self.max_read_ns = max(self.max_read_ns, int(ts_ns))
        self.n_reads += 1


@dataclass
class FrameSet:
    tick_idx: int
    tick_ts_ns: int
    images: dict[str, np.ndarray]  # HxWx3 uint8 RGB
    image_ts_ns: dict[str, int]
    K: dict[str, np.ndarray]  # scaled to the delivered image size
    T_ego_cam: dict[str, np.ndarray]
    T_world_ego_at_image: dict[str, np.ndarray]
    T_world_ego_at_tick: np.ndarray
    skew_ms: dict[str, float] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)  # cameras rejected for staleness
    dropped_before: int = 0  # ticks dropped since the previous FrameSet (realtime mode)
    decode_ms: float = 0.0


@dataclass
class HarnessStats:
    ticks_total: int = 0
    ticks_delivered: int = 0
    ticks_dropped: int = 0
    missing_frames: dict[str, int] = field(default_factory=dict)
    skew_ms: dict[str, list[float]] = field(default_factory=dict)

    def summary(self) -> dict:
        sk = {
            c: {"mean": float(np.mean(v)), "max": float(np.max(v)), "min": float(np.min(v))}
            for c, v in self.skew_ms.items()
            if v
        }
        return {
            "ticks_total": self.ticks_total,
            "ticks_delivered": self.ticks_delivered,
            "ticks_dropped": self.ticks_dropped,
            "missing_frames": self.missing_frames,
            "skew_ms": sk,
        }


class ReplayHarness:
    def __init__(
        self,
        log_path: str | Path,
        rate_hz: float | None = None,
        realtime: bool = True,
        cameras: tuple[str, ...] = RING_CAMERAS,
        ref_camera: str = "ring_front_center",
        max_skew_ms: float = 55.0,
        decode_scale: int = 2,
        speed: float = 1.0,
        max_ticks: int | None = None,
        decode_threads: int = 8,
        start_s: float = 0.0,
    ):
        if (Path(log_path).expanduser() / "videos" / "metadata.jsonl").exists():  # Tesla dashcam layout
            from rv.data.tesla_log import TESLA_CAMERAS, TeslaLog

            cameras = TESLA_CAMERAS if cameras == RING_CAMERAS else cameras
            ref_camera = "front" if ref_camera == "ring_front_center" else ref_camera
            self._log = TeslaLog(log_path, cameras)
        elif (Path(log_path).expanduser() / "camera" / "front_camera" / "poses.json").exists():  # PandaSet layout
            from rv.data.pandaset_log import PANDASET_CAMERAS, PandaSetLog

            cameras = PANDASET_CAMERAS if cameras == RING_CAMERAS else cameras
            ref_camera = "front_camera" if ref_camera == "ring_front_center" else ref_camera
            max_skew_ms = max(max_skew_ms, 105.0)  # 10 Hz cameras fired as the LiDAR sweeps past them
            self._log = PandaSetLog(log_path, cameras)
        else:
            self._log = AV2Log(log_path, cameras)
        self.log_id = self._log.log_id
        self.cameras = self._log.cameras
        self.ref_camera = ref_camera
        self.realtime = realtime
        self.max_skew_ns = int(max_skew_ms * 1e6)
        self.decode_scale = decode_scale
        self.speed = speed
        self.clock = CausalClock()
        self.stats = HarnessStats(missing_frames={c: 0 for c in self._log.cameras}, skew_ms={c: [] for c in self._log.cameras})
        self._pool = ThreadPoolExecutor(max_workers=decode_threads)

        ticks = self._log.cam_ts[ref_camera]
        if rate_hz is not None:
            period = int(1e9 / rate_hz)
            keep, last = [], None
            for ts in ticks:
                if last is None or ts - last >= period - 1_000_000:  # 1 ms tolerance for jitter
                    keep.append(ts)
                    last = ts
            ticks = np.array(keep, dtype=np.int64)
        if start_s > 0:  # start mid-drive (as if the system was switched on there: still causal)
            ticks = ticks[ticks >= ticks[0] + int(start_s * 1e9)]
        self._ticks = ticks[:max_ticks] if max_ticks else ticks
        self.native_rate_hz = 1e9 / float(np.median(np.diff(self._log.cam_ts[ref_camera])))
        self.tick_rate_hz = 1e9 / float(np.median(np.diff(self._ticks))) if len(self._ticks) > 1 else 0.0

    # ---- metadata that is safe to expose (static calibration, clip length) ----
    @property
    def num_ticks(self) -> int:
        return len(self._ticks)

    @property
    def duration_s(self) -> float:
        return (self._ticks[-1] - self._ticks[0]) / 1e9

    def calibration(self, cam: str):
        return self._log.calib[cam]

    # ---- causal accessors (training/eval helpers; runtime gets everything via FrameSet) ----
    def ego_pose(self, ts_ns: int) -> np.ndarray:
        self.clock.check(ts_ns, "ego_pose")
        return self._log.ego_poses.interp(ts_ns, horizon_ns=self.clock.now_ns)

    def read_image(self, cam: str, ts_ns: int) -> np.ndarray:
        self.clock.check(ts_ns, f"image/{cam}")
        return self._log.read_image(cam, ts_ns, self.decode_scale)

    def latest_lidar(self) -> tuple[int, pd.DataFrame] | None:
        i = int(np.searchsorted(self._log.lidar_ts, self.clock.now_ns, side="right")) - 1
        if i < 0:
            return None
        ts = int(self._log.lidar_ts[i])
        self.clock.check(ts, "lidar")
        return ts, self._log.read_lidar(ts)

    def latest_annotations(self) -> tuple[int, pd.DataFrame] | None:
        """3D cuboids (ego frame) from the latest annotated sweep <= now. Eval/training only."""
        recent = self.recent_annotations(1)
        return recent[0] if recent else None

    def recent_annotations(self, n: int = 2) -> list[tuple[int, pd.DataFrame]]:
        """The last n annotated sweeps <= now, newest first. Eval/training only."""
        ann = self._log.annotations
        if ann is None:
            return []
        if not hasattr(self, "_ann_ts"):
            self._ann_ts = np.unique(ann.timestamp_ns.values)
        i = int(np.searchsorted(self._ann_ts, self.clock.now_ns, side="right"))
        out = []
        for ts in self._ann_ts[max(i - n, 0) : i][::-1]:
            self.clock.check(int(ts), "annotations")
            out.append((int(ts), ann[ann.timestamp_ns == ts]))
        return out

    # ---- streaming ----
    def _build(self, idx: int, dropped_before: int) -> FrameSet:
        t = int(self._ticks[idx])
        self.clock.now_ns = t
        chosen: dict[str, int] = {}
        missing = []
        for cam in self.cameras:
            ts_arr = self._log.cam_ts[cam]
            j = int(np.searchsorted(ts_arr, t, side="right")) - 1
            if j < 0 or t - ts_arr[j] > self.max_skew_ns:
                missing.append(cam)
                self.stats.missing_frames[cam] += 1
                continue
            chosen[cam] = int(ts_arr[j])

        t0 = time.perf_counter()
        futs = {cam: self._pool.submit(self.read_image, cam, ts) for cam, ts in chosen.items()}
        images = {cam: f.result() for cam, f in futs.items()}
        decode_ms = (time.perf_counter() - t0) * 1e3

        K, T_ec, T_we, skew = {}, {}, {}, {}
        for cam, ts in chosen.items():
            h, w = images[cam].shape[:2]
            K[cam] = self._log.scaled_K(cam, w, h)
            T_ec[cam] = self._log.calib[cam].T_ego_cam
            T_we[cam] = self.ego_pose(ts)
            skew[cam] = (t - ts) / 1e6
            self.stats.skew_ms[cam].append(skew[cam])

        return FrameSet(
            tick_idx=idx,
            tick_ts_ns=t,
            images=images,
            image_ts_ns=chosen,
            K=K,
            T_ego_cam=T_ec,
            T_world_ego_at_image=T_we,
            T_world_ego_at_tick=self.ego_pose(t),
            skew_ms=skew,
            missing=missing,
            dropped_before=dropped_before,
            decode_ms=decode_ms,
        )

    def __iter__(self) -> Iterator[FrameSet]:
        n = len(self._ticks)
        self.stats.ticks_total = n
        first = int(self._ticks[0])
        wall0 = time.perf_counter()
        idx = 0
        while idx < n:
            if self.realtime:
                sim_now = first + int((time.perf_counter() - wall0) * 1e9 * self.speed)
                # latest tick that has "arrived"; everything between idx and it is dropped
                latest = int(np.searchsorted(self._ticks, sim_now, side="right")) - 1
                if latest < idx:
                    time.sleep((self._ticks[idx] - sim_now) / 1e9 / self.speed)
                    latest = idx
                dropped = latest - idx
                self.stats.ticks_dropped += dropped
                idx = latest
            else:
                dropped = 0
            fs = self._build(idx, dropped)
            self.stats.ticks_delivered += 1
            yield fs
            idx += 1

    def close(self) -> None:
        self._pool.shutdown(wait=False)
