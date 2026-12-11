"""PandaSet sequence index and raw readers (same interface as `AV2Log`).

PandaSet (Hesai + Scale AI) is licensed CC BY 4.0: commercial use is allowed with attribution. It is the
training and demo data for everything in this project that must stay free of non-commercial terms.

Layout of one sequence (`<root>/<seq>`), 80 frames at 10 Hz:
  camera/<cam>/NN.jpg, intrinsics.json (fx, fy, cx, cy), poses.json (camera -> world per frame), timestamps.json (s)
  lidar/NN.pkl.gz      DataFrame x, y, z, i, t, d in WORLD coordinates (d: 0 = spinning Pandar64, 1 = front PandarGT)
  lidar/poses.json, lidar/timestamps.json
  annotations/cuboids/NN.pkl.gz   uuid, label, yaw, stationary, position.x/y/z, dimensions.x/y/z (world frame)
Images are already undistorted. Camera frames follow the OpenCV convention (x right, y down, z forward).

The dataset has no vehicle frame. We define one from the spinning LiDAR's pose: x forward, y left, z up, origin
on the LiDAR's vertical axis `EGO_ABOVE_ROAD_M` above the road (the same place Argoverse 2 puts its ego frame).
"""

from __future__ import annotations

import gzip
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rv.data.av2_log import _REDUCED_FLAGS, CameraCalib
from rv.geometry.se3 import PoseTrack, make_se3, quat_to_rot

PANDASET_CAMERAS = ("front_camera", "front_left_camera", "front_right_camera", "left_camera", "right_camera", "back_camera")
EGO_ABOVE_ROAD_M = 0.33

# PandaSet label -> the category names the pipeline uses (Argoverse 2 vocabulary). Unlisted labels are static props.
LABELS = {
    "Car": "REGULAR_VEHICLE", "Pickup Truck": "REGULAR_VEHICLE", "Medium-sized Truck": "BOX_TRUCK",
    "Semi-truck": "TRUCK", "Bus": "BUS", "Other Vehicle - Construction Vehicle": "LARGE_VEHICLE",
    "Other Vehicle - Uncommon": "LARGE_VEHICLE", "Other Vehicle - Pedicab": "LARGE_VEHICLE",
    "Emergency Vehicle": "LARGE_VEHICLE", "Towed Object": "VEHICULAR_TRAILER", "Train": "LARGE_VEHICLE",
    "Tram / Subway": "LARGE_VEHICLE", "Motorcycle": "MOTORCYCLE", "Bicycle": "BICYCLE",
    "Motorized Scooter": "WHEELED_DEVICE", "Personal Mobility Device": "WHEELED_DEVICE",
    "Pedestrian": "PEDESTRIAN", "Pedestrian with Object": "PEDESTRIAN", "Animals - Other": "DOG",
}


def _pose(p: dict) -> np.ndarray:
    h, t = p["heading"], p["position"]
    return make_se3(quat_to_rot(np.array([h["w"], h["x"], h["y"], h["z"]], dtype=np.float64)),
                    np.array([t["x"], t["y"], t["z"]], dtype=np.float64))


def _rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> (w, x, y, z)."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0, 0.0, 0.0, 0.0]
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i], q[1 + j], q[1 + k] = 0.25 * s, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def _read_pkl(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def is_pandaset(path: str | Path) -> bool:
    p = Path(path).expanduser()
    return (p / "camera" / "front_camera" / "poses.json").exists() and (p / "lidar" / "poses.json").exists()


class PandaSetLog:
    def __init__(self, log_path: str | Path, cameras: tuple[str, ...] = PANDASET_CAMERAS):
        self.path = Path(log_path).expanduser()
        if not is_pandaset(self.path):
            raise FileNotFoundError(f"not a PandaSet sequence: {self.path}")
        self.log_id = f"pandaset_{self.path.name}"
        self.cameras = tuple(cameras)

        lidar_T = [_pose(p) for p in json.loads((self.path / "lidar" / "poses.json").read_text())]
        lidar_s = json.loads((self.path / "lidar" / "timestamps.json").read_text())
        self.lidar_ts = np.array([int(round(t * 1e9)) for t in lidar_s], dtype=np.int64)
        self._lidar_idx = {int(t): i for i, t in enumerate(self.lidar_ts)}

        # vehicle frame: the LiDAR frame turned so that x points forward and y left, moved down to the road
        self._T_lidar_ego = self._lidar_to_ego(lidar_T)
        ego_T = [T @ self._T_lidar_ego for T in lidar_T]
        self.ego_poses = PoseTrack(self.lidar_ts, np.stack([_rot_to_quat(T[:3, :3]) for T in ego_T]),
                                   np.stack([T[:3, 3] for T in ego_T]))

        self.cam_ts: dict[str, np.ndarray] = {}
        self._cam_idx: dict[str, dict[int, int]] = {}
        self.calib: dict[str, CameraCalib] = {}
        for cam in self.cameras:
            d = self.path / "camera" / cam
            ts = np.array([int(round(t * 1e9)) for t in json.loads((d / "timestamps.json").read_text())], dtype=np.int64)
            self.cam_ts[cam] = ts
            self._cam_idx[cam] = {int(t): i for i, t in enumerate(ts)}
            k = json.loads((d / "intrinsics.json").read_text())
            K = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]], dtype=np.float64)
            # the rig is rigid: camera -> ego from every frame, then the frame closest to the median translation
            poses = json.loads((d / "poses.json").read_text())
            rel = [np.linalg.inv(self.ego_poses.interp(int(t))) @ _pose(p) for t, p in zip(ts, poses)]
            tr = np.stack([T[:3, 3] for T in rel])
            best = int(np.argmin(np.linalg.norm(tr - np.median(tr, 0), axis=1)))
            h, w = cv2.imread(str(d / "00.jpg")).shape[:2]
            self.calib[cam] = CameraCalib(K, np.zeros(3), w, h, rel[best])

        # Pose samples at every camera's own trigger time too (camera pose and rigid rig give the ego pose), so the
        # ego pose at an image time is measured, not extrapolated from the previous LiDAR sweep.
        ts_all, q_all, t_all = [self.lidar_ts], [self.ego_poses.q], [self.ego_poses.t]
        for cam in self.cameras:
            poses = json.loads((self.path / "camera" / cam / "poses.json").read_text())
            inv = np.linalg.inv(self.calib[cam].T_ego_cam)
            Ts = [_pose(p) @ inv for p in poses]
            ts_all.append(self.cam_ts[cam])
            q_all.append(np.stack([_rot_to_quat(T[:3, :3]) for T in Ts]))
            t_all.append(np.stack([T[:3, 3] for T in Ts]))
        lidar_track = self.ego_poses
        self.ego_poses = PoseTrack(np.concatenate(ts_all), np.concatenate(q_all), np.concatenate(t_all))
        self.annotations = self._load_annotations(lidar_track)

    def _lidar_to_ego(self, lidar_T: list[np.ndarray]) -> np.ndarray:
        """Fixed transform ego -> LiDAR frame. Forward is the LiDAR axis the car travels along."""
        R0 = lidar_T[0][:3, :3]
        move = R0.T @ (lidar_T[-1][:3, 3] - lidar_T[0][:3, 3])  # travel direction in the first LiDAR frame
        up = np.array([0.0, 0.0, 1.0])
        fwd = np.array([0.0, 1.0, 0.0])  # PandaSet's LiDAR frame: y forward (used when the car stands still)
        if np.linalg.norm(move[:2]) > 2.0:
            a = int(np.argmax(np.abs(move[:2])))
            fwd = np.zeros(3)
            fwd[a] = np.sign(move[a])
        left = np.cross(up, fwd)
        R = np.stack([fwd, left, up], axis=1)  # columns: ego axes in the LiDAR frame
        pts = _read_pkl(self.path / "lidar" / "00.pkl.gz")
        if "d" in pts:
            pts = pts[pts.d == 0]
        local = (np.linalg.inv(lidar_T[0]) @ np.c_[pts[["x", "y", "z"]].values, np.ones(len(pts))].T).T[:, :3]
        near = local[(np.linalg.norm(local[:, :2], axis=1) < 12) & (np.linalg.norm(local[:, :2], axis=1) > 3)]
        road_z = float(np.percentile(near[:, 2], 10)) if len(near) > 100 else -1.9
        return make_se3(R, np.array([0.0, 0.0, road_z + EGO_ABOVE_ROAD_M]))

    def _load_annotations(self, track: PoseTrack) -> pd.DataFrame | None:
        d = self.path / "annotations" / "cuboids"
        if not d.is_dir():
            return None
        rows = []
        for i, ts in enumerate(self.lidar_ts):
            f = d / f"{i:02d}.pkl.gz"
            if not f.exists():
                continue
            c = _read_pkl(f)
            if "cuboids.sensor_id" in c and "cuboids.sibling_id" in c:  # the two LiDARs overlap: keep one copy
                dup = (c["cuboids.sensor_id"] == 1) & c["cuboids.sibling_id"].isin(c.uuid)
                c = c[~dup]
            c = c[c.label.isin(LABELS.keys())]
            if len(c) == 0:
                continue
            T_ew = np.linalg.inv(track.interp(int(ts)))
            pos = c[["position.x", "position.y", "position.z"]].values.astype(np.float64)
            pos = pos @ T_ew[:3, :3].T + T_ew[:3, 3]
            ego_yaw = np.arctan2(T_ew[1, 0], T_ew[0, 0])
            # PandaSet: yaw 0 = the box's length (dimensions.y) along world +y; ours: heading = direction of the length
            yaw = c.yaw.values.astype(np.float64) + np.pi / 2 + ego_yaw
            rows.append(pd.DataFrame({
                "timestamp_ns": int(ts), "track_uuid": c.uuid.values, "category": c.label.map(LABELS).values,
                "length_m": c["dimensions.y"].values, "width_m": c["dimensions.x"].values, "height_m": c["dimensions.z"].values,
                "qw": np.cos(yaw / 2), "qx": 0.0, "qy": 0.0, "qz": np.sin(yaw / 2),
                "tx_m": pos[:, 0], "ty_m": pos[:, 1], "tz_m": pos[:, 2],
            }))
        return pd.concat(rows, ignore_index=True) if rows else None

    def image_path(self, cam: str, ts_ns: int) -> Path:
        return self.path / "camera" / cam / f"{self._cam_idx[cam][int(ts_ns)]:02d}.jpg"

    def read_image(self, cam: str, ts_ns: int, scale: int = 1) -> np.ndarray:
        img = cv2.imread(str(self.image_path(cam, ts_ns)), _REDUCED_FLAGS[scale])
        if img is None:
            raise IOError(f"failed to read {self.image_path(cam, ts_ns)}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def scaled_K(self, cam: str, width: int, height: int) -> np.ndarray:
        c = self.calib[cam]
        K = c.K.copy()
        K[0] *= width / c.width
        K[1] *= height / c.height
        return K

    def read_lidar(self, ts_ns: int) -> pd.DataFrame:
        """Points (x, y, z, intensity) in the ego frame at the sweep timestamp."""
        df = _read_pkl(self.path / "lidar" / f"{self._lidar_idx[int(ts_ns)]:02d}.pkl.gz")
        T = np.linalg.inv(self.ego_poses.interp(int(ts_ns)))
        p = df[["x", "y", "z"]].values.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
        return pd.DataFrame({"x": p[:, 0].astype(np.float32), "y": p[:, 1].astype(np.float32),
                             "z": p[:, 2].astype(np.float32), "intensity": df["i"].values.astype(np.float32)})
