"""The full map of a saved drive: every static point (world_map.npz) plus the vehicles that stood still.

`run_live.py --save_world DIR` keeps vehicles in a separate per-tick layer, so the static map has a vehicle-shaped
hole where each parked car stood. `parked_layer` recovers them from the per-tick layer: a point belongs to a standing
vehicle if its place is occupied at five instants spread over two seconds. The result is cached next to the world.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _hash(xyz: np.ndarray, voxel: float, origin: np.ndarray) -> np.ndarray:
    q = np.floor((xyz.astype(np.float64) - origin) / voxel).astype(np.int64)
    return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]


def _tick_points(f: Path):
    """Per-tick layer without our own car (it is drawn from the rig, not part of the map)."""
    z = np.load(f)
    xyz, T = z["xyz"], z["T_we"]
    e = (xyz.astype(np.float64) - T[:3, 3]) @ T[:3, :3]
    keep = ~((np.abs(e[:, 0] - 1.3) < 3.2) & (np.abs(e[:, 1]) < 1.5))
    return xyz[keep], z["rgb"][keep], z["radius"][keep]


def parked_layer(world: Path, step: int = 20, voxel: float = 0.15, out_voxel: float = 0.03):
    """Points of vehicles that stood still, in world coordinates: (xyz float32, rgb uint8, radius float16)."""
    world = Path(world)
    cache = world / "world_parked.npz"
    if cache.exists():
        z = np.load(cache)
        return z["xyz"], z["rgb"], z["radius"]
    ticks = sorted((world / "ticks").glob("*.npz"))
    origin = np.load(ticks[0])["T_we"][:3, 3] - 2000.0
    span = [0, step // 2, step, step * 3 // 2, step * 2]
    parts = []
    for k in range(0, len(ticks) - span[-1], step):
        xyz, rgb, rad = _tick_points(ticks[k])
        h = _hash(xyz, voxel, origin)
        ok = np.ones(len(h), bool)
        for o in span[1:]:
            ok &= np.isin(h, np.unique(_hash(_tick_points(ticks[k + o])[0], voxel, origin)))
        parts.append((xyz[ok], rgb[ok], rad[ok]))
    if not parts:
        e = np.zeros((0, 3), np.float32)
        return e, e.astype(np.uint8), np.zeros(0, np.float16)
    xyz, rgb, rad = (np.concatenate(p) for p in zip(*parts))
    _, idx = np.unique(_hash(xyz, out_voxel, origin), return_index=True)
    xyz, rgb, rad = xyz[idx], rgb[idx], rad[idx]
    np.savez(cache, xyz=xyz, rgb=rgb, radius=rad)
    return xyz, rgb, rad


def load_full_map(world: Path, parked: bool = True):
    """(xyz float32, rgb uint8, radius float16) of the whole drive; None if the world has no world_map.npz."""
    world = Path(world)
    f = world / "world_map.npz"
    if not f.exists():
        return None
    z = np.load(f)
    xyz, rgb, rad = z["xyz"], z["rgb"], z["radius"]
    if parked and (world / "ticks").exists():
        p = parked_layer(world)
        xyz, rgb, rad = np.concatenate([xyz, p[0]]), np.concatenate([rgb, p[1]]), np.concatenate([rad, p[2].astype(rad.dtype)])
    return xyz, rgb, rad


def clean_map(xyz, rgb, rad, cell: float = 0.2, min_block: int = 10, fill: float = 0.7, max_radius: float = 0.12):
    """Torch tensors on one device -> the map without loose points and with thin areas closed.

    Each point looks at the 3x3x3 block of `cell`-sized cells round it. Fewer than `min_block` points there: a loose
    point (salt-and-pepper in the air and on the ground), dropped. Otherwise its radius grows to the local point
    spacing (block area / count) so thinly observed surfaces draw closed instead of as separate dots.
    """
    import torch

    q = torch.floor((xyz - xyz.min(0).values) / cell).long() + 1
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    uq, inv, cnt = torch.unique(key, return_inverse=True, return_counts=True)
    blk = torch.zeros(len(uq), device=xyz.device)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                k2 = uq + (dx << 42) + (dy << 21) + dz
                pos = torch.searchsorted(uq, k2).clamp(max=len(uq) - 1)
                blk += torch.where(uq[pos] == k2, cnt[pos], torch.zeros_like(cnt[pos])).float()
    n = blk[inv]
    keep = n >= min_block
    spacing = torch.sqrt((3 * cell) ** 2 / n.clamp(min=1.0))  # points on a surface through the block
    r = torch.maximum(rad, (fill * spacing).clamp(max=max_radius))
    return xyz[keep], rgb[keep], r[keep]


def route(world: Path) -> np.ndarray:
    """Ego poses of the drive, N x 4 x 4."""
    return np.stack([np.load(f)["T_we"] for f in sorted((Path(world) / "ticks").glob("*.npz"))])
