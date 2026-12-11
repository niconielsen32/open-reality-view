"""1920x1080 live composite: Reality View (chase cam) + the 7 input cameras + HUD.

  +-----------------------------+-------------+
  |                             | front_left  |
  |   Reality View 1440x810     | front_center|
  |                             | front_right |
  +------+------+------+--------+-------------+
  | sideL| rearL| rearR| sideR  |    HUD      |
  +------+------+------+--------+-------------+
"""

from __future__ import annotations

import cv2
import numpy as np

from rv.data.harness import FrameSet
from rv.viz.grid_viewer import ACCENT, GREY, WARN, WHITE, _fit, _text

MAIN_W, MAIN_H = 1440, 810
SIDE_W, CELL_H = 480, 270
BOTTOM = ["ring_side_left", "ring_rear_left", "ring_rear_right", "ring_side_right"]
RIGHT = ["ring_front_left", "ring_front_center", "ring_front_right"]
# Tesla HW4 (6 cameras): same places in the layout
TESLA_RIGHT = ["left_pillar", "front", "right_pillar"]
TESLA_BOTTOM = ["left_repeater", "back", None, "right_repeater"]
# PandaSet (6 cameras)
PANDA_RIGHT = ["front_left_camera", "front_camera", "front_right_camera"]
PANDA_BOTTOM = ["left_camera", "back_camera", None, "right_camera"]


def _cam_cell(fs: FrameSet, cam: str, w: int, h: int) -> np.ndarray:
    if cam not in fs.images:
        c = np.zeros((h, w, 3), np.uint8)
        _text(c, f"{cam.replace('ring_', '').replace('_camera', '')}: no frame", (8, 20), 0.5, WARN)
        return c
    img = fs.images[cam]
    step = max(1, min(img.shape[0] // h, img.shape[1] // w))  # cheap pre-decimation of full-res frames
    c = _fit(cv2.cvtColor(np.ascontiguousarray(img[::step, ::step]), cv2.COLOR_RGB2BGR), w, h)
    _text(c, cam.replace("ring_", "").replace("_camera", ""), (8, 20), 0.5, ACCENT)
    return c


def compose(fs: FrameSet, main_bgr: np.ndarray, hud: dict, layout: str = "grid") -> np.ndarray:
    if layout == "cinema":  # full-frame Reality View with a small live front-camera inset (for filming)
        canvas = cv2.resize(main_bgr, (1920, 1080), interpolation=cv2.INTER_LINEAR) if main_bgr.shape[1] != 1920 else main_bgr.copy()
        front = "ring_front_center" if "ring_front_center" in fs.images else next(iter(fs.images))
        inset = _cam_cell(fs, front, 270, 358)
        canvas[24:24 + 358, 1920 - 24 - 270:1920 - 24] = inset
        cv2.rectangle(canvas, (1920 - 24 - 270, 24), (1920 - 24, 24 + 358), (240, 240, 240), 1)
        _text(canvas, "REALITY VIEW", (32, 52), 1.0, WHITE, 2)
        _text(canvas, f"t {hud['t']:5.2f}s   {hud['geometry']}", (32, 84), 0.5, GREY)
        return canvas
    canvas = np.zeros((1080, 1920, 3), np.uint8)
    canvas[:MAIN_H, :MAIN_W] = cv2.resize(main_bgr, (MAIN_W, MAIN_H), interpolation=cv2.INTER_LINEAR)
    _text(canvas, "REALITY VIEW", (24, 44), 0.9, WHITE, 2)
    _text(canvas, hud.get("geometry", ""), (24, 74), 0.5, GREY)
    tesla = "front" in fs.images
    right, bottom = (TESLA_RIGHT, TESLA_BOTTOM) if tesla else (RIGHT, BOTTOM)
    if "front_camera" in fs.images:
        right, bottom = PANDA_RIGHT, PANDA_BOTTOM
    if layout == "demo":
        _text(canvas, f"live world model from {len(fs.images)} cameras  |  causal  |  follow camera", (24, MAIN_H - 16), 0.5, GREY)
    else:
        _text(canvas, "a/d orbit  w/s height  z/x distance  t top-down  r reset  q quit", (24, MAIN_H - 16), 0.45, GREY)
    for i, cam in enumerate(right):
        canvas[i * CELL_H : (i + 1) * CELL_H, MAIN_W:] = _cam_cell(fs, cam, SIDE_W, CELL_H)
    bw = MAIN_W // 4
    for i, cam in enumerate(bottom):
        if cam is not None:
            canvas[MAIN_H:, i * bw : (i + 1) * bw] = _cam_cell(fs, cam, bw, CELL_H)

    hud_img = np.full((CELL_H, SIDE_W, 3), 12, np.uint8)
    lines = [
        f"tick {fs.tick_idx:4d}/{hud['num_ticks']}   t {hud['t']:5.2f}s",
        f"rate {hud['fps']:5.1f} Hz (target {hud['target_hz']:.0f})  dropped {hud['dropped']}",
        f"gaussians  static {hud['n_static'] / 1e3:6.0f}k  dyn {hud['n_dynamic'] / 1e3:4.1f}k",
    ] + [f"  {k:<10s}{v:6.1f} ms" for k, v in hud["stages"].items()]
    for i, s in enumerate(lines):
        _text(hud_img, s, (12, 24 + 21 * i), 0.47, WARN if "dropped" in s and hud["dropped"] else WHITE)
    canvas[MAIN_H:, MAIN_W:] = hud_img
    return canvas
