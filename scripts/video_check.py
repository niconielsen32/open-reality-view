#!/usr/bin/env python
"""Frame-to-frame consistency check that matches what a viewer sees (W74).

The mean flow-compensated residual (flicker_flow.py) is blind to regions that switch source from frame to frame
(a blurry patchwork scores better than real video). This reports the share of POPPING pixels (residual > 10 grey
levels after motion compensation) for the far (top) and near (bottom) half of the chase view, and writes zoomed
sheets of 8 consecutive frames at fixed regions so boundaries / patches can be compared by eye.

  python scripts/video_check.py runs/<run> [--frames 100 180] [--regions 380,90,700,330 740,150,1060,390]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--frames", type=int, nargs="*", default=[100, 180])
    ap.add_argument("--regions", nargs="*", default=["380,90,700,330", "740,150,1060,390"])
    a = ap.parse_args()
    run = Path(a.run)
    fm = run / "flicker" / "flow_maps.npy"
    if not fm.exists():
        subprocess.run([sys.executable, str(Path(__file__).with_name("flicker_flow.py")), str(run / "demo.mp4"),
                        "--out", str(run / "flicker")], check=True, stdout=subprocess.DEVNULL)
    m = np.load(fm).astype(np.float32)
    H = m.shape[1]
    print(f"{run.name}: mean {m.mean():.2f}  popping>10: far half {(m[:, :H // 2] > 10).mean() * 100:.2f}%  "
          f"near half {(m[:, H // 2:] > 10).mean() * 100:.2f}%  popping>20: {(m > 20).mean() * 100:.2f}%")
    cap = cv2.VideoCapture(str(run / "demo.mp4"))
    out = run / "video_check"
    out.mkdir(exist_ok=True)
    for f0 in a.frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        fr = [cap.read()[1] for _ in range(8)]
        if any(f is None for f in fr):  # clip shorter than this sample point
            continue
        for ri, reg in enumerate(a.regions):
            x0, y0, x1, y1 = map(int, reg.split(","))
            rows = [np.hstack([cv2.resize(f[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                               for f in fr[i:i + 4]]) for i in (0, 4)]
            cv2.imwrite(str(out / f"zoom_f{f0}_r{ri}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
