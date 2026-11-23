"""LIVE.md 23 Nov (pre-post check): does the camera still move with the adapters? Per video, the global shift between
consecutive frames by phase correlation (cv2.phaseCorrelate on grey frames at half size, a Hann window), summed over
the video (total pan, px at full size) and its median per frame. Compares arms on the same scenes and seeds.
Usage: python scripts/camera_motion.py --out data/scores/camera_motion_<name>.json <run dir>/<subdir> [...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np


def shifts(mp4: Path) -> np.ndarray:
    prev, out, win = None, [], None
    with av.open(str(mp4)) as c:
        for fr in c.decode(video=0):
            g = cv2.cvtColor(fr.to_ndarray(format="rgb24"), cv2.COLOR_RGB2GRAY)
            g = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
            if win is None:
                win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
            if prev is not None:
                (dx, dy), _ = cv2.phaseCorrelate(prev, g, win)
                out.append((2 * dx, 2 * dy))
            prev = g
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("dirs", type=Path, nargs="+")
    a = ap.parse_args()
    res = {}
    for d in a.dirs:
        for mp4 in sorted(d.glob("*.mp4")):
            s = shifts(mp4)
            mag = np.hypot(s[:, 0], s[:, 1])
            res[f"{d.name}/{mp4.stem}"] = {"frames": int(len(s) + 1), "path_px": round(float(mag.sum()), 1),
                                           "median_px_per_frame": round(float(np.median(mag)), 2),
                                           "net_dx_px": round(float(s[:, 0].sum()), 1), "net_dy_px": round(float(s[:, 1].sum()), 1)}
            print(f"{d.name}/{mp4.stem}", res[f"{d.name}/{mp4.stem}"], flush=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
