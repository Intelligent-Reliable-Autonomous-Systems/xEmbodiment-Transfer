"""calibrate_lenovo_camera.py.

One-time intrinsic calibration of the Lenovo ThinkPad P1 Gen 7 webcam with a printed checkerboard.
The result (``K``, distortion ``dist``, reprojection error) is stored under the ``"<W>x<H>"`` key of
``kinova_lfd/envs/base/cameras/calibration/lenovo_p1_gen7.yaml``, which ``LenovoCamera`` loads.
Calibrate each resolution you record at (the 4:3 and 16:9 modes are different sensor crops).

Controls in the preview window:
  Space -> capture the current view (only when the whole board is detected)
  C     -> calibrate from the captured views and save
  Q/Esc -> quit without saving

Tips: capture 20+ views with the board filling different parts of the image (corners and edges
included), tilted up to ~45 degrees, at a few distances. Measure the printed square size.

Example::

    python scripts/calibrate_lenovo_camera.py --cols 9 --rows 6 --square-mm 25 --width 640 --height 480

Written by Will Solow, 2026.
"""

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from kinova_lfd.envs.base.cameras.lenovo_camera import (
    DEFAULT_CALIBRATION_PATH,
    SUPPORTED_RESOLUTIONS,
    open_capture,
    resolution_key,
    save_calibration,
)


def build_parser() -> argparse.ArgumentParser:
    """CLI arguments for the calibration tool."""
    parser = argparse.ArgumentParser(description="Calibrate the Lenovo webcam intrinsics with a checkerboard.")
    parser.add_argument("--cols", type=int, default=9, help="Inner corners along the board's width.")
    parser.add_argument("--rows", type=int, default=6, help="Inner corners along the board's height.")
    parser.add_argument("--square-mm", type=float, default=25.0, help="Printed square edge length (mm).")
    parser.add_argument("--width", type=int, default=640, help="Stream width (px).")
    parser.add_argument("--height", type=int, default=480, help="Stream height (px).")
    parser.add_argument("--device", type=str, default="0", help="V4L2 index or path of the RGB camera.")
    parser.add_argument("--min-views", type=int, default=15, help="Views required before calibrating.")
    parser.add_argument("--output", type=Path, default=DEFAULT_CALIBRATION_PATH, help="Calibration YAML to update.")
    return parser


def calibrate(
    views: list[np.ndarray], cols: int, rows: int, square_m: float, size_wh: tuple[int, int]
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run ``cv2.calibrateCamera`` on detected corner sets; returns ``(rms_px, K, dist)``."""
    board = np.zeros((rows * cols, 3), np.float32)
    board[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    rms, K, dist, _, _ = cv2.calibrateCamera([board] * len(views), views, size_wh, None, None)
    return float(rms), K, dist.reshape(-1)


def main(argv: list[str] | None = None) -> int:
    """Capture checkerboard views, calibrate, and save; returns 0 if a calibration was saved."""
    args = build_parser().parse_args(argv)
    if re.search(r"GUI:\s+NONE", cv2.getBuildInformation()):
        raise SystemExit(
            "OpenCV has no GUI support (opencv-python-headless overwrote opencv-python). Fix with:\n"
            f"  pip install --force-reinstall --no-deps opencv-python=={cv2.__version__}.*"
        )
    if (args.width, args.height) not in SUPPORTED_RESOLUTIONS:
        raise SystemExit(f"Unsupported resolution {args.width}x{args.height}. Use one of {SUPPORTED_RESOLUTIONS}.")
    device = int(args.device) if args.device.isdigit() else args.device
    pattern = (args.cols, args.rows)
    window = f"Lenovo calibration {resolution_key(args.width, args.height)}"

    cap = open_capture(device, args.width, args.height, 30)
    views: list[np.ndarray] = []
    saved = False
    print("Controls: Space -> capture view, C -> calibrate & save, Q/Esc -> quit.")
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
            shown = bgr.copy()
            for c in views:  # previously captured views, to show image coverage
                for x, y in c.reshape(-1, 2)[[0, args.cols - 1, -args.cols, -1]]:
                    cv2.circle(shown, (int(x), int(y)), 3, (255, 128, 0), -1)
            if found:
                cv2.drawChessboardCorners(shown, pattern, corners, found)
            status = f"views {len(views)}/{args.min_views}  board {'OK' if found else '--'}  [Space] add [C] calibrate"
            cv2.putText(
                shown, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if found else (0, 0, 255), 2
            )
            cv2.imshow(window, shown)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and found:
                views.append(corners.astype(np.float32))
                print(f"Captured view {len(views)}")
            if key == ord("c"):
                if len(views) < args.min_views:
                    print(f"Need at least {args.min_views} views (have {len(views)}).")
                    continue
                rms, K, dist = calibrate(
                    views, args.cols, args.rows, args.square_mm / 1000.0, (args.width, args.height)
                )
                print(f"RMS reprojection error: {rms:.3f} px\nK =\n{K}\ndist = {dist}")
                if rms > 1.0:
                    print("Warning: error above 1 px; consider recapturing with more varied, sharper views.")
                save_calibration(
                    args.output, args.width, args.height, K, dist,
                    rms_px=rms, num_views=len(views), board=f"{args.cols}x{args.rows}@{args.square_mm}mm",
                )  # fmt: skip
                print(f"Saved {resolution_key(args.width, args.height)} calibration to {args.output}")
                saved = True
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0 if saved else 1


if __name__ == "__main__":
    sys.exit(main())
