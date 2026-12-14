"""play_camera.py.

Show the live RealSense (default) or Lenovo laptop webcam (``--camera lenovo``, undistorted)
feed in an OpenCV window. Press V to start / stop recording
a video; close the window or press Ctrl-C to quit.

Written by Will Solow, 2026.
"""

import argparse

from kinova_lfd.envs.base.cameras import CameraCfg, CameraEnv, LenovoCameraCfg, RealsenseCameraCfg
from kinova_lfd.envs.base.viewers.camera_viewer import CameraViewer

# add argparse arguments
parser = argparse.ArgumentParser(description="Live camera viewer.")
parser.add_argument("--camera", type=str, default="realsense", choices=("realsense", "lenovo"), help="Camera to show.")
parser.add_argument("--device", type=str, default="0", help="Lenovo webcam V4L2 index or path.")
parser.add_argument("--width", type=int, default=640, help="Stream width (px).")
parser.add_argument("--height", type=int, default=480, help="Stream height (px).")
parser.add_argument("--fps", type=int, default=30, help="Stream frame rate.")
parser.add_argument("--video_dir", type=str, default="exp/camera_videos", help="Where recorded videos go.")

# parse the arguments
args_cli = parser.parse_args()


def main() -> None:
    """Create the camera env and show its live feed."""
    cfg: CameraCfg
    if args_cli.camera == "lenovo":
        device = int(args_cli.device) if args_cli.device.isdigit() else args_cli.device
        cfg = LenovoCameraCfg(device=device, width=args_cli.width, height=args_cli.height, fps=args_cli.fps)
    else:
        cfg = RealsenseCameraCfg(width=args_cli.width, height=args_cli.height, fps=args_cli.fps)
    env = CameraEnv(cfg)
    env.reset()

    viewer = CameraViewer(env, preview_fps=args_cli.fps, preview_height=args_cli.height, video_dir=args_cli.video_dir)
    viewer.run()


if __name__ == "__main__":
    main()
