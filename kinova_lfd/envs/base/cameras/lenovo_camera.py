"""lenovo_camera.py.

RGB-only camera for the built-in webcam of the Lenovo ThinkPad P1 Gen 7 (UVC "Integrated Camera",
USB ``30c9:00cd``), read through OpenCV's V4L2 backend.

The webcam reports no factory intrinsics, so K and the lens distortion come from a calibration file
written by ``scripts/calibrate_lenovo_camera.py`` (one entry per ``"<W>x<H>"`` resolution, since the
4:3 and 16:9 modes are different crops of the sensor). Frames are undistorted on the reader thread,
so ``intrinsic_k`` is a plain pinhole matrix like the RealSense one and downstream tools that only
read ``cam_K.txt`` work unchanged.

Written by Will Solow, 2026.
"""

import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parent / "calibration" / "lenovo_p1_gen7.yaml"
"""Calibration file written by ``scripts/calibrate_lenovo_camera.py``."""

SUPPORTED_RESOLUTIONS = (
    (640, 360),
    (640, 480),
    (848, 480),
    (960, 540),
    (1280, 720),
    (1920, 1080),
    (2560, 1440),
    (2592, 1944),
)
"""MJPG ``(width, height)`` modes the webcam advertises, all at 30 fps."""
SUPPORTED_FPS = (30,)


def resolution_key(width: int, height: int) -> str:
    """Key of one resolution in the calibration file, e.g. ``"640x480"``."""
    return f"{width}x{height}"


def load_calibration(path: str | Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Read ``(K, dist)`` for ``width`` x ``height`` from a calibration YAML file.

    Returns:
        ``K`` as a (3, 3) float64 matrix and ``dist`` as the OpenCV distortion coefficients (float64).

    """
    path = Path(path)
    key = resolution_key(width, height)
    hint = f"Run `python scripts/calibrate_lenovo_camera.py --width {width} --height {height}` to create it."
    if not path.is_file():
        raise FileNotFoundError(f"[Lenovo] No camera calibration file at {path}. {hint}")
    with path.open() as f:
        data = yaml.safe_load(f) or {}
    entry = data.get(key)
    if entry is None:
        raise KeyError(f"[Lenovo] {path} has no calibration for {key} (has: {sorted(data)}). {hint}")
    K = np.asarray(entry["K"], dtype=np.float64).reshape(3, 3)
    dist = np.asarray(entry["dist"], dtype=np.float64).reshape(-1)
    return K, dist


def save_calibration(path: str | Path, width: int, height: int, K: np.ndarray, dist: np.ndarray, **extra: Any) -> None:
    """Add (or replace) the ``"<W>x<H>"`` entry of a calibration YAML file, keeping other resolutions."""
    path = Path(path)
    data: dict[str, Any] = {}
    if path.is_file():
        with path.open() as f:
            data = yaml.safe_load(f) or {}
    data[resolution_key(width, height)] = {
        "K": np.asarray(K, dtype=np.float64).reshape(3, 3).tolist(),
        "dist": np.asarray(dist, dtype=np.float64).reshape(-1).tolist(),
        **extra,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(data, f, sort_keys=True)


def open_capture(device: int | str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    """Open the webcam in MJPG ``width`` x ``height`` @ ``fps`` and check the mode was accepted."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"[Lenovo] Could not open camera device {device!r}.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    # Keep the default V4L2 buffer count: with CAP_PROP_BUFFERSIZE=1 this webcam drops to ~18 fps.
    # The reader thread drains frames as they arrive, so the extra buffers add no latency.
    got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (got_w, got_h) != (width, height):
        cap.release()
        raise RuntimeError(
            f"[Lenovo] Camera {device!r} gave {got_w}x{got_h} instead of {width}x{height}. "
            f"Supported modes: {SUPPORTED_RESOLUTIONS}."
        )
    return cap


class LenovoCamera:
    """Class that manages the Lenovo ThinkPad P1 Gen 7 webcam stream.

    Frames are read and undistorted on a background thread (``start``) and cached, so
    ``_get_latest_rgbd_raw`` never blocks on the camera. The camera has no depth sensor:
    ``depth`` is always ``None``.
    """

    has_depth = False
    """The webcam is RGB only."""

    def __init__(
        self,
        device: int | str = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        calibration_path: str | Path = DEFAULT_CALIBRATION_PATH,
    ) -> None:
        """Open the webcam and load its intrinsics from ``calibration_path``.

        Args:
            device: V4L2 device index or path (``0`` / ``"/dev/video0"`` is the RGB camera;
                ``/dev/video2`` is the IR sensor and is not supported).
            width: Stream width (px), one of ``SUPPORTED_RESOLUTIONS``.
            height: Stream height (px).
            fps: Stream rate; the webcam only streams at 30 fps.
            calibration_path: YAML file with a ``"<W>x<H>"`` entry holding ``K`` and ``dist``.

        """
        if (width, height) not in SUPPORTED_RESOLUTIONS:
            raise ValueError(f"[Lenovo] Unsupported resolution {width}x{height}. Use one of {SUPPORTED_RESOLUTIONS}.")
        if fps not in SUPPORTED_FPS:
            raise ValueError(f"[Lenovo] Unsupported fps {fps}. Use one of {SUPPORTED_FPS}.")
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps

        # Load the calibration before opening the camera, so a missing file fails fast.
        K_raw, dist = load_calibration(calibration_path, width, height)
        # alpha=0 crops to valid pixels only, so undistorted frames have no black borders.
        K_new, _ = cv2.getOptimalNewCameraMatrix(K_raw, dist, (width, height), 0, (width, height))
        self._map_x, self._map_y = cv2.initUndistortRectifyMap(K_raw, dist, None, K_new, (width, height), cv2.CV_16SC2)
        self._intrinsic_k = np.asarray(K_new, dtype=np.float64)
        """Pinhole intrinsics of the undistorted frames."""

        self._cap = open_capture(device, width, height, fps)

        self._latest_rgb: np.ndarray | None = None
        """Latest undistorted color frame in RGB (3, H, W) uint8."""
        self._latest_timestamp: float | None = None
        self._lock = threading.Lock()
        self._first_frame = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

    @property
    def depth_scale(self) -> None:
        """No depth stream, so no depth scale."""
        return None

    def start(self) -> None:
        """Start the background frame reader (no-op if it is already running)."""
        if self._closed:
            raise RuntimeError("LenovoCamera is closed. Create a new instance to continue streaming.")
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self.run, name="LenovoCameraThread", daemon=True)
        self._thread.start()

    def run(self) -> None:
        """Continuously read and undistort frames, caching the latest RGB image."""
        while not self._stop_event.is_set():
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                time.sleep(0.005)
                continue
            timestamp = float(time.time())
            bgr = cv2.remap(bgr, self._map_x, self._map_y, cv2.INTER_LINEAR)
            # (H, W, 3) BGR -> (3, H, W) RGB; cvtColor returns a new array.
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose((2, 0, 1))
            with self._lock:
                self._latest_rgb = rgb
                self._latest_timestamp = timestamp
            self._first_frame.set()

    def wait_for_frame(self, timeout: float = 10.0) -> None:
        """Block until the first frame arrives, raising if none arrives within ``timeout`` seconds."""
        if not self._first_frame.wait(timeout):
            raise RuntimeError(f"[Lenovo] Camera produced no frames in {timeout:.0f}s.")

    def stop(self) -> None:
        """Stop the reader thread and release the camera."""
        if self._closed:
            return
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                return
        self._cap.release()
        self._closed = True

    def _get_latest_rgbd_raw(self) -> dict[str, Any] | None:
        """Return the latest cached RGB snapshot without blocking.

        Returns:
            ``None`` before the first frame arrives, otherwise a new dictionary containing:
              - ``rgb``: (3, H, W) uint8 RGB image (undistorted)
              - ``depth``: ``None`` (no depth sensor)
              - ``intrinsic_k``: (3, 3) float64 intrinsic matrix of the undistorted image
              - ``camera_pose``: ``None`` (not available on hardware)
              - ``timestamp``: float timestamp in seconds

        """
        with self._lock:
            rgb = self._latest_rgb
            timestamp = self._latest_timestamp
        if rgb is None:
            return None
        return {
            "rgb": rgb,
            "depth": None,
            "intrinsic_k": self._intrinsic_k.copy(),
            "camera_pose": None,
            "timestamp": timestamp,
        }
