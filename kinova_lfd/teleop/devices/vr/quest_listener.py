r"""TCP/NDJSON client for Meta Quest pose streams.

Both supported sources speak the same wire format: the schema of the Meta_for_teleoperation
Unity app (https://github.com/dongridong/Meta_for_teleoperation, ``SCHEMA.md``):

- ``source="unity"``: the Unity APK on the headset is the TCP server; we connect to
  ``<headset-ip>:5555``.
- ``source="html"``:  ``server.py`` on this PC bridges the WebXR page (``index.html``) and
  serves the same stream on ``127.0.0.1:5555``.

One line per frame (``\\n``-terminated UTF-8 JSON), roughly::

    {"timestamp": 12.3, "frame": 1024, "coordinate_system": "robot_world",
     "hmd": {"tracked": true, "position": [x, y, z], "rotation": [qx, qy, qz, qw]},
     "hands": [{"side": "left", "tracked": false}, {"side": "right", "tracked": false}],
     "controllers": [
        {"side": "left", "tracked": true,
         "controller": {"valid": true, "position": [...], "rotation": [...]},
         "grip_trigger": 0.0,   # INDEX (front) trigger
         "ctrl_trigger": 0.0,   # GRIP (side) trigger
         "thumbstick": [x, y],  # +y = forward
         "buttons": {"primary": false, "secondary": false, "menu": false, "thumbstick": false}},
        {"side": "right", "tracked": false}],
     "body": {"tracked": false}}

Poses are in ``robot_world``: right-handed, +X forward, +Y left, +Z up, metres, quaternion xyzw.
Untracked entries carry only ``side``/``tracked`` (all other keys omitted).
"""

import json
import socket
import threading
import time
from collections.abc import Callable
from typing import Any, Literal

import numpy as np

QuestSource = Literal["html", "unity"]
HTML_SERVER_HOST = "127.0.0.1"
STALE_AFTER_S = 0.5  # frames older than this are treated as "no data" by the devices


def as_pose_np(pose: Any) -> np.ndarray:
    """Return a TCP pose (numpy or torch, shape (7,) or (1, 7)) as a flat float64 numpy array."""
    if hasattr(pose, "detach"):
        pose = pose.detach().cpu().numpy()
    return np.asarray(pose, dtype=np.float64).reshape(-1)[:7]


# ----------------------------------------------------------------------
# Schema accessors (handle the "tracked: false omits everything" rule)
# ----------------------------------------------------------------------
def hmd_pose(state: dict) -> np.ndarray | None:
    """Headset pose ``[x, y, z, qx, qy, qz, qw]`` in robot_world, or None if untracked."""
    hmd = state.get("hmd") or {}
    if not hmd.get("tracked"):
        return None
    return np.asarray([*hmd["position"], *hmd["rotation"]], dtype=np.float64)


def controller(state: dict, side: Literal["left", "right"]) -> dict | None:
    """The tracked controller entry for ``side``, or None if it is untracked."""
    for c in state.get("controllers") or []:
        if c.get("side") == side:
            return c if c.get("tracked") else None
    return None


def controller_pose(ctrl: dict) -> np.ndarray | None:
    """Grip pose ``[x, y, z, qx, qy, qz, qw]`` of a controller entry, or None if invalid."""
    pose = ctrl.get("controller") or {}
    if not pose.get("valid"):
        return None
    return np.asarray([*pose["position"], *pose["rotation"]], dtype=np.float64)


# ----------------------------------------------------------------------
# Listener
# ----------------------------------------------------------------------
class QuestListener:
    """Background TCP client that always keeps the latest decoded frame.

    Connects to ``host:port``, reconnecting every ``reconnect_interval`` seconds while the
    server is unreachable, so the listener can be started before the headset app/server.
    Only the newest complete line of each read is decoded, so lag never builds up.

    ``on_frame(frame)``, if given, runs on the listener thread for every decoded frame (about
    72 Hz), independent of how often :meth:`read_latest` is polled. Devices use it to catch
    button presses that a slower control loop could miss.
    """

    def __init__(
        self,
        host: str,
        port: int = 5555,
        reconnect_interval: float = 1.0,
        on_frame: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.host, self.port = host, port
        self._reconnect_interval = reconnect_interval
        self._on_frame = on_frame
        self._lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._latest_time = 0.0
        self._sock: socket.socket | None = None
        self._connected = False
        self._running = True

        self._thread = threading.Thread(target=self._loop, daemon=True, name="QuestListener")
        self._thread.start()

    @classmethod
    def from_source(
        cls,
        source: QuestSource,
        headset_ip: str = "",
        port: int = 5555,
        on_frame: Callable[[dict[str, Any]], None] | None = None,
    ) -> "QuestListener":
        """Listener for the WebXR bridge (``"html"``) or the Unity app on the headset (``"unity"``)."""
        if source == "html":
            return cls(HTML_SERVER_HOST, port, on_frame=on_frame)
        if source == "unity":
            if not headset_ip:
                raise ValueError("source='unity' needs headset_ip (shown by the IP switch in the app's panel).")
            return cls(headset_ip, port, on_frame=on_frame)
        raise ValueError(f"Unknown Quest source {source!r}; use 'html' or 'unity'.")

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def connected(self) -> bool:
        return self._connected

    def _loop(self) -> None:
        waiting_announced = False
        while self._running:
            if not waiting_announced:
                print(f"[QuestListener] Waiting for connection to {self.host}:{self.port}")
                waiting_announced = True
            try:
                sock = socket.create_connection((self.host, self.port), timeout=2.0)
            except OSError:
                time.sleep(self._reconnect_interval)
                continue
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(0.5)  # wake up periodically to notice close()
            self._sock, self._connected = sock, True
            waiting_announced = False
            print(f"[QuestListener] Connected to {self.host}:{self.port}")
            try:
                self._read(sock)
            finally:
                self._connected = False
                self._sock = None
                sock.close()
            if self._running:
                print(f"[QuestListener] Lost connection to {self.host}:{self.port}, reconnecting...")
                time.sleep(self._reconnect_interval)

    def _read(self, sock: socket.socket) -> None:
        buf = b""
        while self._running:
            try:
                chunk = sock.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                return
            if not chunk:
                return  # server closed the connection
            buf += chunk
            *lines, buf = buf.split(b"\n")
            # Decode only the newest complete line; older ones are already stale.
            for line in reversed(lines):
                try:
                    data = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(data, dict):
                    with self._lock:
                        self._latest, self._latest_time = data, time.monotonic()
                    if self._on_frame is not None:
                        try:
                            self._on_frame(data)
                        except Exception as e:  # a bad callback must not kill the listener
                            print(f"[QuestListener] on_frame callback error: {e!r}")
                    break

    def read_latest(self, max_age: float | None = None) -> dict[str, Any] | None:
        """Most recent frame (see module docstring), or None if none yet / older than ``max_age`` s."""
        with self._lock:
            if self._latest is None:
                return None
            if max_age is not None and time.monotonic() - self._latest_time > max_age:
                return None
            return self._latest

    def close(self) -> None:
        """Stop the background thread and close the socket."""
        self._running = False
        sock = self._sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self._thread.join(timeout=2.0)
