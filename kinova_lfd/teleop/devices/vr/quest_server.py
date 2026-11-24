"""
Quest pose server (WebXR bridge)
--------------------------------
Serves a WebXR page to the Meta Quest browser over HTTPS, receives head +
controller poses back over a WebSocket on the same port, and re-serves each
frame as a TCP/NDJSON stream in the exact wire format of the
Meta_for_teleoperation Unity app (its SCHEMA.md). ``QuestListener`` (and that
repo's Tools/subscriber.py / skeleton_viewer.py) can therefore read either
source with the same code.

    pip install -e ".[vr]"            # aiohttp, cryptography, scipy
    python -m kinova_lfd.teleop.devices.vr.server

Then, in the Quest browser, open the https://<your-pc-ip>:8443 URL it prints,
accept the certificate warning, and press "Start".

Data flow:
    Quest browser (index.html) --WSS/JSON--> this server --TCP :5555 NDJSON--> QuestListener (connects)

Published line (see quest_listener.py for the full schema): poses in "robot_world"
(right-handed, +X forward, +Y left, +Z up, metres, quaternion xyzw), "+X forward"
being the direction you faced when the WebXR session started. Untracked entries are
``{"side": ..., "tracked": false}`` with no other keys. Hands and body are not
captured by the WebXR page and are always reported as untracked.
"""

import argparse
import asyncio
import datetime
import ipaddress
import json
import socket
import ssl
import time
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web

HERE = Path(__file__).parent / "assets"
CERT, KEY = HERE / "cert.pem", HERE / "key.pem"

# WebXR "xr-standard" gamepad mapping for Quest Touch controllers.
BTN_TRIGGER, BTN_GRIP, BTN_STICK, BTN_PRIMARY, BTN_SECONDARY = 0, 1, 3, 4, 5
AXIS_STICK_X, AXIS_STICK_Y = 2, 3
SIDES = ("left", "right")
MAX_CLIENT_BACKLOG = 64 * 1024  # bytes queued for one subscriber before frames are skipped for it


# --------------------------------------------------------------------------
# WebXR -> Meta_for_teleoperation schema
# --------------------------------------------------------------------------
def webxr_to_robot_world(pos: list[float], rot: list[float]) -> tuple[list[float], list[float]]:
    """Convert a WebXR pose (right-handed, +X right, +Y up, -Z forward) to robot_world (FLU).

    A proper rotation of the axes: (x, y, z) -> (-z, -x, y), and the same for the
    quaternion's vector part: (qx, qy, qz, qw) -> (-qz, -qx, qy, qw).
    """
    x, y, z = pos
    qx, qy, qz, qw = rot
    return [-z, -x, y], [-qz, -qx, qy, qw]


def _button(buttons: list[dict], i: int, key: str = "value") -> Any:
    if i >= len(buttons):
        return 0.0 if key == "value" else False
    return buttons[i][key]


def _axis(axes: list[float], i: int) -> float:
    return axes[i] if i < len(axes) else 0.0


def controller_entry(side: str, c: dict | None) -> dict[str, Any]:
    """One ``controllers[]`` entry from a WebXR input source (None -> untracked)."""
    if c is None or c.get("pos") is None:
        return {"side": side, "tracked": False}
    pos, rot = webxr_to_robot_world(c["pos"], c["rot"])
    buttons, axes = c.get("buttons") or [], c.get("axes") or []
    return {
        "side": side,
        "tracked": True,
        "controller": {"valid": True, "position": pos, "rotation": rot},
        "grip_trigger": float(_button(buttons, BTN_TRIGGER)),  # index (front) trigger
        "ctrl_trigger": float(_button(buttons, BTN_GRIP)),  # grip (side) trigger
        # WebXR reports stick-forward as -1; the schema uses forward = +1.
        "thumbstick": [_axis(axes, AXIS_STICK_X), -_axis(axes, AXIS_STICK_Y)],
        "buttons": {
            "primary": bool(_button(buttons, BTN_PRIMARY, "pressed")),
            "secondary": bool(_button(buttons, BTN_SECONDARY, "pressed")),
            "menu": False,  # reserved by the browser, never exposed to WebXR
            "thumbstick": bool(_button(buttons, BTN_STICK, "pressed")),
        },
    }


def to_schema(data: dict, frame: int, t0_ms: float) -> dict[str, Any]:
    """Convert one frame from index.html into a Meta_for_teleoperation SCHEMA.md frame."""
    head = data.get("head")
    if head:
        pos, rot = webxr_to_robot_world(head["pos"], head["rot"])
        hmd = {"tracked": True, "position": pos, "rotation": rot}
    else:
        hmd = {"tracked": False}

    by_side = {}
    for c in data.get("controllers", []):
        # Skip tracked hands (no gamepad); the schema's controllers are Touch controllers only.
        if c.get("hand") in SIDES and c.get("kind", "controller") == "controller":
            by_side[c["hand"]] = c

    return {
        "timestamp": round((data.get("t", t0_ms) - t0_ms) / 1000.0, 6),
        "frame": frame,
        "coordinate_system": "robot_world",
        "hmd": hmd,
        "hands": [{"side": side, "tracked": False} for side in SIDES],
        "controllers": [controller_entry(side, by_side.get(side)) for side in SIDES],
        "body": {"tracked": False},
    }


class QuestBridge:
    """Converts WebXR frames to the schema and broadcasts them to every TCP subscriber.

    Like the Unity app's publisher this is latest-value: a subscriber that falls behind
    has frames skipped instead of building up latency, and every frame is sent even when
    nothing is tracked.
    """

    def __init__(self, verbose: bool = False) -> None:
        self._clients: set[asyncio.StreamWriter] = set()
        self._frame = 0
        self._t0_ms: float | None = None
        self._verbose = verbose
        self._last_print = 0.0

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("socket")
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        peer = writer.get_extra_info("peername")
        print(f"Subscriber connected from {peer}")
        self._clients.add(writer)
        try:
            while await reader.read(1024):  # subscribers never send; wait for EOF
                pass
        except ConnectionError:
            pass
        finally:
            self._clients.discard(writer)
            writer.close()
            print(f"Subscriber {peer} disconnected")

    def on_frame(self, data: dict) -> None:
        if self._t0_ms is None:
            self._t0_ms = data.get("t", 0)
        self._frame += 1
        msg = to_schema(data, self._frame, self._t0_ms)
        line = (json.dumps(msg, separators=(",", ":")) + "\n").encode()
        for w in list(self._clients):
            if w.is_closing():
                self._clients.discard(w)
            elif w.transport.get_write_buffer_size() < MAX_CLIENT_BACKLOG:
                w.write(line)
        if self._verbose:
            self._print_status(msg)

    def _print_status(self, msg: dict) -> None:
        now = time.time()
        if now - self._last_print < 0.1:
            return
        self._last_print = now
        parts = []
        for c in msg["controllers"]:
            if c["tracked"]:
                x, y, z = c["controller"]["position"]
                parts.append(f"{c['side']:>5}: ({x:+.3f}, {y:+.3f}, {z:+.3f}) trig={c['grip_trigger']:.2f}")
            else:
                parts.append(f"{c['side']:>5}: (lost)")
        print(" | ".join(parts) + f"  [{len(self._clients)} subscriber(s)]", flush=True)

    async def close(self) -> None:
        for w in list(self._clients):
            w.close()
        self._clients.clear()


# --------------------------------------------------------------------------
# Plumbing
# --------------------------------------------------------------------------
def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # no packets are actually sent
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def ensure_cert(ip: str) -> None:
    """WebXR only works on HTTPS pages, so make a self-signed certificate."""
    if CERT.exists() and KEY.exists():
        return
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "quest-pose-server")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=825))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address(ip))]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    KEY.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL, serialization.NoEncryption()
        )
    )
    CERT.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def make_app(bridge: QuestBridge, tcp_host: str, tcp_port: int) -> web.Application:
    async def index(request: web.Request) -> web.FileResponse:
        return web.FileResponse(HERE / "index.html")

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=10)
        await ws.prepare(request)
        print(f"Headset connected from {request.remote}")
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    bridge.on_frame(json.loads(msg.data))
                except Exception as e:  # keep the connection alive on bad frames
                    print("frame error:", e)
        print("Headset disconnected")
        return ws

    async def start_tcp(app: web.Application) -> None:
        app["tcp_server"] = await asyncio.start_server(bridge.handle_client, tcp_host, tcp_port)

    async def stop_tcp(app: web.Application) -> None:
        app["tcp_server"].close()
        await bridge.close()
        await app["tcp_server"].wait_closed()

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    app.on_startup.append(start_tcp)
    app.on_cleanup.append(stop_tcp)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8443, help="HTTPS/WebSocket port the Quest browser opens.")
    parser.add_argument(
        "--tcp-host", default="127.0.0.1", help="Interface the pose stream listens on (0.0.0.0 to serve other PCs)."
    )
    parser.add_argument("--tcp-port", type=int, default=5555, help="Port the pose stream listens on.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print controller poses at 10 Hz.")
    args = parser.parse_args()

    ip = lan_ip()
    ensure_cert(ip)
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(CERT, KEY)

    bridge = QuestBridge(verbose=args.verbose)
    print(
        f"\nOpen this in the Quest browser:  https://{ip}:{args.port}\n"
        "(Accept the certificate warning: Advanced -> Proceed)\n"
        f"Serving the pose stream on tcp://{args.tcp_host}:{args.tcp_port}\n"
    )
    web.run_app(
        make_app(bridge, args.tcp_host, args.tcp_port), host="0.0.0.0", port=args.port, ssl_context=ctx, print=None
    )


if __name__ == "__main__":
    main()
