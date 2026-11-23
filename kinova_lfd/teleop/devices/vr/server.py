"""
Quest pose server
-----------------
Serves a WebXR page to the Quest browser over HTTPS and receives head +
controller poses back over a WebSocket on the same port.

    pip install aiohttp cryptography
    python server.py

Then, in the Quest browser, open the https://<your-pc-ip>:8443 URL it prints.
"""

import asyncio
import datetime
import ipaddress
import json
import socket
import ssl
import time
from pathlib import Path

from aiohttp import WSMsgType, web

PORT = 8443
HERE = Path(__file__).parent
CERT, KEY = HERE / "cert.pem", HERE / "key.pem"


# --------------------------------------------------------------------------
# Put your own logic here. Called once per frame (72-120 Hz) with a dict like:
# {
#   "t": 1732380000123,                      # ms timestamp from headset
#   "head": {"pos": [x, y, z], "rot": [x, y, z, w]},
#   "controllers": [
#     {"hand": "left"|"right",
#      "pos": [x, y, z], "rot": [x, y, z, w],          # metres / quaternion
#      "buttons": [{"pressed": bool, "touched": bool, "value": float}, ...],
#      "axes": [0, 0, stick_x, stick_y]}
#   ]
# }
# Coordinates: metres, origin on the floor where you started, +Y up,
# -Z forward (WebXR "local-floor" space).
# Quest Touch button indices: 0 trigger, 1 grip, 3 stick click, 4 A/X, 5 B/Y
# --------------------------------------------------------------------------
_last_print = 0.0


def on_frame(data: dict) -> None:
    global _last_print
    now = time.time()
    if now - _last_print < 0.1:          # print at most 10x per second
        return
    _last_print = now

    parts = []
    for c in data.get("controllers", []):
        if c.get("pos"):
            x, y, z = c["pos"]
            trig = c["buttons"][0]["value"] if c.get("buttons") else 0
            parts.append(f"{c['hand']:>5}: ({x:+.3f}, {y:+.3f}, {z:+.3f}) trig={trig:.2f}")
    print(" | ".join(parts) or "no controllers tracked", flush=True)


# --------------------------------------------------------------------------
# Plumbing
# --------------------------------------------------------------------------
def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))       # no packets are actually sent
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
        .subject_name(name).issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName([
            x509.DNSName("localhost"),
            x509.IPAddress(ipaddress.ip_address(ip)),
        ]), critical=False)
        .sign(key, hashes.SHA256())
    )
    KEY.write_bytes(key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption()))
    CERT.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


async def index(request: web.Request) -> web.FileResponse:
    return web.FileResponse(HERE / "index.html")


async def ws_handler(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(heartbeat=10)
    await ws.prepare(request)
    print(f"Headset connected from {request.remote}")
    async for msg in ws:
        if msg.type == WSMsgType.TEXT:
            try:
                on_frame(json.loads(msg.data))
            except Exception as e:  # keep the connection alive on bad frames
                print("frame error:", e)
    print("Headset disconnected")
    return ws


def main() -> None:
    ip = lan_ip()
    ensure_cert(ip)
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(CERT, KEY)

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)

    print(f"\nOpen this in the Quest browser:  https://{ip}:{PORT}\n"
          "(Accept the certificate warning: Advanced -> Proceed)\n")
    web.run_app(app, host="0.0.0.0", port=PORT, ssl_context=ctx, print=None)


if __name__ == "__main__":
    main()
