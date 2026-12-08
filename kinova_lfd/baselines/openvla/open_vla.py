"""OpenVLA vision-language-action model: model wrapper, FastAPI server, and client.

Start the server once, from the ``openvla`` conda env (see the README). It keeps the 7B weights on
the GPU, quantized to 4-bit so they fit in 12 GB::

    openvla_server --port 8004
    # or: python -m kinova_lfd.baselines.openvla.open_vla --port 8004

Then ``OpenVlaClient`` (``OpenVlaCfg(server_url=...)``) sends it one camera frame plus a natural
language instruction per request and gets back one 7-d action
``[dx, dy, dz, droll, dpitch, dyaw, gripper]``, un-normalized with the statistics of the dataset
named by ``unnorm_key`` (OpenVLA convention: gripper 1 = open, 0 = closed).

Unlike the perception servers, requests carry the image itself (base64 JPEG) because the policy
runs in the control loop on live frames.

Written by Will Solow, 2026.
"""

import argparse
import base64
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from kinova_lfd.core.server_utils import (
    ServerClient,
    create_model_app,
    run_locked,
    serve,
)

DEFAULT_PORT = 8004
DEFAULT_MODEL_ID = "openvla/openvla-7b"
DEFAULT_UNNORM_KEY = "bridge_orig"
PROMPT_TEMPLATE = "In: What action should the robot take to {instruction}?\nOut:"


# ----------------------------------------------------------------------------------------------
# Image transport


def encode_image(image: np.ndarray, size: int | None = 224, quality: int = 95) -> str:
    """RGB ``(H, W, 3)`` uint8 image -> base64 JPEG, optionally resized to ``size x size`` first."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected an RGB (H, W, 3) image, got shape {image.shape}.")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if size:
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_image(image_b64: str) -> np.ndarray:
    """Base64 JPEG/PNG -> RGB ``(H, W, 3)`` uint8 image."""
    buf = np.frombuffer(base64.b64decode(image_b64), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode the request image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------------------------
# Server side


@dataclass
class OpenVlaServerCfg:
    """Model settings used when the server starts."""

    model_id: str = DEFAULT_MODEL_ID
    """Hugging Face model id or local path."""
    dtype: str = "bfloat16"
    """Compute dtype for the 4-bit weights (``bfloat16``, ``float16`` or ``float32``)."""
    attn_implementation: str | None = None
    """``flash_attention_2`` / ``sdpa`` / ``eager``; ``None`` picks flash attention if installed, else sdpa."""


class OpenVlaModel:
    """In-process OpenVLA policy."""

    def __init__(self, cfg: OpenVlaServerCfg) -> None:
        """Load the processor and 4-bit weights (downloads from Hugging Face on first use).

        The weights are always quantized to 4-bit NF4 with bitsandbytes (~7 GB of VRAM instead of
        ~15 GB in bf16) so the 7B model fits on a 12 GB GPU; ``dtype`` is the compute dtype.
        """
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor, BitsAndBytesConfig

        self.cfg = cfg
        self.dtype = getattr(torch, cfg.dtype)
        attn = cfg.attn_implementation or _default_attn_implementation()
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=self.dtype,
        )
        self.processor = AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            cfg.model_id,
            trust_remote_code=True,
            device_map="auto",
            torch_dtype=self.dtype,
            quantization_config=quantization,
            low_cpu_mem_usage=True,
            attn_implementation=attn,
        )
        self.model.eval()
        self.attn_implementation = attn

    @property
    def unnorm_keys(self) -> list[str]:
        """Datasets whose action statistics the checkpoint can un-normalize with."""
        return sorted(getattr(self.model, "norm_stats", {}) or {})

    def predict(self, image: np.ndarray, instruction: str, unnorm_key: str = DEFAULT_UNNORM_KEY) -> np.ndarray:
        """Return the 7-d action for one RGB frame and instruction."""
        import torch
        from PIL import Image

        if self.unnorm_keys and unnorm_key not in self.unnorm_keys:
            raise ValueError(f"unnorm_key {unnorm_key!r} not in the checkpoint's norm_stats: {self.unnorm_keys}")
        prompt = PROMPT_TEMPLATE.format(instruction=instruction.strip().rstrip(".?!").lower())
        inputs = self.processor(prompt, Image.fromarray(image).convert("RGB")).to(self.model.device, dtype=self.dtype)
        with torch.inference_mode():
            action = self.model.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False)
        return np.asarray(action, dtype=np.float64).reshape(-1)


def _default_attn_implementation() -> str:
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return "sdpa"
    return "flash_attention_2"


def create_app(model: OpenVlaModel) -> Any:
    """FastAPI app exposing ``POST /act`` for ``model``."""
    from pydantic import BaseModel

    class ActRequest(BaseModel):
        image_b64: str
        instruction: str
        unnorm_key: str = DEFAULT_UNNORM_KEY

    def info() -> dict[str, Any]:
        return {
            "model": "openvla",
            "model_id": model.cfg.model_id,
            "dtype": model.cfg.dtype,
            "attn_implementation": model.attn_implementation,
            "unnorm_keys": model.unnorm_keys,
        }

    app, lock = create_model_app("OpenVLA server", info)

    @app.post("/act")
    def act(request: ActRequest) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            action = model.predict(decode_image(request.image_b64), request.instruction, request.unnorm_key)
            return {"action": action.tolist()}

        return run_locked(lock, work, "openvla")

    return app


# ----------------------------------------------------------------------------------------------
# Client side


@dataclass
class OpenVlaCfg:
    """Client settings for the OpenVLA server."""

    server_url: str = f"http://127.0.0.1:{DEFAULT_PORT}"
    timeout_s: float = 30.0
    unnorm_key: str = DEFAULT_UNNORM_KEY
    """Dataset statistics used to un-normalize actions (see ``/health`` for the options)."""
    image_size: int | None = 224
    """Resize frames to ``image_size x image_size`` before sending (``None``: send as is)."""
    jpeg_quality: int = 95


class OpenVlaClient:
    """Client that sends frames + instructions to a running OpenVLA server."""

    def __init__(self, cfg: OpenVlaCfg) -> None:
        """Create the HTTP client (does not contact the server)."""
        self.cfg = cfg
        self.client = ServerClient(cfg.server_url, timeout_s=cfg.timeout_s, name="OpenVLA")

    def check_ready(self) -> dict[str, Any]:
        """Raise if the server is down or does not know ``unnorm_key``; return server info."""
        info = self.client.health()
        keys = info.get("unnorm_keys") or []
        if keys and self.cfg.unnorm_key not in keys:
            raise ValueError(f"unnorm_key {self.cfg.unnorm_key!r} is not served; choose one of {keys}.")
        return info

    def predict(self, image: np.ndarray, instruction: str) -> np.ndarray:
        """Return the 7-d OpenVLA action for an RGB ``(H, W, 3)`` frame."""
        response = self.client.post(
            "act",
            {
                "image_b64": encode_image(image, self.cfg.image_size, self.cfg.jpeg_quality),
                "instruction": instruction,
                "unnorm_key": self.cfg.unnorm_key,
            },
        )
        return np.asarray(response["action"], dtype=np.float64)


def main() -> None:
    """Load OpenVLA and serve it (blocking)."""
    parser = argparse.ArgumentParser(description="OpenVLA action server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID, help="HF model id or local path.")
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=("bfloat16", "float16", "float32"),
        help="Compute dtype (the weights are always 4-bit).",
    )
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default=None,
        choices=("flash_attention_2", "sdpa", "eager"),
        help="Attention kernel (default: flash_attention_2 if installed, else sdpa).",
    )
    args = parser.parse_args()

    print(f"[OpenVLA] Loading {args.model_id} (4-bit NF4, compute {args.dtype}) ...")
    model = OpenVlaModel(
        OpenVlaServerCfg(model_id=args.model_id, dtype=args.dtype, attn_implementation=args.attn_implementation)
    )
    print(f"[OpenVLA] attn={model.attn_implementation} unnorm_keys={len(model.unnorm_keys)}")
    print(f"[OpenVLA] Ready on http://{args.host}:{args.port}")
    serve(create_app(model), args.host, args.port)


if __name__ == "__main__":
    main()
