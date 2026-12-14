"""track_human_demo_iter.py.

Like ``track_human_demo.py``, but for a single small GPU: the model servers are run one at a time.
For each requested stage (in order: segmentation, pose, hand) this script

1. starts that stage's server as a subprocess (weights load onto the GPU),
2. runs the stage on every selected episode of every dataset,
3. stops the server (its process exits, so all of its GPU memory is freed),

so each model's weights are loaded once, not once per episode. After the model stages, the overlay
videos are rendered from the results on disk (no server needed). ``--robot-frame`` works as in
``track_human_demo.py`` (the AprilTag calibration runs on the CPU in the pose and hand passes).

Takes every ``track_human_demo.py`` argument, plus the server options below. If a server is already
running on a stage's port, it is used as-is and left running.

Examples::

    PYTHONPATH=lerobot/src:$PYTHONPATH python scripts/perception/track_human_demo_iter.py \
      --dataset _data/human_demo --objects _data/human_demo/objects.yaml
    # only pose + hand (segmentation results already on disk), SAM3 frames kept on the CPU
    python scripts/perception/track_human_demo_iter.py --dataset _data/human_demo --stages pose hand

Written by Will Solow, 2026.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from track_human_demo import apriltag_cfg_from_args, build_parser

from kinova_lfd.core.server_utils import ServerClient
from kinova_lfd.data_collection.human_demo.perception import STAGES, PerceptionCfg, PerceptionPipeline
from kinova_lfd.data_collection.human_demo.perception.episode_io import list_episodes, read_fps
from kinova_lfd.data_collection.human_demo.perception.hand import HamerCfg
from kinova_lfd.data_collection.human_demo.perception.hand.base import HAND_DETECTORS
from kinova_lfd.data_collection.human_demo.perception.pipeline import OBJECT_STAGES
from kinova_lfd.data_collection.human_demo.perception.pose import FoundationPoseCfg
from kinova_lfd.data_collection.human_demo.perception.segmentation import Sam3Cfg
from kinova_lfd.data_collection.human_demo.perception.types import load_object_specs

_PKG = "kinova_lfd.data_collection.human_demo.perception"
SERVER_MODULES = {
    "segmentation": f"{_PKG}.segmentation.sam3",
    "pose": f"{_PKG}.pose.foundationpose",
    "hand": f"{_PKG}.hand.hamer",
}


def build_iter_parser() -> argparse.ArgumentParser:
    parser = build_parser()
    parser.description = "Track objects and hands in human demos, running one model server at a time."
    group = parser.add_argument_group("servers (started and stopped by this script)")
    group.add_argument("--server-python", type=str, default=sys.executable, help="Python that runs the servers.")
    group.add_argument("--sam3-port", type=int, default=8001)
    group.add_argument("--pose-port", type=int, default=8002)
    group.add_argument("--hand-port", type=int, default=8003)
    group.add_argument("--hand-detector", type=str, default="yolov8", choices=HAND_DETECTORS)
    group.add_argument(
        "--sam3-offload-video", action="store_true", help="SAM3: keep decoded frames on the CPU (less GPU memory)."
    )
    group.add_argument("--startup-timeout", type=float, default=900.0, help="Seconds to wait for a server to load.")
    return parser


def server_command(stage: str, args: argparse.Namespace, port: int) -> list[str]:
    cmd = [args.server_python, "-m", SERVER_MODULES[stage], "--port", str(port)]
    if stage == "segmentation" and args.sam3_offload_video:
        cmd.append("--offload-video-to-cpu")
    if stage == "hand":
        cmd += ["--detector", args.hand_detector]
    return cmd


def wait_healthy(client: ServerClient, proc: subprocess.Popen | None, timeout_s: float) -> dict:
    """Poll ``/health`` until it answers; fail early if the server process dies."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return client.health()
        except ConnectionError:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"{client.name} server exited with code {proc.returncode} while loading.") from None
            if time.monotonic() > deadline:
                raise TimeoutError(f"{client.name} server not ready after {timeout_s:.0f} s.") from None
            time.sleep(2.0)


def stop_server(proc: subprocess.Popen, name: str) -> None:
    """Stop the server's whole process group: SIGINT (uvicorn shuts down cleanly), then SIGTERM, then SIGKILL."""
    for sig, wait_s in ((signal.SIGINT, 30), (signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        if proc.poll() is not None:
            break
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=wait_s)
        except subprocess.TimeoutExpired:
            continue
    print(f"[Iter] {name} server stopped (GPU memory released).")


@contextmanager
def model_server(stage: str, args: argparse.Namespace, url: str, port: int):
    """Run this stage's server for the duration of the block (reuse one already on ``port``)."""
    client = ServerClient(url, name=stage)
    try:
        client.health()
        print(f"[Iter] A {stage} server is already running at {url}; using it and leaving it running.")
        yield
        return
    except ConnectionError:
        pass
    cmd = server_command(stage, args, port)
    print(f"[Iter] Starting {stage} server: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd, start_new_session=True)  # own process group, so the stop reaches its children
    try:
        t0 = time.monotonic()
        wait_healthy(client, proc, args.startup_timeout)
        print(f"[Iter] {stage} server ready after {time.monotonic() - t0:.0f} s.")
        yield
    finally:
        stop_server(proc, stage)


def main(argv: list[str] | None = None) -> int:
    args = build_iter_parser().parse_args(argv)
    stages = tuple(s for s in STAGES if s in args.stages)
    seg_url, pose_url, hand_url = (f"http://127.0.0.1:{p}" for p in (args.sam3_port, args.pose_port, args.hand_port))
    base = PerceptionCfg(
        stages=stages,
        objects=load_object_specs(args.objects) if any(s in stages for s in OBJECT_STAGES) else [],
        segmenter=Sam3Cfg(server_url=seg_url),
        pose=FoundationPoseCfg(server_url=pose_url),
        hand=HamerCfg(server_url=hand_url),
        save_overlay=args.overlay,
        hand_draw_mesh=args.hand_mesh,
        hand_draw_skeleton=args.hand_skeleton,
        hand_draw_palm_axes=args.hand_palm_axes,
        hand_palm_axis_len=args.hand_palm_axis_len,
        frame="robot" if args.robot_frame else "camera",
        apriltag=apriltag_cfg_from_args(args),
    )
    ports = {"segmentation": (seg_url, args.sam3_port), "pose": (pose_url, args.pose_port), "hand": (hand_url, args.hand_port)}

    # 1. One server at a time, each over all episodes.
    for stage in stages:
        print(f"\n[Iter] ===== stage: {stage} =====")
        with model_server(stage, args, *ports[stage]):
            PerceptionPipeline(replace(base, stages=(stage,), save_overlay=False)).run(args.dataset, args.episodes)

    # 2. Overlays from the results on disk (CPU only; the pipeline here never contacts a server).
    if args.overlay:
        print("\n[Iter] ===== overlays =====")
        pipeline = PerceptionPipeline(base)
        for root in map(Path, args.dataset):
            available = list_episodes(root)
            selected = available if args.episodes is None else [e for e in args.episodes if e in available]
            fps = read_fps(root)
            for ep in selected:
                for path in pipeline.render_overlays(root, ep, fps):
                    print(f"  overlay: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
