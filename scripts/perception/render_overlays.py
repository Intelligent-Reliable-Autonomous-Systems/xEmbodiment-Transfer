"""Re-render the perception check videos of human demonstration datasets from saved results.

Like ``track_human_demo.py``, but no model runs (no server needed): the overlays are drawn from the
``.npz`` results already on disk. ``--stages`` picks which overlays to render:

    <dataset>/overlay/episode_XXXXXX_objects.mp4     from segmentation/ (+ 6d_pose/camera_* if present)   (object stages)
    <dataset>/overlay/episode_XXXXXX_hands.mp4       from hand_pose/camera_*: MANO mesh, skeleton, palm axes (hand stage)
    <dataset>/overlay/episode_XXXXXX_combined.mp4    both                                         (object + hand stages)

Existing videos at those paths are overwritten; result files and ``meta.json`` are left untouched.

Usage:
    # hand overlay only
    python scripts/perception/render_overlays.py --dataset _data/human_demo --stages hand
    # every overlay, without the hand skeleton
    python scripts/perception/render_overlays.py --dataset _data/human_demo --objects objects.yaml --no-hand-skeleton

Written by Will Solow, 2026.
"""

import argparse
import sys
from pathlib import Path

from kinova_lfd.data_collection.human_demo.perception import STAGES, PerceptionCfg, PerceptionPipeline
from kinova_lfd.data_collection.human_demo.perception.episode_io import list_episodes, read_fps
from kinova_lfd.data_collection.human_demo.perception.pipeline import OBJECT_STAGES
from kinova_lfd.data_collection.human_demo.perception.types import load_object_specs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Re-render perception check videos from saved results.")
    parser.add_argument("--dataset", type=str, nargs="+", required=True, help="Dataset root(s), e.g. _data/human_demo.")
    parser.add_argument("--episodes", type=int, nargs="*", default=None, help="Episode indices (default: all).")
    parser.add_argument(
        "--stages", type=str, nargs="+", default=list(STAGES), choices=STAGES, help="Stages whose overlays to render."
    )
    parser.add_argument(
        "--objects",
        type=str,
        default="objects.yaml",
        help="Objects YAML file (used by the object overlay for pose axis lengths).",
    )
    hand_overlay = parser.add_argument_group("hand overlay")
    for name, what in (
        ("mesh", "the shaded MANO mesh"),
        ("skeleton", "the 21-joint skeleton"),
        ("palm-axes", "the palm 6D pose axes"),
    ):
        hand_overlay.add_argument(
            f"--hand-{name}", action=argparse.BooleanOptionalAction, default=True, help=f"Draw {what} of each hand."
        )
    hand_overlay.add_argument("--hand-palm-axis-len", type=float, default=0.05, help="Palm axis length (m).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stages = tuple(s for s in STAGES if s in args.stages)  # canonical order, no duplicates
    cfg = PerceptionCfg(
        stages=stages,
        objects=load_object_specs(args.objects) if any(s in stages for s in OBJECT_STAGES) else [],
        save_overlay=True,
        hand_draw_mesh=args.hand_mesh,
        hand_draw_skeleton=args.hand_skeleton,
        hand_draw_palm_axes=args.hand_palm_axes,
        hand_palm_axis_len=args.hand_palm_axis_len,
    )
    # Building the pipeline only creates server clients; render_overlays never contacts a server.
    pipeline = PerceptionPipeline(cfg)
    for root in map(Path, args.dataset):
        available = list_episodes(root)
        selected = available if args.episodes is None else [e for e in args.episodes if e in available]
        missing = [] if args.episodes is None else sorted(set(args.episodes) - set(available))
        if missing:
            print(f"[Overlay] {root}: no raw folder for episodes {missing}; skipping them.")
        fps = read_fps(root)
        for ep in selected:
            print(f"[Overlay] `{root}` Episode {ep} ...")
            paths = pipeline.render_overlays(root, ep, fps)
            if not paths:
                print(f"  nothing to render (no results on disk for stages {list(stages)})")
            for path in paths:
                print(f"  overlay: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
