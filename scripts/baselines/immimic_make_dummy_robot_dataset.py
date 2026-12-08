r"""immimic_make_dummy_robot_dataset.py.

Write a synthetic Gen3 robot dataset (same features as ``record_gen3.py`` with ``mj_gen3``) whose
EE trajectories follow a retargeted human demo, so ImMimic co-training can be smoke-tested before
real robot demos exist.

Example::

    python scripts/imitation/immimic_make_dummy_robot_dataset.py --human-dataset human_demo \\
      --dataset-name immimic_dummy_robot --num-episodes 3

Written by Will Solow, 2026.
"""

import argparse
import shutil
import sys
from pathlib import Path

from kinova_lfd.baselines.immimic import load_human_trajectories
from kinova_lfd.baselines.immimic.synthetic import make_synthetic_robot_dataset
from kinova_lfd.imitation.dataset import resolve_local_dataset


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    p.add_argument("--human-dataset", default="human_demo")
    p.add_argument("--human-episode", type=int, default=0)
    p.add_argument("--dataset-name", default="immimic_dummy_robot", help="Output folder under _data/.")
    p.add_argument("--num-episodes", type=int, default=3)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    repo, root = resolve_local_dataset(args.human_dataset)
    human = load_human_trajectories(repo, root, episodes=[args.human_episode])[0]
    out = Path("_data") / args.dataset_name
    if out.exists():
        if not args.overwrite:
            print(f"{out} exists; pass --overwrite to replace it.")
            return 1
        shutil.rmtree(out)
    make_synthetic_robot_dataset(out, human, num_episodes=args.num_episodes, fps=args.fps)
    print(f"Wrote {args.num_episodes} synthetic robot episodes to {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
