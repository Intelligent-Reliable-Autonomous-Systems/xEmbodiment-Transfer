import argparse
import glob
import importlib.util
import os
import random
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_prep():
    for path in sorted(glob.glob(os.path.join(HERE, "prepare*.py")), key=lambda p: "no_color" not in p):
        spec = importlib.util.spec_from_file_location("prep", path)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception:  # noqa: BLE001
            continue
        if hasattr(mod, "episode_role_features"):
            return mod
    sys.exit("No prepare script with the role features next to this script.")


prep = _load_prep()


def cleaned(ds, ep, args):
    hand_path = prep.episode_file(os.path.join(ds, "hand_pose"), ep)
    try:
        ref = prep.load_hand(hand_path, "right")
    except KeyError:
        ref = prep.load_hand(hand_path, "left")
    hands_raw = {h: prep.load_hand(hand_path, h, len(ref[0])) for h in ("left", "right")}
    poses, val = prep.load_objects(
        prep.episode_file(os.path.join(ds, "6d_pose"), ep), len(ref[0]), prep.object_names_from_meta(ds)
    )
    T = min([len(k) for k, _ in hands_raw.values()] + [len(p) for p in poses.values()])
    cubes = {}
    for n in sorted(poses):
        P = poses[n][:T]
        raw = np.concatenate([P[:, :3, 3], P[:, :3, 0], P[:, :3, 1]], axis=1)
        c = prep.smooth(prep.fill_gaps(raw, val[n][:T], args.max_gap), args.smooth)
        ok = c.any(axis=1)
        if ok.any():
            cubes[n] = {"p": c[:, :3], "ok": ok, "R0": prep._rot_from_6d(c[ok][:1, 3:])[0]}
    grips = {}
    for h, (kp, det) in hands_raw.items():
        kp = prep.smooth(prep.fill_gaps(kp[:T].reshape(T, -1), det[:T], args.max_gap), args.smooth).reshape(T, 21, 3)
        ok = kp.any(axis=(1, 2))
        grip = (kp[:, prep.THUMB_TIP] + kp[:, prep.INDEX_TIP]) / 2
        near = np.zeros(T, bool)
        for c in cubes.values():
            near |= ok & c["ok"] & (np.linalg.norm(grip - c["p"], axis=1) < prep.HOLD_DIST)
        grips[h] = {"p": grip, "ok": ok, "n_hold": int(near.sum())}
    active = max(grips, key=lambda h: (grips[h]["n_hold"], grips[h]["ok"].sum()))
    return cubes, grips[active], active


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--episodes", type=int, nargs="*")
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--all-cubes", action="store_true")
    ap.add_argument("--min-move", type=float, default=0.03, help="Metres a cube must move to be drawn.")
    ap.add_argument("--no-hands", action="store_true")
    ap.add_argument("--color-by", default="episode", choices=["episode", "label"])
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--max-gap", type=int, default=15)
    ap.add_argument("--elev", type=float, default=28)
    ap.add_argument("--azim", type=float, default=-60)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    eps = list(args.episodes or [])
    if args.random:
        pool = [e for e in prep.tracked_episodes(args.dataset) if e not in eps]
        eps += sorted(random.Random(args.seed).sample(pool, min(args.random, len(pool))))
    if not eps:
        sys.exit("Give --episodes or --random N.")
    labels = prep.read_labels(args.dataset) if os.path.exists(os.path.join(args.dataset, "labels.csv")) else {}

    data = {}
    for ep in eps:
        try:
            data[ep] = cleaned(args.dataset, ep, args)
        except Exception as e:  # noqa: BLE001
            print(f"episode {ep}: skipped ({type(e).__name__}: {e})")
    if not data:
        sys.exit("Nothing to plot.")

    # one common table-aligned frame for all episodes
    rests = [c["R0"] for cubes, _, _ in data.values() for c in cubes.values()]
    up = prep._table_up(rests)
    x = np.array([1.0, 0, 0]) - up[0] * up
    x /= np.linalg.norm(x)
    B = np.stack([x, np.cross(up, x), up])
    starts = [c["p"][np.argmax(c["ok"])] for cubes, _, _ in data.values() for c in cubes.values()]
    origin = np.mean(starts, axis=0)

    def tf(P):
        return (P - origin) @ B.T

    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(projection="3d")
    palette = plt.get_cmap("tab10")
    for k, (ep, (cubes, grip, active)) in enumerate(data.items()):
        if args.color_by == "label" and ep in labels:
            col = "tab:green" if labels[ep] == 1 else "tab:red"
        else:
            col = palette(k % 10)
        drawn = False
        for n, c in cubes.items():
            q = tf(c["p"][c["ok"]])
            moved = np.linalg.norm(q - q[0], axis=1).max()
            if moved < args.min_move and not args.all_cubes:
                continue
            ax.plot(q[:, 0], q[:, 1], q[:, 2], color=col, lw=2.5 if moved >= args.min_move else 1, alpha=0.95)
            ax.scatter(*q[0], color=col, s=90, marker="o", edgecolor="k", zorder=5)
            ax.scatter(*q[-1], color=col, s=110, marker="X", edgecolor="k", zorder=5)
            if not drawn:
                ax.text(*(q[0] + [0, 0, 0.015]), str(ep), color="k", fontsize=13, fontweight="bold")
                drawn = True
        if not args.no_hands and grip["ok"].any():
            g = tf(grip["p"][grip["ok"]])
            ax.plot(g[:, 0], g[:, 1], g[:, 2], color=col, lw=1.2, ls="--", alpha=0.7)
            ax.scatter(*g[0], color=col, s=40, marker="o", edgecolor="k", alpha=0.7)
            ax.scatter(*g[-1], color=col, s=50, marker="X", edgecolor="k", alpha=0.7)
            if not drawn:
                ax.text(*(g[0] + [0, 0, 0.015]), str(ep), color="k", fontsize=13, fontweight="bold")
        lab = f"  label={labels[ep]}" if ep in labels else ""
        print(f"episode {ep}: {sum(1 for c in cubes.values() if np.linalg.norm(tf(c['p'][c['ok']]) - tf(c['p'][c['ok']])[0], axis=1).max() >= args.min_move)} moved cube(s), active hand = {active}{lab}")

    handles = [
        Line2D([], [], color="k", marker="o", ls="", ms=9, label="start"),
        Line2D([], [], color="k", marker="X", ls="", ms=9, label="end"),
        Line2D([], [], color="gray", lw=2.5, label="cube"),
    ]
    if not args.no_hands:
        handles.append(Line2D([], [], color="gray", lw=1.2, ls="--", label="hand (grip point)"))
    if args.color_by == "label":
        handles += [Line2D([], [], color="tab:green", lw=3, label="feasible"),
                    Line2D([], [], color="tab:red", lw=3, label="not feasible")]  # fmt: skip
    ax.legend(handles=handles, loc="upper left", fontsize=11)
    ax.set_xlabel("x [m]", fontsize=12, fontweight="bold")
    ax.set_ylabel("y [m]", fontsize=12, fontweight="bold")
    ax.set_zlabel("z [m] (up)", fontsize=12, fontweight="bold")
    ax.view_init(elev=args.elev, azim=args.azim)
    ax.set_title(f"{os.path.basename(args.dataset.rstrip('/'))}: episodes {', '.join(map(str, data))}", fontsize=12)

    out = args.out or os.path.join(args.dataset, "plots", f"trajectories_3d_{'_'.join(map(str, data))}.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()