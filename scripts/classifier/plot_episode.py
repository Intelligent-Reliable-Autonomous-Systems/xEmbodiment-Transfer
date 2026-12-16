import argparse
import glob
import importlib.util
import os
import random
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_prep():
    """Use the prepare script in this folder that has the colour/hand-independent features."""
    tried = []
    for path in sorted(glob.glob(os.path.join(HERE, "prepare*.py")), key=lambda p: "no_color" not in p):
        spec = importlib.util.spec_from_file_location("prep", path)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception:  # noqa: BLE001
            continue
        tried.append(os.path.basename(path))
        if hasattr(mod, "episode_role_features"):
            print(f"(using {os.path.basename(path)})")
            return mod
    sys.exit(f"No prepare script with the role features next to this script (checked: {tried}).")


prep = _load_prep()

COLORS = {"pink": "hotpink", "blue": "royalblue", "orange": "darkorange", "red": "red",
          "yellow": "gold", "green": "limegreen", "purple": "purple", "black": "black"}  # fmt: skip
HAND_COLORS = {"left": "cyan", "right": "magenta"}


def cube_color(name):
    return next((c for k, c in COLORS.items() if k in name.lower()), "gray")


def load_episode(ds, ep):
    hand_path = prep.episode_file(os.path.join(ds, "hand_pose"), ep)
    try:
        ref = prep.load_hand(hand_path, "right")
    except KeyError:
        ref = prep.load_hand(hand_path, "left")
    hands = {h: prep.load_hand(hand_path, h, len(ref[0])) for h in ("left", "right")}
    poses, val = prep.load_objects(
        prep.episode_file(os.path.join(ds, "6d_pose"), ep), len(ref[0]), prep.object_names_from_meta(ds)
    )
    T = min([len(k) for k, _ in hands.values()] + [len(p) for p in poses.values()])
    hands = {h: (k[:T], d[:T]) for h, (k, d) in hands.items()}
    cubes = {n: (poses[n][:T, :3, 3], val[n][:T]) for n in sorted(poses)}
    # the same table-'up' estimate the model features use (from how the cubes rest)
    up = prep._table_up([poses[n][int(np.argmax(val[n][:T])), :3, :3] for n in poses if val[n][:T].any()])
    return hands, cubes, T, up


def load_K(ds, ep):
    p = os.path.join(ds, "raw", f"episode_{ep:06d}", "cam_K.txt")
    return np.loadtxt(p).reshape(3, 3) if os.path.exists(p) else None


def load_frame(ds, ep, t):
    frames = sorted(glob.glob(os.path.join(ds, "raw", f"episode_{ep:06d}", "rgb", "*.png")))
    if not frames:
        return None
    img = cv2.imread(frames[min(t, len(frames) - 1)])
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None


def project(P, K):
    z = np.where(P[:, 2] > 1e-6, P[:, 2], np.nan)
    return np.stack([K[0, 0] * P[:, 0] / z + K[0, 2], K[1, 1] * P[:, 1] / z + K[1, 2]], axis=1)


def masked(x, ok):
    x = x.astype(float).copy()
    x[~ok] = np.nan  # gaps show as breaks in the line
    return x


def plot_episode(ds, ep, label, args):
    hands, cubes, T, up = load_episode(ds, ep)
    t = np.arange(T) / args.fps
    K = load_K(ds, ep)
    role, role_names, _, summary = prep.episode_role_features(ds, ep, args.smooth, 1, args.max_gap, args.fps)
    role = role[:T]
    R = {n: role[:, i] for i, n in enumerate(role_names)}

    fig = plt.figure(figsize=(17, 13))
    gs = fig.add_gridspec(4, 2, height_ratios=[2.2, 1, 1, 0.9], hspace=0.65, wspace=0.18)
    title = f"{os.path.basename(ds.rstrip('/'))}  episode {ep}"
    if label is not None:
        title += f"   label = {label} ({'feasible' if label else 'NOT feasible'})"
    fig.suptitle(title, fontsize=15, fontweight="bold")

    # 1. paths drawn on a video frame
    ax = fig.add_subplot(gs[0, 0])
    img = load_frame(ds, ep, T // 2)
    if img is not None:
        ax.imshow(img)
        ax.set_title(f"Paths on the middle video frame (frame {T // 2})")
    else:
        ax.invert_yaxis()
        ax.set_title("Paths in the image (no rgb frames found)")
    if K is not None:
        for h, (kp, det) in hands.items():
            uv = project(masked(kp[:, 0], det), K)
            if np.isfinite(uv).any():
                ax.plot(uv[:, 0], uv[:, 1], "-", color=HAND_COLORS[h], lw=2, label=f"{h} wrist")
                f, l = np.flatnonzero(det)[[0, -1]]
                ax.plot(*uv[f], "o", color=HAND_COLORS[h], ms=9, mec="k")
                ax.plot(*uv[l], "x", color=HAND_COLORS[h], ms=11, mew=3)
        for n, (p, ok) in cubes.items():
            if ok.any():
                uv = project(masked(p, ok), K)
                ax.plot(uv[:, 0], uv[:, 1], "-", color=cube_color(n), lw=2.5, label=n)
                f, l = np.flatnonzero(ok)[[0, -1]]
                ax.plot(*uv[f], "o", color=cube_color(n), ms=9, mec="k")
                ax.plot(*uv[l], "x", color=cube_color(n), ms=11, mew=3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc="upper right", framealpha=0.8)
    ax.set_xticks([])
    ax.set_yticks([])

    # 2. 3D paths
    ax3 = fig.add_subplot(gs[0, 1], projection="3d")
    for h, (kp, det) in hands.items():
        w = masked(kp[:, 0], det)
        if np.isfinite(w).any():
            ax3.plot(w[:, 0], w[:, 2], -w[:, 1], color=HAND_COLORS[h], lw=1.5, label=f"{h} wrist")
    for n, (p, ok) in cubes.items():
        if ok.any():
            q = masked(p, ok)
            ax3.plot(q[:, 0], q[:, 2], -q[:, 1], color=cube_color(n), lw=2.5, label=n)
            ax3.scatter(*q[np.argmax(ok)][[0, 2]], -q[np.argmax(ok)][1], color=cube_color(n), s=40, edgecolor="k")
    ax3.set_xlabel("x (m, right)")
    ax3.set_ylabel("z (m, away from camera)")
    ax3.set_zlabel("-y (m, up in image)")
    ax3.set_title("3D paths (camera coordinates)")

    def time_axis(a):
        a.set_xlim(0, t[-1])
        sec = a.secondary_xaxis("top", functions=(lambda s: s * args.fps, lambda f: f / args.fps))
        sec.set_xlabel("video frame", fontsize=8)
        sec.tick_params(labelsize=8)

    # 3. cube lift (same definition as the model feature held_lift: along the estimated table normal)
    ax = fig.add_subplot(gs[1, 0])
    for n, (p, ok) in cubes.items():
        if ok.any():
            start = p[np.argmax(ok)]
            ax.plot(t, masked((p - start) @ up * 100, ok), color=cube_color(n), lw=2, label=n)
    ax.axhline(prep.LIFT_MIN * 100, ls="--", color="gray", lw=1)
    ax.text(0.01, prep.LIFT_MIN * 100, " 'lifted' threshold", fontsize=8, color="gray", va="bottom")
    ax.set_ylabel("cm")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Cube height vs. its own start position (0 = where it was first seen; 'up' = estimated table normal)")
    ax.legend(fontsize=8, ncol=3)
    time_axis(ax)

    # 4. grip to nearest cube
    ax = fig.add_subplot(gs[1, 1])
    for h, (kp, det) in hands.items():
        grip = (kp[:, prep.THUMB_TIP] + kp[:, prep.INDEX_TIP]) / 2
        d = np.full(T, np.nan)
        for n, (p, ok) in cubes.items():
            dist = np.where(det & ok, np.linalg.norm(grip - p, axis=1), np.nan)
            d = np.fmin(d, dist)
        ax.plot(t, d * 100, color=HAND_COLORS[h], lw=2, label=f"{h} hand")
    ax.axhline(prep.HOLD_DIST * 100, ls="--", color="gray", lw=1)
    ax.text(0.01, prep.HOLD_DIST * 100, " 'holding' threshold", fontsize=8, color="gray", va="bottom")
    ax.set_ylabel("cm")
    ax.set_ylim(0, 40)
    ax.set_title("Grip point (thumb/index) to nearest cube")
    ax.legend(fontsize=8)
    time_axis(ax)

    # 5. model features
    ax = fig.add_subplot(gs[2, 0])
    ax.step(t, R["active_holding"] * 1.0, where="post", color="k", lw=2, label="active hand holding")
    ax.step(t, R["other_holding"] * 0.9, where="post", color="gray", lw=2, label="other hand holding")
    ax.step(t, R["both_holding"] * 0.8, where="post", color="red", lw=2, label="both holding")
    ax.plot(t, R["n_cubes_moving"], color="purple", lw=1.5, label="# cubes moving")
    ax.plot(t, R["n_cubes_lifted"], color="teal", lw=1.5, label="# cubes lifted")
    ax.plot(t, R["active_n_cubes_near"], color="saddlebrown", lw=1.5, ls="--", label="# cubes near active hand")
    ax.set_title("Model features: holding / counts")
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    time_axis(ax)

    ax = fig.add_subplot(gs[2, 1])
    ax.plot(t, np.degrees(R["held_ang_speed"]), color="k", lw=2, label="held cube rotation")
    ax.plot(t, np.degrees(R["free_ang_speed"]), color="orange", lw=1.5, label="rotation of cubes not held")
    ax.plot(t, np.degrees(R["active_hand_ang_speed"]), color="magenta", lw=1, alpha=0.7, label="hand rotation")
    ax.set_ylabel("deg/s")
    ax.set_ylim(0, max(30, np.nanpercentile(np.degrees(R["held_ang_speed"]), 99) * 1.2))
    ax.set_title("Model features: rotation speeds")
    ax.legend(fontsize=8)
    time_axis(ax)

    # 6. detection timeline
    ax = fig.add_subplot(gs[3, :])
    rows = [(f"{h} hand", d, HAND_COLORS[h]) for h, (_, d) in hands.items()]
    rows += [(n, ok, cube_color(n)) for n, (_, ok) in cubes.items()]
    for i, (name, ok, c) in enumerate(rows):
        ax.fill_between(t, i - 0.4, i + 0.4, where=ok, color=c, step="post", alpha=0.85)
        ax.text(t[-1] * 1.005, i, f"{ok.mean():.0%}", va="center", fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlabel("time (s)")
    ax.set_title("Detected (filled) vs lost (empty)")
    time_axis(ax)

    names = list(prep.SUMMARY_NAMES)
    txt = "  ".join(f"{n}={v:.2g}" for n, v in zip(names, summary))
    fig.text(0.01, 0.005, "Episode summary: " + txt, fontsize=7, wrap=True)

    out_dir = args.out_dir or os.path.join(ds, "plots")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"episode_{ep:06d}.png")
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_lstm_input(data_path, ds, ep, args):
    """Plot exactly what the LSTM gets for this episode: the rows of X from the prepared .npz
    (after gap filling, smoothing and frame skipping; before normalisation)."""
    d = np.load(data_path, allow_pickle=True)
    match = np.flatnonzero((d["episode_index"] == ep) & (np.char.rstrip(d["dataset"].astype(str), "/") == ds.rstrip("/")))
    if len(match) == 0:
        match = np.flatnonzero(d["episode_index"] == ep)
    if len(match) == 0:
        return None
    i = int(match[0])
    L = int(d["lengths"][i])
    X = d["X"][i, :L]
    names = [str(n) for n in d["feature_names"]]
    stride = args.stride
    t = np.arange(L) * stride / args.fps
    cols = 4
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(17, 2.1 * rows), sharex=True)
    label = int(d["y"][i])
    split = str(d["split"][i]) if "split" in d.files else ""
    fig.suptitle(f"What the LSTM receives: episode {ep}  label={label}  {split}   "
                 f"({L} steps, 1 of every {stride} frames, values before normalisation)",
                 fontsize=13, fontweight="bold")  # fmt: skip
    for j, ax in enumerate(axes.flat):
        if j >= len(names):
            ax.axis("off")
            continue
        y = X[:, j]
        if names[j].endswith(("ang_speed",)):
            y = np.degrees(y)
        ax.plot(t, y, lw=1.5, color="k" if not names[j].endswith("_valid") else "gray")
        ax.set_title(names[j] + (" (deg/s)" if names[j].endswith("ang_speed") else ""), fontsize=9)
        ax.tick_params(labelsize=7)
        sec = ax.secondary_xaxis("top", functions=(lambda s: s * args.fps, lambda f: f / args.fps))
        sec.tick_params(labelsize=6)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)   [top axis: video frame]", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.join(args.out_dir or os.path.join(ds, "plots"), f"episode_{ep:06d}_lstm_input.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=85)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--episodes", type=int, nargs="*", help="Episode numbers to plot.")
    ap.add_argument("--random", type=int, default=0, help="Plot N random tracked episodes.")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--max-gap", type=int, default=15)
    ap.add_argument("--data", help="Prepared .npz (e.g. lstm_data_role.npz): also plot exactly what the LSTM gets.")
    ap.add_argument("--stride", type=int, default=3, help="Frame skip used when the .npz was made.")
    ap.add_argument("--out-dir", default=None, help="Folder for the images (default: <dataset>/plots).")
    args = ap.parse_args()

    eps = list(args.episodes or [])
    if args.random:
        rng = random.Random(args.seed)
        pool = [e for e in prep.tracked_episodes(args.dataset) if e not in eps]
        eps += sorted(rng.sample(pool, min(args.random, len(pool))))
    if not eps:
        sys.exit("Give --episodes or --random N.")

    labels = {}
    if os.path.exists(os.path.join(args.dataset, "labels.csv")):
        labels = prep.read_labels(args.dataset)
    for ep in eps:
        try:
            out = plot_episode(args.dataset, ep, labels.get(ep), args)
            print(f"episode {ep:3d}: {out}")
            if args.data:
                out2 = plot_lstm_input(args.data, args.dataset, ep, args)
                print(f"             {out2 or 'not in ' + args.data + ' (no label?)'}")
        except Exception as e:  # noqa: BLE001
            print(f"episode {ep:3d}: FAILED ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()