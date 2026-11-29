"""plot_object_trajectory.py.

Plot the 6D pose trajectories of tracked objects from a human-demo dataset in 3D, in the camera frame,
the robot base frame, or both side by side. Meant as a sanity check of ``convert_robot_frame.py``:

    * the robot-frame panel draws the robot base axes at the origin and the camera pose ``T_B_C``;
      the camera-frame panel draws the camera at the origin and the robot base at ``inv(T_B_C)``,
      so both panels should show the same scene from two origins.
    * ``--check`` re-applies ``T_B_C`` to the camera-frame poses and reports the error against the
      robot-frame file.

Reads ``<dataset>/6d_pose/{camera,robot}_episode_XXXXXX.npz`` (``T_C_O`` of shape (N_obj, T, 4, 4),
``valid`` (N_obj, T), ``timestamps`` (T,), and ``T_B_C`` in the robot file).

Examples::

    # static plot, both frames, with orientation triads every 10 frames
    python scripts/plot/plot_object_trajectory.py --dataset _data/human_demo --orientation
    # robot frame only, with x/y/z vs time panels and the frame-conversion check
    python scripts/plot/plot_object_trajectory.py --dataset _data/human_demo --frame robot --timeseries --check
    # animation, saved as a gif (mp4 needs ffmpeg)
    python scripts/plot/plot_object_trajectory.py --dataset _data/human_demo --animate --orientation \\
      --save outputs/traj.gif

Written by Will Solow, 2026.
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from mpl_toolkits.mplot3d.art3d import Line3DCollection

POSE_DIR = "6d_pose"
FRAMES = ("camera", "robot")
AXIS_COLORS = ("tab:red", "tab:green", "tab:blue")  # x, y, z
OBJ_CMAPS = ("viridis", "plasma", "cividis", "cool", "spring", "winter")
OBJ_COLORS = ("tab:purple", "tab:orange", "tab:cyan", "tab:pink", "tab:olive", "tab:brown")


@dataclass
class Trajectory:
    """Poses of every object in one frame. ``T`` is (N_obj, T, 4, 4); ``valid`` is (N_obj, T)."""

    frame: str
    names: list[str]
    T: np.ndarray
    valid: np.ndarray
    t: np.ndarray
    T_B_C: np.ndarray | None


def load_trajectory(dataset: Path, episode: int, frame: str) -> Trajectory:
    path = dataset / POSE_DIR / f"{frame}_episode_{episode:06d}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found" + (" (run convert_robot_frame.py)" if frame == "robot" else ""))
    d = np.load(path, allow_pickle=True)
    T = d["T_C_O"]
    valid = d["valid"] if "valid" in d.files else np.ones(T.shape[:2], dtype=bool)
    valid = valid & np.isfinite(T).all(axis=(-1, -2))
    t = d["timestamps"] if "timestamps" in d.files else np.arange(T.shape[1], dtype=float)
    T_B_C = d["T_B_C"] if "T_B_C" in d.files else None
    return Trajectory(frame, [str(n) for n in d["object_names"]], T, valid, t, T_B_C)


def select_objects(traj: Trajectory, names: list[str] | None) -> Trajectory:
    if not names:
        return traj
    unknown = set(names) - set(traj.names)
    if unknown:
        raise ValueError(f"unknown objects {sorted(unknown)}; available: {traj.names}")
    idx = [traj.names.index(n) for n in names]
    return Trajectory(traj.frame, names, traj.T[idx], traj.valid[idx], traj.t, traj.T_B_C)


def reference_poses(traj: Trajectory, T_B_C: np.ndarray | None) -> dict[str, np.ndarray]:
    """Fixed frames to draw in this panel: the panel's own origin and the other frame's origin."""
    eye = np.eye(4)
    if traj.frame == "robot":
        refs = {"robot base": eye}
        if T_B_C is not None:
            refs["camera"] = T_B_C
    else:
        refs = {"camera": eye}
        if T_B_C is not None:
            refs["robot base"] = np.linalg.inv(T_B_C)
    return refs


def check_conversion(cam: Trajectory, rob: Trajectory) -> None:
    """Compare ``T_B_C @ T_C_O`` (camera file) with the robot file's poses."""
    if rob.T_B_C is None:
        print("[Check] robot file has no T_B_C; skipping.")
        return
    if cam.T.shape != rob.T.shape:
        print(f"[Check] shape mismatch: camera {cam.T.shape} vs robot {rob.T.shape}")
        return
    pred = rob.T_B_C @ cam.T
    both = cam.valid & rob.valid
    if (cam.valid != rob.valid).any():
        print(f"[Check] valid masks differ on {(cam.valid != rob.valid).sum()} frame(s).")
    for i, name in enumerate(cam.names):
        m = both[i]
        if not m.any():
            print(f"[Check] {name}: no valid frames.")
            continue
        dp = np.linalg.norm(pred[i, m, :3, 3] - rob.T[i, m, :3, 3], axis=-1)
        R_err = np.swapaxes(pred[i, m, :3, :3], -1, -2) @ rob.T[i, m, :3, :3]
        # ||R - I||_F = 2*sqrt(2)*sin(theta/2); numerically stable near 0 (arccos of the trace is not).
        fro = np.linalg.norm(R_err - np.eye(3), axis=(-2, -1))
        ang = np.degrees(2 * np.arcsin(np.clip(fro / (2 * np.sqrt(2)), 0, 1)))
        print(
            f"[Check] {name}: {m.sum()} frames | pos err max {dp.max() * 1e3:.4f} mm, mean {dp.mean() * 1e3:.4f} mm"
            f" | rot err max {ang.max():.4f} deg"
        )
        p = rob.T[i, m, :3, 3]
        print(
            f"        robot-frame position range [m]: x [{p[:, 0].min():+.3f}, {p[:, 0].max():+.3f}]"
            f"  y [{p[:, 1].min():+.3f}, {p[:, 1].max():+.3f}]  z [{p[:, 2].min():+.3f}, {p[:, 2].max():+.3f}]"
        )


# ----------------------------------------------------------------------------------------------- drawing


def draw_triad(ax, T: np.ndarray, length: float, lw: float = 1.5, alpha: float = 1.0, label: str | None = None):
    """Draw the x/y/z axes of pose ``T``; returns the line artists."""
    o = T[:3, 3]
    lines = []
    for k in range(3):
        e = o + length * T[:3, k]
        (ln,) = ax.plot(*zip(o, e), color=AXIS_COLORS[k], lw=lw, alpha=alpha)
        lines.append(ln)
    if label:
        lines.append(ax.text(*o, f" {label}", fontsize=8, color="0.25"))
    return lines


def segments(p: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Line segments between consecutive valid frames; returns (segments (M, 2, 3), start-frame index (M,))."""
    idx = np.flatnonzero(valid[:-1] & valid[1:])
    return np.stack([p[idx], p[idx + 1]], axis=1), idx


def set_equal_aspect(ax, pts: np.ndarray, pad: float = 0.05) -> None:
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    c, r = (lo + hi) / 2, max((hi - lo).max() / 2, 0.05) * (1 + pad)
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))


def panel_points(traj: Trajectory, refs: dict[str, np.ndarray]) -> np.ndarray:
    pts = [traj.T[i, traj.valid[i], :3, 3] for i in range(len(traj.names))]
    pts += [T[None, :3, 3] for T in refs.values()]
    return np.concatenate(pts, axis=0)


def setup_panel(ax, traj: Trajectory, refs: dict[str, np.ndarray], triad_len: float) -> None:
    for name, T in refs.items():
        draw_triad(ax, T, 2 * triad_len, lw=2.5, label=name)
    set_equal_aspect(ax, panel_points(traj, refs))
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(f"{traj.frame} frame")
    if traj.frame == "camera":
        # Optical frame: z forward, y down. Look roughly from behind the camera.
        ax.view_init(elev=-70, azim=-90)


def plot_static(trajs: list[Trajectory], refs: list[dict], args) -> plt.Figure:
    n = len(trajs)
    fig = plt.figure(figsize=(7 * n, 11 if args.timeseries else 7))
    t = trajs[0].t
    norm = plt.Normalize(t.min(), t.max())
    for col, (traj, ref) in enumerate(zip(trajs, refs)):
        ax = fig.add_subplot(2 if args.timeseries else 1, n, col + 1, projection="3d")
        setup_panel(ax, traj, ref, args.triad_length)
        for i, name in enumerate(traj.names):
            p, v = traj.T[i, :, :3, 3], traj.valid[i]
            segs, idx = segments(p, v)
            lc = Line3DCollection(segs, cmap=OBJ_CMAPS[i % len(OBJ_CMAPS)], norm=norm, lw=2.5)
            lc.set_array(t[idx])
            ax.add_collection(lc)
            vi = np.flatnonzero(v)
            if len(vi):
                ax.scatter(*p[vi[0]], color="green", s=50, marker="o", depthshade=False, label=f"{name} start")
                ax.scatter(*p[vi[-1]], color="red", s=60, marker="X", depthshade=False, label=f"{name} end")
            if args.orientation:
                for k in vi[:: args.orient_every]:
                    draw_triad(ax, traj.T[i, k], args.triad_length, lw=1.0, alpha=0.8)
            if col == n - 1:
                cb = fig.colorbar(lc, ax=ax, shrink=0.6, pad=0.1)
                cb.set_label(f"{name} time [s]")
        ax.legend(loc="upper left", fontsize=8)

        if args.timeseries:
            ts = fig.add_subplot(2, n, n + col + 1)
            for i, name in enumerate(traj.names):
                p = np.where(traj.valid[i, :, None], traj.T[i, :, :3, 3], np.nan)
                for k, a in enumerate("xyz"):
                    ts.plot(t, p[:, k], color=AXIS_COLORS[k], ls=("-", "--", ":")[i % 3], label=f"{name} {a}")
            ts.set_xlabel("time [s]")
            ts.set_ylabel("position [m]")
            ts.set_title(f"{traj.frame} frame position")
            ts.grid(alpha=0.3)
            ts.legend(fontsize=8, ncol=len(traj.names))
    fig.tight_layout()
    return fig


def plot_animated(trajs: list[Trajectory], refs: list[dict], args):
    n = len(trajs)
    t = trajs[0].t
    num_frames = len(t)
    fig = plt.figure(figsize=(7 * n, 7))
    title = fig.suptitle("")
    state = []  # per panel: (ax, traj, trail lines, heads, triad artists list)
    for col, (traj, ref) in enumerate(zip(trajs, refs)):
        ax = fig.add_subplot(1, n, col + 1, projection="3d")
        setup_panel(ax, traj, ref, args.triad_length)
        trails, heads = [], []
        for i, name in enumerate(traj.names):
            c = OBJ_COLORS[i % len(OBJ_COLORS)]
            # Faint full path for context, then the growing trail on top.
            p = np.where(traj.valid[i, :, None], traj.T[i, :, :3, 3], np.nan)
            ax.plot(*p.T, color=c, lw=0.8, alpha=0.2)
            (trail,) = ax.plot([], [], [], color=c, lw=2.5, label=name)
            (head,) = ax.plot([], [], [], "o", color=c, ms=7)
            trails.append(trail)
            heads.append(head)
        ax.legend(loc="upper left", fontsize=8)
        state.append({"ax": ax, "traj": traj, "trails": trails, "heads": heads, "triads": []})

    def update(f: int):
        artists = [title]
        lo = 0 if args.trail <= 0 else max(0, f - args.trail)
        for s in state:
            traj, ax = s["traj"], s["ax"]
            for a in s["triads"]:
                a.remove()
            s["triads"] = []
            for i in range(len(traj.names)):
                p = np.where(traj.valid[i, lo : f + 1, None], traj.T[i, lo : f + 1, :3, 3], np.nan)
                s["trails"][i].set_data_3d(*p.T)
                if traj.valid[i, f]:
                    s["heads"][i].set_data_3d(*([v] for v in traj.T[i, f, :3, 3]))
                    if args.orientation:
                        s["triads"] += draw_triad(ax, traj.T[i, f], 1.5 * args.triad_length, lw=2.0)
                else:
                    s["heads"][i].set_data_3d([], [], [])
            artists += s["trails"] + s["heads"] + s["triads"]
        title.set_text(f"frame {f}/{num_frames - 1}   t = {t[f]:.2f} s")
        return artists

    interval = 1000.0 / args.fps if args.fps else 1000.0 * np.median(np.diff(t)) / args.speed
    anim = animation.FuncAnimation(fig, update, frames=num_frames, interval=interval, blit=False)
    return fig, anim, 1000.0 / interval


# ----------------------------------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plot 3D object trajectories from a human-demo dataset.")
    p.add_argument("--dataset", type=Path, default=Path("_data/human_demo"), help="Dataset root.")
    p.add_argument("--episode", type=int, default=0, help="Episode index.")
    p.add_argument("--frame", choices=(*FRAMES, "both"), default="both", help="Which frame(s) to plot.")
    p.add_argument("--objects", nargs="*", default=None, help="Object names to plot (default: all).")
    p.add_argument("--orientation", action="store_true", help="Draw object orientation axes (x=red, y=green, z=blue).")
    p.add_argument("--orient-every", type=int, default=10, help="Static plot: draw a triad every N valid frames.")
    p.add_argument("--triad-length", type=float, default=0.03, help="Object axis length [m] (reference axes are 2x).")
    p.add_argument("--timeseries", action="store_true", help="Static plot: add x/y/z vs time panels.")
    p.add_argument("--animate", action="store_true", help="Animate instead of a static plot.")
    p.add_argument("--trail", type=int, default=0, help="Animation: trail length in frames (0 = full history).")
    p.add_argument("--speed", type=float, default=1.0, help="Animation: playback speed vs real time.")
    p.add_argument("--fps", type=float, default=None, help="Animation: fixed fps (overrides --speed).")
    p.add_argument("--check", action="store_true", help="Verify robot poses == T_B_C @ camera poses.")
    p.add_argument("--save", type=Path, default=None, help="Save to file (.png/.pdf static; .gif/.mp4 animation).")
    p.add_argument("--no-show", action="store_true", help="Do not open a window.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    frames = FRAMES if args.frame == "both" or args.check else (args.frame,)
    loaded = {f: select_objects(load_trajectory(args.dataset, args.episode, f), args.objects) for f in frames}
    if args.check:
        check_conversion(loaded["camera"], loaded["robot"])

    shown = FRAMES if args.frame == "both" else (args.frame,)
    trajs = [loaded[f] for f in shown]
    T_B_C = loaded["robot"].T_B_C if "robot" in loaded else None
    if T_B_C is None:  # camera-only: still try to place the robot base
        rob = args.dataset / POSE_DIR / f"robot_episode_{args.episode:06d}.npz"
        T_B_C = np.load(rob)["T_B_C"] if rob.exists() else None
    refs = [reference_poses(tr, T_B_C) for tr in trajs]

    if args.animate:
        fig, anim, fps = plot_animated(trajs, refs, args)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            writer = "pillow" if args.save.suffix.lower() == ".gif" else "ffmpeg"
            print(f"[Plot] saving animation to {args.save} ({writer}, {fps:.1f} fps) ...")
            anim.save(args.save, writer=writer, fps=fps, dpi=100)
    else:
        fig = plot_static(trajs, refs, args)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.save, dpi=150, bbox_inches="tight")
    if args.save:
        print(f"[Plot] saved {args.save}")
    if not args.no_show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
