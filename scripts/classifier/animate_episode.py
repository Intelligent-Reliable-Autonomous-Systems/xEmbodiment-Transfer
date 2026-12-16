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
    for path in sorted(glob.glob(os.path.join(HERE, "prepare*.py")), key=lambda p: "no_color" not in p):
        spec = importlib.util.spec_from_file_location("prep", path)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception:  # noqa: BLE001
            continue
        if hasattr(mod, "episode_role_features"):
            print(f"(using {os.path.basename(path)})")
            return mod
    sys.exit("No prepare script with the role features next to this script.")


prep = _load_prep()

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]  # fmt: skip
COLORS = {"pink": (255, 105, 180), "blue": (65, 105, 225), "orange": (255, 140, 0), "red": (220, 20, 20),
          "yellow": (255, 215, 0), "green": (50, 205, 50), "purple": (128, 0, 128)}  # fmt: skip
ROLE_COLORS = {"active": (255, 0, 255), "other": (0, 220, 255)}


def cube_rgb(name):
    return next((c for k, c in COLORS.items() if k in name.lower()), (128, 128, 128))


# ----------------------------------------------------------------------------- processed data
def processed_episode(ds, ep, args):
    """Cleaned hands and cubes exactly as the feature code sees them, plus the role features."""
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
            R = prep._rot_from_6d(np.where(ok[:, None], c[:, 3:], [1, 0, 0, 0, 1, 0]))
            cubes[n] = {"p": c[:, :3], "R": R, "ok": ok, "real": val[n][:T]}

    hands = {}
    for h, (kp, det) in hands_raw.items():
        kp = prep.smooth(prep.fill_gaps(kp[:T].reshape(T, -1), det[:T], args.max_gap), args.smooth).reshape(T, 21, 3)
        hands[h] = {"kp": kp, "ok": kp.any(axis=(1, 2)), "real": det[:T]}

    feats, names, tracking, _ = prep.episode_role_features(ds, ep, args.smooth, 1, args.max_gap, args.fps)
    active = next((k.split("_")[0] for k in tracking if k.endswith("(active)")), "right")
    other = "left" if active == "right" else "right"

    up = prep._table_up([c["R"][int(np.argmax(c["ok"]))] for c in cubes.values()])
    starts = [c["p"][int(np.argmax(c["ok"]))] for c in cubes.values()]
    origin = np.mean(starts, axis=0) if starts else np.zeros(3)
    xc = np.array([1.0, 0, 0]) - up[0] * up
    xc /= np.linalg.norm(xc)
    B = np.stack([xc, np.cross(up, xc), up])  # rows: table x, table y, up

    F = {n: feats[:T, i] for i, n in enumerate(names)}
    return dict(T=T, cubes=cubes, hands=hands, active=active, other=other, B=B, origin=origin, F=F)


def to_table(P, D):
    return (P - D["origin"]) @ D["B"].T


# ----------------------------------------------------------------------------- drawing
def project(P, K):
    z = np.maximum(P[..., 2], 1e-6)
    return np.stack([K[0, 0] * P[..., 0] / z + K[0, 2], K[1, 1] * P[..., 1] / z + K[1, 2]], -1)


def draw_image(img, t, D, K):
    out = img.copy()
    faded = []  # things filled in by processing (not really detected this frame)

    def hand(target, uv, col):
        for a, b in BONES:
            cv2.line(target, tuple(uv[a]), tuple(uv[b]), col, 2, cv2.LINE_AA)
        for q in uv:
            cv2.circle(target, tuple(q), 3, col, -1, cv2.LINE_AA)

    for role, h in (("active", D["active"]), ("other", D["other"])):
        H = D["hands"][h]
        if not H["ok"][t]:
            continue
        uv = project(H["kp"][t], K).astype(int)
        col = ROLE_COLORS[role]
        if H["real"][t]:
            hand(out, uv, col)
        else:
            faded.append((uv, col))
        if D["F"][f"{role}_holding"][t] > 0:
            cv2.putText(out, "HOLD", tuple(uv[0] + [10, -10]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
    for n, C in D["cubes"].items():
        if not C["ok"][t]:
            continue
        col = cube_rgb(n)
        c = project(C["p"][t], K).astype(int)
        cv2.rectangle(out, tuple(c - 7), tuple(c + 7), col, -1 if C["real"][t] else 2, cv2.LINE_AA)  # hollow = filled in
        cv2.rectangle(out, tuple(c - 8), tuple(c + 8), (0, 0, 0), 1, cv2.LINE_AA)
        for axis, acol in zip(range(3), ((255, 0, 0), (0, 200, 0), (0, 0, 255))):
            tip = project(C["p"][t] + C["R"][t][:, axis] * 0.03, K).astype(int)
            cv2.line(out, tuple(c), tuple(tip), acol, 2, cv2.LINE_AA)
    if faded:
        layer = out.copy()
        for uv, col in faded:
            hand(layer, uv, col)
        out = cv2.addWeighted(layer, 0.4, out, 0.6, 0)
    return out


def load_K(ds, ep):
    """Camera matrix from raw/cam_K.txt, else the intrinsics stored in the hand tracking file."""
    p = os.path.join(ds, "raw", f"episode_{ep:06d}", "cam_K.txt")
    if os.path.exists(p):
        return np.loadtxt(p).reshape(3, 3)
    d = np.load(prep.episode_file(os.path.join(ds, "hand_pose"), ep), allow_pickle=True)
    if "intrinsic_k" in d.files:
        return np.asarray(d["intrinsic_k"], dtype=float).reshape(-1, 9)[0].reshape(3, 3)
    raise FileNotFoundError("no cam_K.txt and no intrinsic_k in the hand file")


def frame_source(ds, ep, T, args):
    """Return get_frame(t) -> RGB image at the camera resolution (640x480 by default).
    Uses raw/episode_X/rgb/*.png if present, else --video (mp4 or gif, optionally cropped)."""
    pngs = sorted(glob.glob(os.path.join(ds, "raw", f"episode_{ep:06d}", "rgb", "*.png")))
    if pngs:
        return lambda t: cv2.cvtColor(cv2.imread(pngs[min(t, len(pngs) - 1)]), cv2.COLOR_BGR2RGB)
    if not args.video:
        raise FileNotFoundError("no rgb frames in raw/; give --video")
    cap = cv2.VideoCapture(args.video)
    vid = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if args.video_crop:
            x, y, w, h = args.video_crop
            fr = fr[y : y + h, x : x + w]
        vid.append(cv2.cvtColor(cv2.resize(fr, (args.cam_w, args.cam_h), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
    if not vid:
        raise FileNotFoundError(f"could not read frames from {args.video}")
    return lambda t: vid[min(len(vid) - 1, int(round(t * (len(vid) - 1) / max(T - 1, 1))))]


def main_figure():
    fig = plt.figure(figsize=(16, 9), dpi=80)
    gs = fig.add_gridspec(4, 2, width_ratios=[1.25, 1], height_ratios=[2.6, 0.7, 0.8, 0.8],
                          wspace=0.17, hspace=0.55, left=0.03, right=0.97, top=0.92, bottom=0.07)  # fmt: skip
    ax_img = fig.add_subplot(gs[:, 0])
    ax3 = fig.add_subplot(gs[0, 1], projection="3d")
    pos = ax3.get_position()  # 3D axes leave a wide empty margin: grow it to fill its cell
    ax3.set_position([pos.x0 - 0.04, pos.y0 - 0.05, pos.width + 0.08, pos.height + 0.09])
    ax_h = fig.add_subplot(gs[1, 1])
    ax_c = fig.add_subplot(gs[2, 1], sharex=ax_h)
    ax_r = fig.add_subplot(gs[3, 1], sharex=ax_h)
    return fig, ax_img, ax3, (ax_h, ax_c, ax_r)


def animate(ds, ep, label, args):
    D = processed_episode(ds, ep, args)
    T = D["T"]
    K = load_K(ds, ep)
    get_frame = frame_source(ds, ep, T, args)
    t_axis = np.arange(T) / args.fps

    fig, ax_img, ax3, (ax_h, ax_c, ax_r) = main_figure()
    title = f"{os.path.basename(ds.rstrip('/'))}  episode {ep}"
    if label is not None:
        title += f"   label = {label} ({'feasible' if label else 'NOT feasible'})"
    fig.suptitle(title, fontsize=15, fontweight="bold")
    F = D["F"]

    # (a) holding: one lane per flag, filled while ON
    lanes = [("both", F["both_holding"], "#D62728"), ("other hand", F["other_holding"], "#17BECF"),
             ("active hand", F["active_holding"], "#C800C8")]  # fmt: skip
    for k, (name, v, col) in enumerate(lanes):
        ax_h.fill_between(t_axis, k + 0.1, k + 0.9, where=v > 0, step="post", color=col, alpha=0.9, linewidth=0)
        ax_h.axhline(k + 0.5, color="#DDDDDD", lw=0.8, zorder=0)
    ax_h.set_yticks([0.5, 1.5, 2.5])
    ax_h.set_yticklabels([n for n, _, _ in lanes], fontsize=9)
    ax_h.set_ylim(0, 3)
    ax_h.set_title("Holding (filled = yes)", fontsize=10)
    ax_h.tick_params(labelbottom=False)

    # (b) counts
    ax_c.step(t_axis, F["active_n_cubes_near"], where="post", color="saddlebrown", lw=2, label="cubes in active hand")
    ax_c.step(t_axis, F["n_cubes_moving"], where="post", color="purple", lw=2, label="cubes moving")
    ax_c.step(t_axis, F["n_cubes_lifted"], where="post", color="teal", lw=2, ls="--", label="cubes lifted")
    top = max(2, int(max(F["active_n_cubes_near"].max(), F["n_cubes_moving"].max(), F["n_cubes_lifted"].max())) + 1)
    ax_c.set_ylim(-0.2, top)
    ax_c.set_yticks(range(0, top + 1))
    ax_c.set_title("How many cubes", fontsize=10)
    ax_c.legend(fontsize=8, loc="upper left", ncol=3)
    ax_c.tick_params(labelbottom=False)

    # (c) rotation
    ax_r.plot(t_axis, np.degrees(F["held_ang_speed"]), color="k", lw=1.8, label="held cube")
    ax_r.plot(t_axis, np.degrees(F["free_ang_speed"]), color="darkorange", lw=1.2, label="cubes not held")
    ax_r.set_ylabel("deg/s", fontsize=9)
    rmax = np.nanmax(np.degrees(np.r_[F["held_ang_speed"], F["free_ang_speed"]]))
    ax_r.set_ylim(0, max(30.0, 1.1 * rmax))
    ax_r.set_title("Cube rotation speed", fontsize=10)
    ax_r.legend(fontsize=8, loc="upper left", ncol=2)
    ax_r.set_xlabel("time (s)")
    ax_r.set_xlim(0, t_axis[-1])
    cursors = [a.axvline(0, color="k", lw=2) for a in (ax_h, ax_c, ax_r)]

    # fixed 3D limits from all processed points
    pts = [to_table(C["p"][C["ok"]], D) for C in D["cubes"].values()]
    pts += [to_table(H["kp"][H["ok"]][:, 0], D) for H in D["hands"].values() if H["ok"].any()]
    allp = np.concatenate(pts) if pts else np.zeros((1, 3))
    lo, hi = np.percentile(allp, 1, axis=0) - 0.05, np.percentile(allp, 99, axis=0) + 0.05

    first = get_frame(0)
    im = ax_img.imshow(first)
    ax_img.set_xticks([])
    ax_img.set_yticks([])
    txt = ax_img.text(10, 25, "", color="w", fontsize=12, fontweight="bold",
                      bbox=dict(facecolor="k", alpha=0.6))  # fmt: skip

    out_dir = args.out_dir or os.path.join(ds, "plots")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"episode_{ep:06d}_anim.mp4")
    fig.canvas.draw()
    W, H = fig.canvas.get_width_height()
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps / args.step, (W, H))
    trail = int(args.fps)  # 1 s

    for t in range(0, T, args.step):
        im.set_data(draw_image(get_frame(t), t, D, K))
        txt.set_text(f"frame {t}   t = {t / args.fps:.1f} s")

        ax3.cla()
        for n, C in D["cubes"].items():
            s = slice(max(0, t - trail), t + 1)
            okk = C["ok"][s]
            if okk.any():
                q = to_table(C["p"][s][okk], D)
                col = np.array(cube_rgb(n)) / 255
                ax3.plot(q[:, 0], q[:, 1], q[:, 2], color=col, lw=2)
                if C["ok"][t]:
                    p = to_table(C["p"][t : t + 1], D)[0]
                    ax3.scatter(*p, color=col, s=120, marker="s", edgecolor="k",
                                alpha=1.0 if C["real"][t] else 0.35)  # fmt: skip
        for role, h in (("active", D["active"]), ("other", D["other"])):
            Hh = D["hands"][h]
            col = np.array(ROLE_COLORS[role]) / 255
            s = slice(max(0, t - trail), t + 1)
            okk = Hh["ok"][s]
            if okk.any():
                w = to_table(Hh["kp"][s][okk][:, 0], D)
                ax3.plot(w[:, 0], w[:, 1], w[:, 2], color=col, lw=1, ls="--")
            if Hh["ok"][t]:
                k = to_table(Hh["kp"][t], D)
                for a, b in BONES:
                    ax3.plot(*zip(k[a], k[b]), color=col, lw=1.5, alpha=1.0 if Hh["real"][t] else 0.35)
        ax3.set_xlim(lo[0], hi[0])
        ax3.set_ylim(lo[1], hi[1])
        ax3.set_zlim(min(lo[2], -0.02), hi[2])
        ax3.set_xlabel("x (m)", fontsize=8)
        ax3.set_ylabel("y (m)", fontsize=8)
        ax3.set_zlabel("up (m)", fontsize=8)
        ax3.set_title(f"3D, table-aligned (active = {D['active']} hand)", fontsize=10)
        ax3.view_init(elev=args.elev, azim=args.azim)

        for cur in cursors:
            cur.set_xdata([t / args.fps, t / args.fps])
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    plt.close(fig)
    if args.gif:
        gif = out[:-4] + ".gif"
        os.system(f"ffmpeg -loglevel error -y -i '{out}' -vf \"fps=10,scale=1280:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer\" '{gif}'")
        out += f"  +  {gif}"
    return out


def _write(fig, draw_fn, T, args, out):
    """Render frames 0..T (every args.step) with draw_fn(t) into out.mp4 (+ .gif)."""
    fig.canvas.draw()
    W, H = fig.canvas.get_width_height()
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps / args.step, (W, H))
    for t in range(0, T, args.step):
        draw_fn(t)
        fig.canvas.draw()
        writer.write(cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR))
    writer.release()
    plt.close(fig)
    if args.gif:
        gif = out[:-4] + ".gif"
        os.system(f"ffmpeg -loglevel error -y -i '{out}' -vf \"fps=10,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer\" '{gif}'")
        return f"{out}  +  {gif}"
    return out


def animate_separate(ds, ep, label, args):
    """One animation per part: 3D view, holding, cube counts, rotation. No video needed."""
    D = processed_episode(ds, ep, args)
    T, F = D["T"], D["F"]
    t_axis = np.arange(T) / args.fps
    out_dir = args.out_dir or os.path.join(ds, "plots")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f"episode_{ep:06d}")
    lab = f"   label = {label}" if label is not None else ""
    outs = []

    # --- 3D view
    pts = [to_table(C["p"][C["ok"]], D) for C in D["cubes"].values()]
    pts += [to_table(H["kp"][H["ok"]][:, 0], D) for H in D["hands"].values() if H["ok"].any()]
    allp = np.concatenate(pts) if pts else np.zeros((1, 3))
    lo, hi = np.percentile(allp, 1, axis=0) - 0.05, np.percentile(allp, 99, axis=0) + 0.05
    fig = plt.figure(figsize=(8, 7), dpi=100)
    ax3 = fig.add_subplot(projection="3d")
    trail = int(args.fps)

    def draw3d(t):
        ax3.cla()
        for n, C in D["cubes"].items():
            s_ = slice(max(0, t - trail), t + 1)
            okk = C["ok"][s_]
            col = np.array(cube_rgb(n)) / 255
            if okk.any():
                q = to_table(C["p"][s_][okk], D)
                ax3.plot(q[:, 0], q[:, 1], q[:, 2], color=col, lw=2.5)
            if C["ok"][t]:
                p_ = to_table(C["p"][t : t + 1], D)[0]
                ax3.scatter(*p_, color=col, s=220, marker="s", edgecolor="k", alpha=1.0 if C["real"][t] else 0.35)
        for role, h in (("active", D["active"]), ("other", D["other"])):
            Hh = D["hands"][h]
            col = np.array(ROLE_COLORS[role]) / 255
            s_ = slice(max(0, t - trail), t + 1)
            okk = Hh["ok"][s_]
            if okk.any():
                w = to_table(Hh["kp"][s_][okk][:, 0], D)
                ax3.plot(w[:, 0], w[:, 1], w[:, 2], color=col, lw=1.2, ls="--")
            if Hh["ok"][t]:
                k = to_table(Hh["kp"][t], D)
                for a_, b_ in BONES:
                    ax3.plot(*zip(k[a_], k[b_]), color=col, lw=2, alpha=1.0 if Hh["real"][t] else 0.35)
        ax3.set_xlim(lo[0], hi[0]); ax3.set_ylim(lo[1], hi[1]); ax3.set_zlim(min(lo[2], -0.02), hi[2])
        ax3.set_xlabel("x (m)"); ax3.set_ylabel("y (m)"); ax3.set_zlabel("up (m)")
        ax3.view_init(elev=args.elev, azim=args.azim)
        ax3.set_title(f"Episode {ep}{lab}   t = {t / args.fps:.1f} s\nmagenta = active hand, cyan = other hand", fontsize=12)

    outs.append(_write(fig, draw3d, T, args, base + "_3d.mp4"))

    # --- the three graphs, each its own animation
    def graph(name, build):
        fig, ax = plt.subplots(figsize=(10, 3.4), dpi=100)
        build(ax)
        ax.set_xlim(0, t_axis[-1])
        ax.set_xlabel("time (s)")
        cur = ax.axvline(0, color="k", lw=2.5)
        fig.tight_layout()

        def draw(t):
            cur.set_xdata([t / args.fps, t / args.fps])

        outs.append(_write(fig, draw, T, args, f"{base}_{name}.mp4"))

    def holding(ax):
        lanes = [("both hands", F["both_holding"], "#D62728"), ("other hand", F["other_holding"], "#17BECF"),
                 ("active hand", F["active_holding"], "#C800C8")]  # fmt: skip
        for k, (nm, v, col) in enumerate(lanes):
            ax.fill_between(t_axis, k + 0.1, k + 0.9, where=v > 0, step="post", color=col, linewidth=0)
            ax.axhline(k + 0.5, color="#DDDDDD", lw=0.8, zorder=0)
        ax.set_yticks([0.5, 1.5, 2.5]); ax.set_yticklabels([n for n, _, _ in lanes]); ax.set_ylim(0, 3)
        ax.set_title(f"Episode {ep}: holding (filled = yes)")

    def counts(ax):
        ax.step(t_axis, F["active_n_cubes_near"], where="post", color="saddlebrown", lw=2.5, label="cubes in active hand")
        ax.step(t_axis, F["n_cubes_moving"], where="post", color="purple", lw=2.5, label="cubes moving")
        ax.step(t_axis, F["n_cubes_lifted"], where="post", color="teal", lw=2.5, ls="--", label="cubes lifted")
        top = max(2, int(max(F["active_n_cubes_near"].max(), F["n_cubes_moving"].max(), F["n_cubes_lifted"].max())) + 1)
        ax.set_ylim(-0.2, top + 0.2); ax.set_yticks(range(0, top + 1))
        ax.legend(loc="upper left", ncol=3, fontsize=9)
        ax.set_title(f"Episode {ep}: how many cubes")

    def rotation(ax):
        ax.plot(t_axis, np.degrees(F["held_ang_speed"]), color="k", lw=2, label="held cube")
        ax.plot(t_axis, np.degrees(F["free_ang_speed"]), color="darkorange", lw=1.5, label="cubes not held")
        ax.set_ylabel("deg/s"); ax.legend(loc="upper left", ncol=2, fontsize=9)
        ax.set_title(f"Episode {ep}: cube rotation speed")

    graph("holding", holding)
    graph("counts", counts)
    graph("rotation", rotation)
    return "\n             ".join(outs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--episodes", type=int, nargs="*")
    ap.add_argument("--random", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--step", type=int, default=2, help="Draw every Nth frame (2 = 15 fps video).")
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--max-gap", type=int, default=15)
    ap.add_argument("--elev", type=float, default=25, help="3D view elevation.")
    ap.add_argument("--azim", type=float, default=-60, help="3D view rotation.")
    ap.add_argument("--out-dir", default=None, help="Folder for the videos (default: <dataset>/plots).")
    ap.add_argument("--video", help="Background video (mp4/gif) when raw/rgb frames are not available.")
    ap.add_argument("--video-crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="Crop this box from --video.")
    ap.add_argument("--cam-w", type=int, default=640)
    ap.add_argument("--cam-h", type=int, default=480)
    ap.add_argument("--gif", action="store_true", help="Also write a .gif next to the .mp4.")
    ap.add_argument("--separate", action="store_true",
                    help="Write the 3D view and each graph as its own animation (no video needed).")
    args = ap.parse_args()

    eps = list(args.episodes or [])
    if args.random:
        pool = [e for e in prep.tracked_episodes(args.dataset) if e not in eps]
        eps += sorted(random.Random(args.seed).sample(pool, min(args.random, len(pool))))
    if not eps:
        sys.exit("Give --episodes or --random N.")
    labels = prep.read_labels(args.dataset) if os.path.exists(os.path.join(args.dataset, "labels.csv")) else {}
    for ep in eps:
        try:
            fn = animate_separate if args.separate else animate
            print(f"episode {ep:3d}: {fn(args.dataset, ep, labels.get(ep), args)}")
        except Exception as e:  # noqa: BLE001
            print(f"episode {ep:3d}: FAILED ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()