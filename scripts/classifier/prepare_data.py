import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

THUMB_TIP, INDEX_TIP = 4, 8


def episode_file(folder: str, ep: int) -> str:
    for pattern in (f"camera_episode_{ep:06d}.npz", f"episode_{ep:06d}.npz", f"*episode_{ep:06d}.npz"):
        hits = sorted(glob.glob(os.path.join(folder, pattern)))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"No npz for episode {ep} in {folder}")


def tracked_episodes(dataset: str) -> list[int]:
    eps = []
    for f in glob.glob(os.path.join(dataset, "hand_pose", "*episode_*.npz")):
        eps.append(int(os.path.basename(f).rsplit("_", 1)[1].split(".")[0]))
    return sorted(set(eps))


def find_key(d, *parts: str, required: bool = True):
    """Find a key containing all `parts` (case-insensitive), preferring the shortest match."""
    parts = [p.lower() for p in parts]
    hits = [k for k in d.files if all(p in k.lower() for p in parts)]
    if not hits:
        if required:
            raise KeyError(f"No key with {parts} in {d.files}")
        return None
    return min(hits, key=len)


def get_hand_field(d, hand: str, field: str, required: bool = True):
    if "hand_sides" in d.files:
        sides = [str(x).lower() for x in np.atleast_1d(d["hand_sides"])]
        if hand not in sides or field not in d.files:
            if required:
                raise KeyError(f"No {hand} {field}: hand_sides={sides}, keys={d.files}")
            return None
        i, arr = sides.index(hand), np.asarray(d[field])
        n_frames = len(d["frame_index"]) if "frame_index" in d.files else None
        if arr.ndim >= 2 and arr.shape[1] == len(sides) and (n_frames is None or arr.shape[0] == n_frames):
            return arr[:, i]
        if arr.shape[0] == len(sides):
            return arr[i]
        raise ValueError(f"Cannot find the hand axis in {field} with shape {arr.shape} (hand_sides={sides})")
    if hand in d.files and d[hand].dtype == object:
        sub = d[hand].item()
        if field in sub:
            return np.asarray(sub[field])
        if required:
            raise KeyError(f"'{field}' not in {hand} dict: {list(sub)}")
        return None
    k = find_key(d, hand, field, required=required)
    return None if k is None else d[k]


def load_hand(path: str, hand: str, n_frames: int | None = None):
    d = np.load(path, allow_pickle=True)
    raw = get_hand_field(d, hand, "keypoints_3d", required=False)
    if raw is None:
        if n_frames is None:
            raise KeyError(f"No {hand} keypoints_3d in {path}: {d.files}")
        return np.zeros((n_frames, 21, 3)), np.zeros(n_frames, bool)
    kp = np.asarray(raw, dtype=np.float64)
    kp = kp.reshape(kp.shape[0], -1, 3)[:, -21:, :]  # (T, 21, 3)
    det = get_hand_field(d, hand, "detected", required=False)
    if det is None:
        det = np.isfinite(kp).all(axis=(1, 2)) & (np.abs(kp).sum(axis=(1, 2)) > 0)
    det = np.asarray(det).reshape(len(kp), -1).any(axis=1)
    return kp, det


def load_objects(path: str, n_frames: int, meta_names: list[str] | None):
    d = np.load(path, allow_pickle=True)
    pose_keys = [k for k in d.files if "t_c_o" in k.lower()]
    positions, valids = {}, {}

    if len(pose_keys) > 1:
        for k in pose_keys:
            name = k.lower().replace("t_c_o", "").strip("_/.") or k
            T = np.asarray(d[k], dtype=np.float64).reshape(-1, 4, 4)
            positions[name] = T
            vk = find_key(d, name, "valid", required=False)
            valids[name] = np.asarray(d[vk]).astype(bool).reshape(-1) if vk else np.isfinite(T[:, :3, 3]).all(1)
        return positions, valids

    T = np.asarray(d[pose_keys[0]], dtype=np.float64)
    vk = find_key(d, "valid", required=False)
    v = np.asarray(d[vk]).astype(bool) if vk else None
    if T.ndim == 3:  # single object (T, 4, 4)
        T = T[:, None]
        v = None if v is None else v.reshape(-1, 1)
    elif T.ndim == 4 and T.shape[0] != n_frames and T.shape[1] == n_frames:  # (n_obj, T, 4, 4)
        T = T.transpose(1, 0, 2, 3)
        v = None if v is None else v.T
    n_obj = T.shape[1]
    nk = next((k for k in d.files if k.lower() in ("object_names", "objects", "names", "object_name")), None)
    file_names = [str(x) for x in np.atleast_1d(d[nk])] if nk else None
    if file_names and len(file_names) == n_obj:
        names = file_names
    elif meta_names and len(meta_names) == n_obj:
        names = meta_names
    else:
        names = [f"obj{i}" for i in range(n_obj)]
    for i, name in enumerate(names):
        positions[name] = T[:, i]
        valids[name] = v[:, i] if v is not None else np.isfinite(T[:, i, :3, 3]).all(1)
    return positions, valids


def object_names_from_meta(dataset: str) -> list[str] | None:
    p = os.path.join(dataset, "6d_pose", "meta.json")
    if not os.path.exists(p):
        return None
    meta = json.load(open(p))
    objs = meta.get("objects") if isinstance(meta, dict) else None
    if isinstance(objs, list):
        return [o["name"] if isinstance(o, dict) else str(o) for o in objs]
    if isinstance(objs, dict):
        return list(objs)
    return None


def fill_gaps(x: np.ndarray, valid: np.ndarray, max_gap: int) -> np.ndarray:
    """Interpolate missing rows inside gaps of <= max_gap frames; set all other missing rows to 0."""
    x = x.copy()
    good = valid & np.isfinite(x).all(axis=1)
    if not good.any():
        return np.zeros_like(x)
    idx = np.arange(len(x))
    filled = np.stack([np.interp(idx, idx[good], x[good, c]) for c in range(x.shape[1])], axis=1)
    keep = good.copy()
    g = np.flatnonzero(good)
    for a, b in zip(g[:-1], g[1:]):
        if 1 < b - a <= max_gap + 1:
            keep[a + 1 : b] = True
    return np.where(keep[:, None], filled, 0.0)


def smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < 2:
        return x
    present = x.any(axis=1).astype(float)
    pad = k // 2
    xp = np.pad(x * present[:, None], ((pad, pad), (0, 0)))
    mp = np.pad(present, (pad, pad))
    kernel = np.ones(k)
    w = np.convolve(mp, kernel, mode="valid")
    out = np.stack([np.convolve(xp[:, c], kernel, mode="valid") for c in range(x.shape[1])], axis=1)
    out = np.where(w[:, None] > 0, out / np.maximum(w, 1e-9)[:, None], 0.0)
    out[present == 0] = 0.0
    return out


def episode_features(dataset: str, ep: int, smooth_k: int, stride: int, max_gap: int):
    hand_path = episode_file(os.path.join(dataset, "hand_pose"), ep)
    try:
        ref = load_hand(hand_path, "right")
    except KeyError:
        ref = load_hand(hand_path, "left")
    n = len(ref[0])
    hands = {h: load_hand(hand_path, h, n) for h in ("left", "right")}
    poses, val = load_objects(
        episode_file(os.path.join(dataset, "6d_pose"), ep),
        len(hands["right"][0]),
        object_names_from_meta(dataset),
    )
    T = min([len(k) for k, _ in hands.values()] + [len(p) for p in poses.values()])
    cube_names = sorted(poses)

    cubes = {}
    for n in cube_names:
        P = poses[n][:T]
        raw = np.concatenate([P[:, :3, 3], P[:, :3, 0], P[:, :3, 1]], axis=1)
        cubes[n] = smooth(fill_gaps(raw, val[n][:T], max_gap), smooth_k)

    starts = [cubes[n][np.argmax(val[n][:T]), :3] for n in cube_names if val[n][:T].any()]
    origin = np.mean(starts, axis=0) if starts else np.zeros(3)

    cols, names = [], []
    tracking = {}
    for h in ("left", "right"):
        kp, det = hands[h][0][:T], hands[h][1][:T]
        tracking[f"{h}_hand"] = float(det.mean())
        kp = smooth(fill_gaps(kp.reshape(T, -1), det, max_gap), smooth_k).reshape(T, 21, 3)
        present = kp.any(axis=(1, 2))  # False where the hand is zeroed (long gap)
        wrist = np.where(present[:, None], kp[:, 0] - origin, 0.0)
        hand_rel = (kp[:, 1:] - kp[:, :1]).reshape(T, -1)
        aperture = np.linalg.norm(kp[:, THUMB_TIP] - kp[:, INDEX_TIP], axis=1, keepdims=True)
        grip = (kp[:, THUMB_TIP] + kp[:, INDEX_TIP]) / 2
        cols += [wrist, hand_rel, aperture]
        names += [f"{h}_wrist_{a}" for a in "xyz"]
        names += [f"{h}_j{j}_{a}" for j in range(1, 21) for a in "xyz"]
        names += [f"{h}_grip_aperture"]
        for n in cube_names:
            both = present & cubes[n][:, :3].any(axis=1)
            dist = np.linalg.norm(grip - cubes[n][:, :3], axis=1)
            cols.append(np.where(both, dist, 0.0)[:, None])
            names.append(f"{h}_{n}_dist")
        cols.append(det[:, None].astype(float))
        names.append(f"{h}_valid")

    for n in cube_names:
        c = cubes[n]
        present = c.any(axis=1)
        cols += [np.where(present[:, None], c[:, :3] - origin, 0.0), c[:, 3:], val[n][:T, None].astype(float)]
        names += [f"{n}_{a}" for a in "xyz"] + [f"{n}_rot{i}" for i in range(6)] + [f"{n}_valid"]
        tracking[n] = float(val[n][:T].mean())

    feats = np.concatenate(cols, axis=1)[::stride].astype(np.float32)
    return feats, names, tracking


def canonical_names(cube_names: list[str]) -> list[str]:
    """Feature names in the same order episode_features() produces, for the given cubes."""
    names = []
    for h in ("left", "right"):
        names += [f"{h}_wrist_{a}" for a in "xyz"]
        names += [f"{h}_j{j}_{a}" for j in range(1, 21) for a in "xyz"]
        names += [f"{h}_grip_aperture"] + [f"{h}_{n}_dist" for n in cube_names] + [f"{h}_valid"]
    for n in cube_names:
        names += [f"{n}_{a}" for a in "xyz"] + [f"{n}_rot{i}" for i in range(6)] + [f"{n}_valid"]
    return names



HOLD_DIST = 0.05
HOLD_ON = 0.035
HOLD_OFF = 0.055   # m: it only turns OFF again beyond this distance
GRIP_MAX = 0.08    # m: thumb-index opening must be at most this (fingers around a 4 cm cube, not an open hand)
MIN_EVENT_S = 0.2  # s: on/off blips shorter than this are removed (holding and "cube moving")
LIFT_MIN = 0.02    # m: cube raised at least this much above its start counts as lifted
MOVE_MIN = 0.05    # m/s: cube faster than this counts as moving
FAR = 0.5          # m: distance used when there is no hand / no cube
MOTION_WINDOW_S = 0.5   # s: window over which motion is measured
MOVE_DIST = 0.02
ROT_MIN_DEG = 15.0
HAND_ROT_MIN_DEG = 20.0

ROLE_NAMES = [
    "active_valid", "other_valid",
    "active_aperture", "other_aperture",
    "active_near_dist", "other_near_dist",
    "active_holding", "other_holding", "both_holding",
    "active_n_cubes_near",
    "n_cubes_moving", "n_cubes_lifted", "n_cubes_valid",
    "held_lift", "held_speed", "held_ang_speed",
    "free_ang_speed",
    "active_wrist_speed", "active_hand_ang_speed",
    "active_disp_from_start",
]
SUMMARY_NAMES = [
    "duration_s",
    "max_cubes_near_one_hand", "frac_both_holding", "max_cubes_moving", "max_cubes_lifted",
    "rot_held_lifted_deg", "rot_held_on_table_deg", "rot_free_deg",
    "n_grasps", "frac_active_holding",
    "max_held_lift", "max_held_speed", "max_wrist_speed", "max_hand_ang_speed", "max_disp_from_start",
]


def _hysteresis(dist: np.ndarray, allowed: np.ndarray, on: float, off: float) -> np.ndarray:
    """ON when dist < on (and allowed), stays ON until dist > off or not allowed."""
    out = np.zeros(len(dist), bool)
    state = False
    for t in range(len(dist)):
        if not allowed[t]:
            state = False
        elif state:
            state = dist[t] <= off
        else:
            state = dist[t] < on
        out[t] = state
    return out


def _min_runs(flag: np.ndarray, min_len: int) -> np.ndarray:
    """Remove ON runs shorter than min_len, then fill OFF gaps shorter than min_len between ON runs."""
    f = flag.astype(bool).copy()
    if min_len <= 1 or not f.any():
        return f

    def runs(x, val):
        edges = np.flatnonzero(np.diff(np.r_[False, x == val, False].astype(int)))
        return list(zip(edges[::2], edges[1::2]))

    for a, b in runs(f, True):
        if b - a < min_len:
            f[a:b] = False
    for a, b in runs(f, False):
        if 0 < a and b < len(f) and b - a < min_len:
            f[a:b] = True
    return f


def _rot_from_6d(r6: np.ndarray) -> np.ndarray:
    """(T,6) first two rotation columns -> (T,3,3) proper rotation (Gram-Schmidt)."""
    a, b = r6[:, :3], r6[:, 3:]
    x = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    b = b - (x * b).sum(1, keepdims=True) * x
    y = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    return np.stack([x, y, np.cross(x, y)], axis=2)


def _ang_speed(R: np.ndarray, ok: np.ndarray, dt: float) -> np.ndarray:
    """Rotation angle between consecutive frames, in rad/s; 0 where either frame is not ok."""
    rel = np.einsum("tji,tjk->tik", R[:-1], R[1:])
    ang = np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)) / dt
    out = np.zeros(len(R))
    out[1:] = np.where(ok[1:] & ok[:-1], ang, 0.0)
    return out


def _window_idx(T: int, h: int):
    t = np.arange(T)
    return np.clip(t - h, 0, T - 1), np.clip(t + h, 0, T - 1)


def _windowed_speed(p: np.ndarray, ok: np.ndarray, dt: float, h: int, min_dist: float) -> np.ndarray:
    """Distance moved between t-h and t+h, divided by that time; 0 if below min_dist (jitter)."""
    a, b = _window_idx(len(p), h)
    d = np.linalg.norm(p[b] - p[a], axis=1)
    span = np.maximum(b - a, 1) * dt
    return np.where(ok[a] & ok[b] & (d > min_dist), d / span, 0.0)


def _windowed_ang_speed(R: np.ndarray, ok: np.ndarray, dt: float, h: int, min_deg: float) -> np.ndarray:
    """Rotation angle between t-h and t+h, divided by that time (rad/s); 0 if below min_deg."""
    a, b = _window_idx(len(R), h)
    rel = np.einsum("tji,tjk->tik", R[a], R[b])
    ang = np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1))
    span = np.maximum(b - a, 1) * dt
    return np.where(ok[a] & ok[b] & (ang > np.radians(min_deg)), ang / span, 0.0)


def _speed(p: np.ndarray, ok: np.ndarray, dt: float) -> np.ndarray:
    out = np.zeros(len(p))
    out[1:] = np.where(ok[1:] & ok[:-1], np.linalg.norm(np.diff(p, axis=0), axis=1) / dt, 0.0)
    return out


def _hand_rot(kp: np.ndarray) -> np.ndarray:
    """Hand orientation from wrist (0), index base (5) and pinky base (17): (T,3,3)."""
    x = kp[:, 5] - kp[:, 0]
    z = np.cross(x, kp[:, 17] - kp[:, 0])
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
    return np.stack([x, np.cross(z, x), z], axis=2)


def _table_up(R0s: list[np.ndarray]) -> np.ndarray:
    """Estimate the table's up direction in camera coordinates from resting cubes: one cube axis is
    vertical; take the axis closest to camera 'up' (-y) for each cube and average."""
    cam_up = np.array([0.0, -1.0, 0.0])
    ups = []
    for R in R0s:
        dots = R.T @ cam_up
        i = int(np.argmax(np.abs(dots)))
        ups.append(R[:, i] * np.sign(dots[i]))
    if not ups:
        return cam_up
    u = np.mean(ups, axis=0)
    return u / (np.linalg.norm(u) + 1e-9)


def episode_role_features(dataset: str, ep: int, smooth_k: int, stride: int, max_gap: int, fps: float):
    hand_path = episode_file(os.path.join(dataset, "hand_pose"), ep)
    try:
        ref = load_hand(hand_path, "right")
    except KeyError:
        ref = load_hand(hand_path, "left")
    hands = {h: load_hand(hand_path, h, len(ref[0])) for h in ("left", "right")}
    poses, val = load_objects(
        episode_file(os.path.join(dataset, "6d_pose"), ep), len(ref[0]), object_names_from_meta(dataset)
    )
    T = min([len(k) for k, _ in hands.values()] + [len(p) for p in poses.values()])
    dt = 1.0 / fps

    # Clean cubes: position + rotation, gaps filled / zeroed like the raw features.
    cubes = []
    for n in sorted(poses):
        P = poses[n][:T]
        raw = np.concatenate([P[:, :3, 3], P[:, :3, 0], P[:, :3, 1]], axis=1)
        c = smooth(fill_gaps(raw, val[n][:T], max_gap), smooth_k)
        ok = c.any(axis=1)
        if ok.any():
            cubes.append({"p": c[:, :3], "R": _rot_from_6d(np.where(ok[:, None], c[:, 3:], [1, 0, 0, 0, 1, 0])), "ok": ok})
    up = _table_up([c["R"][np.argmax(c["ok"])] for c in cubes])
    hw = max(1, int(round(MOTION_WINDOW_S * fps / 2)))  # half-window in frames
    min_ev = max(1, int(round(MIN_EVENT_S * fps)))
    for c in cubes:
        start = c["p"][np.argmax(c["ok"])]
        c["lift"] = np.where(c["ok"], (c["p"] - start) @ up, 0.0)
        c["speed"] = _windowed_speed(c["p"], c["ok"], dt, hw, MOVE_DIST)
        c["ang"] = _windowed_ang_speed(c["R"], c["ok"], dt, hw, ROT_MIN_DEG)

    # Clean hands.
    H = {}
    for h in ("left", "right"):
        kp, det = hands[h][0][:T], hands[h][1][:T]
        kp = smooth(fill_gaps(kp.reshape(T, -1), det, max_gap), smooth_k).reshape(T, 21, 3)
        ok = kp.any(axis=(1, 2))
        grip = (kp[:, THUMB_TIP] + kp[:, INDEX_TIP]) / 2
        dists = np.stack([np.where(ok & c["ok"], np.linalg.norm(grip - c["p"], axis=1), FAR) for c in cubes], 1) \
            if cubes else np.full((T, 1), FAR)
        H[h] = {
            "ok": ok, "det": det, "grip": grip, "dists": dists,
            "aperture": np.where(ok, np.linalg.norm(kp[:, THUMB_TIP] - kp[:, INDEX_TIP], axis=1), 0.0),
            "wrist_speed": _windowed_speed(kp[:, 0], ok, dt, hw, 0.0),
            "hand_ang": _windowed_ang_speed(_hand_rot(kp), ok, dt, hw, HAND_ROT_MIN_DEG),
            "near": dists.min(1),
            "nearest": dists.argmin(1),
        }
        aperture_ok = H[h]["ok"] & (H[h]["aperture"] <= GRIP_MAX)
        holding = _hysteresis(H[h]["near"], aperture_ok, HOLD_ON, HOLD_OFF)
        H[h]["holding"] = _min_runs(holding, min_ev)
        # cubes "near" the hand only count while it is holding (several cubes in one hand)
        H[h]["n_near"] = np.where(H[h]["holding"], (dists < HOLD_DIST).sum(1), 0)

    # Active hand = the one that is near a cube in more frames (ties: more detected frames).
    a, o = sorted(("left", "right"), key=lambda h: (H[h]["holding"].sum(), H[h]["ok"].sum()), reverse=True)
    A, O = H[a], H[o]

    for c in cubes:  # remove on/off blips of "moving" as well
        moving = _min_runs(c["speed"] > 0, min_ev)
        c["speed"] = np.where(moving, c["speed"], 0.0)
    n_moving = sum((c["speed"] > 0).astype(int) for c in cubes) if cubes else np.zeros(T)
    n_lifted = sum((c["lift"] > LIFT_MIN).astype(int) for c in cubes) if cubes else np.zeros(T)
    n_valid = sum(c["ok"].astype(int) for c in cubes) if cubes else np.zeros(T)

    held_lift, held_speed, held_ang, free_ang = (np.zeros(T) for _ in range(4))
    for t in range(T):
        held_ids = set()
        for X in (A, O):
            if X["holding"][t]:
                held_ids.add(int(X["nearest"][t]))
        if A["holding"][t]:
            c = cubes[int(A["nearest"][t])]
            held_lift[t], held_speed[t], held_ang[t] = c["lift"][t], c["speed"][t], c["ang"][t]
        free = [cubes[i]["ang"][t] for i in range(len(cubes)) if i not in held_ids]
        free_ang[t] = max(free) if free else 0.0

    first = int(np.argmax(A["ok"])) if A["ok"].any() else 0
    disp = np.where(A["ok"], np.linalg.norm(A["grip"] - A["grip"][first], axis=1), 0.0)

    frame = np.stack([
        A["det"].astype(float), O["det"].astype(float),
        A["aperture"], O["aperture"],
        np.minimum(A["near"], FAR), np.minimum(O["near"], FAR),
        A["holding"].astype(float), O["holding"].astype(float), (A["holding"] & O["holding"]).astype(float),
        A["n_near"].astype(float),
        n_moving, n_lifted, n_valid,
        held_lift, held_speed, held_ang,
        free_ang,
        A["wrist_speed"], A["hand_ang"],
        disp,
    ], axis=1).astype(np.float32)

    holding = A["holding"].astype(int)
    lifted_held = A["holding"] & (held_lift > LIFT_MIN)
    summary = np.array([
        T * dt,
        max(A["n_near"].max(), O["n_near"].max()),
        float((A["holding"] & O["holding"]).mean()),
        float(np.max(n_moving)), float(np.max(n_lifted)),
        np.degrees((held_ang * dt)[lifted_held].sum()),
        np.degrees((held_ang * dt)[A["holding"] & ~lifted_held].sum()),
        np.degrees((free_ang * dt).sum()),
        float((np.diff(holding) == 1).sum()),
        float(A["holding"].mean()),
        float(held_lift.max()), float(held_speed.max()),
        float(A["wrist_speed"].max()), float(A["hand_ang"].max()), float(disp.max()),
    ], dtype=np.float32)

    tracking = {f"{a}_hand(active)": float(A["det"].mean()), f"{o}_hand": float(O["det"].mean()),
                "cubes_seen": len(cubes)}
    return frame[::stride], list(ROLE_NAMES), tracking, summary


# ----------------------------------------------------------------------------- labels
def make_template(dataset: str) -> None:
    path = os.path.join(dataset, "labels.csv")
    if os.path.exists(path):
        sys.exit(f"{path} already exists; not overwriting.")
    eps = tracked_episodes(dataset)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode_index", "feasible", "reason"])
        for ep in eps:
            w.writerow([ep, "", ""])
    print(f"Wrote {path} with {len(eps)} episodes. Fill in feasible = 1 or 0.")


def read_labels(dataset: str, with_meta: bool = False):
    """{episode: label}; with_meta=True also returns {episode: (split, group)} from the optional
    'split' (train/test) and 'group' columns of labels.csv."""
    path = os.path.join(dataset, "labels.csv")
    labels, meta = {}, {}
    with open(path) as f:
        for row in csv.DictReader(f):
            v = (row.get("feasible") or "").strip().lower()
            ep = int(row["episode_index"])
            if v in ("1", "yes", "y", "true"):
                labels[ep] = 1
            elif v in ("0", "no", "n", "false"):
                labels[ep] = 0
            elif v:
                sys.exit(f"{path}: episode {row['episode_index']} has feasible='{v}'; use 1 or 0.")
            else:
                continue
            split = (row.get("split") or "").strip().lower() or "train"
            group = (row.get("group") or "").strip() or f"ep{ep}"
            meta[ep] = (split, f"{dataset}:{group}")
    return (labels, meta) if with_meta else labels


def assign_test(dataset: str, n_test: int, seed: int) -> None:
    """Pick a stratified test set (same yes/no ratio as the whole dataset), keeping episodes that
    share a 'group' together, and write it into the 'split' column of labels.csv."""
    import random

    path = os.path.join(dataset, "labels.csv")
    with open(path) as f:
        reader = csv.DictReader(f)
        fields, rows = list(reader.fieldnames), list(reader)
    if any((r.get("split") or "").strip() for r in rows):
        sys.exit(f"{path} already has a split column with values; delete them first to re-split.")
    labels = read_labels(dataset)
    groups = {}
    for r in rows:
        ep = int(r["episode_index"])
        if ep in labels:
            groups.setdefault((r.get("group") or "").strip() or f"ep{ep}", []).append(ep)
    rng = random.Random(seed)
    test = set()
    share_yes = sum(labels.values()) / len(labels)
    for lab, want in ((1, round(n_test * share_yes)), (0, n_test - round(n_test * share_yes))):
        cand = [g for g, eps in groups.items() if round(np.mean([labels[e] for e in eps])) == lab]
        rng.shuffle(cand)
        got = 0
        for g in cand:
            if got >= want:
                break
            test.update(groups[g])
            got += len(groups[g])
    if "split" not in fields:
        fields.append("split")
    for r in rows:
        ep = int(r["episode_index"])
        r["split"] = ("test" if ep in test else "train") if ep in labels else ""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    ty = sum(labels[e] for e in test)
    print(f"Wrote split to {path}: test = {sorted(test)}  ({ty} yes / {len(test) - ty} no); "
          f"the other {len(labels) - len(test)} episodes are train.")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="+", required=True, help="Dataset folder(s), e.g. _data/classifier_demo_clean")
    ap.add_argument("--make-template", action="store_true", help="Write labels.csv to fill in, then exit.")
    ap.add_argument("--assign-test", type=int, metavar="N",
                    help="Pick N labelled episodes as a fixed, stratified test set (written to labels.csv), then exit.")
    ap.add_argument("--seed", type=int, default=0, help="Random seed for --assign-test.")
    ap.add_argument("--out", default="lstm_data.npz", help="Output file.")
    ap.add_argument("--stride", type=int, default=3, help="Keep every Nth frame (3: 30 fps -> 10 fps).")
    ap.add_argument("--smooth", type=int, default=5, help="Moving-average window in frames (1 = off).")
    ap.add_argument("--max-gap", type=int, default=15, help="Longest gap (frames) to interpolate; longer gaps -> 0.")
    ap.add_argument("--features", default="role", choices=["role", "raw"],
                    help="role: ~20 colour/hand-independent features (default). raw: all joints and cube poses.")
    ap.add_argument("--fps", type=float, default=30.0, help="Recording rate, for speeds.")
    args = ap.parse_args()

    if args.make_template:
        for ds in args.dataset:
            make_template(ds)
        return
    if args.assign_test:
        for ds in args.dataset:
            assign_test(ds, args.assign_test, args.seed)
        return

    seqs, seq_names, ys, eps, dss, summaries, splits, groups = [], [], [], [], [], [], [], []
    for ds in args.dataset:
        labels, meta = read_labels(ds, with_meta=True)
        if not labels:
            sys.exit(f"No labels in {ds}/labels.csv. Run with --make-template and fill it in.")
        for ep in sorted(labels):
            if args.features == "role":
                feats, n, tracking, summ = episode_role_features(ds, ep, args.smooth, args.stride, args.max_gap, args.fps)
                summaries.append(summ)
            else:
                feats, n, tracking = episode_features(ds, ep, args.smooth, args.stride, args.max_gap)
            seqs.append(feats)
            seq_names.append(n)
            ys.append(labels[ep])
            splits.append(meta[ep][0])
            groups.append(meta[ep][1])
            eps.append(ep)
            dss.append(ds)
            info = " ".join(f"{k}={v:.0%}" if isinstance(v, float) else f"{k}={v}" for k, v in tracking.items())
            print(f"{ds} ep {ep:3d}  label={labels[ep]}  frames={len(feats):4d}  {info}")

    # Episodes tracked with different object lists get the same columns: a cube missing from an
    # episode's files is filled with zeros (and its *_valid column is 0), as if it was not there.
    names = max(seq_names, key=len)
    if not all(set(n) <= set(names) for n in seq_names):
        all_cubes = sorted({c[: -len("_valid")] for n in seq_names for c in n if c.endswith("_valid")} - {"left", "right"})
        names = canonical_names(all_cubes)
    missing = {}
    for i, n in enumerate(seq_names):
        if n != names:
            col = {c: j for j, c in enumerate(n)}
            aligned = np.zeros((len(seqs[i]), len(names)), dtype=np.float32)
            for j, c in enumerate(names):
                if c in col:
                    aligned[:, j] = seqs[i][:, col[c]]
            seqs[i] = aligned
            gone = sorted({c[: -len("_valid")] for c in names if c.endswith("_valid")} - {c[: -len("_valid")] for c in n if c.endswith("_valid")})
            missing.setdefault(", ".join(gone), []).append(f"{dss[i]} ep {eps[i]}")
    for cubes, where in missing.items():
        print(f"Not in the tracking files (filled with 0, valid=0): {cubes}  ->  {len(where)} episodes ({where[0]} ...)")

    lengths = np.array([len(s) for s in seqs])
    X = np.zeros((len(seqs), lengths.max(), len(names)), dtype=np.float32)
    for i, s in enumerate(seqs):
        X[i, : len(s)] = s
    y = np.array(ys)

    extra = {}
    if summaries:  # one row of per-episode numbers, for the simple baseline in train.py
        extra = {"summary": np.stack(summaries), "summary_names": np.array(SUMMARY_NAMES)}
    np.savez_compressed(
        args.out, X=X, lengths=lengths, y=y, episode_index=np.array(eps),
        dataset=np.array(dss), feature_names=np.array(names),
        split=np.array(splits), group=np.array(groups), **extra,
    )  # fmt: skip
    n_test = sum(sp == "test" for sp in splits)
    if n_test:
        print(f"Test set (split=test in labels.csv): {n_test} episodes")
    print(f"\nSaved {args.out}: X {X.shape} (episodes, max frames, features), "
          f"{int(y.sum())} feasible / {int((y == 0).sum())} not feasible")
    if min(y.sum(), (y == 0).sum()) == 0:
        print("Warning: only one class present; the classifier needs both yes and no examples.")


if __name__ == "__main__":
    main()