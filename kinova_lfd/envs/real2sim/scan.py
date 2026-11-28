"""Scene scanning helpers: turn an RGB-D scan (or an external scan mesh) into a simulation scene.

Port of human2sim2robot ``real_to_sim/`` adapted to this rig:

* upstream scans the scene with a LiDAR app, registers the robot base into the scan with ICP
  (``icp_registration/run.py``) and moves the scan into the robot frame (``process_scene.py``);
* here the RealSense camera is already calibrated in the robot base frame (AprilTag ``T_B_C``), so depth
  frames are back-projected directly into the robot frame. The upstream ICP route is kept for external
  scan meshes (:func:`register_scan_mesh`), and ``process_obj.py`` is mirrored by
  :func:`process_object_mesh`.

The result lives in ``<dataset>/scene/`` and is read by the env through :func:`load_scene_scan`::

    scene.json          table plane, obstacle boxes, provenance, T_B_C   (robot base frame, meters)
    scene_points.ply    cropped, robot-free point cloud                  (robot base frame)
    scene_mesh.obj      scene surface mesh                               (robot base frame)
    raw/                scan frames in RawEpisode layout (rgb/, depth/, cam_K.txt), when captured

Heavy dependencies (open3d, trimesh, cv2, scipy) are imported lazily so the env can load ``scene.json``
without them.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SCENE_DIR = "scene"
SCENE_JSON = "scene.json"
SCENE_POINTS = "scene_points.ply"
SCENE_MESH = "scene_mesh.obj"


# ==================================================================================================
# Scene description (what the env consumes)
# ==================================================================================================


@dataclass
class TablePlane:
    height: float
    """Table top height in the robot base frame (m)."""
    x_range: list[float]
    y_range: list[float]
    normal: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    num_inliers: int = 0


@dataclass
class ObstacleBox:
    name: str
    center: list[float]
    half_size: list[float]
    yaw: float = 0.0
    """Rotation about the robot base z axis (rad)."""


@dataclass
class SceneScan:
    table: TablePlane | None
    obstacles: list[ObstacleBox] = field(default_factory=list)
    source: str = "depth"
    """``"depth"`` (RealSense frames + T_B_C) or ``"mesh"`` (external scan + ICP)."""
    T_B_C: list[list[float]] | None = None
    mesh: str | None = SCENE_MESH
    points: str | None = SCENE_POINTS
    params: dict = field(default_factory=dict)
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    root: Path | None = None
    """Scene directory (set on load, not serialized)."""

    @property
    def mesh_path(self) -> Path | None:
        if self.mesh is None or self.root is None:
            return None
        path = self.root / self.mesh
        return path if path.exists() else None

    def save(self, dataset_root: str | Path) -> Path:
        scene_dir = Path(dataset_root) / SCENE_DIR
        scene_dir.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data.pop("root")
        data["frame"] = "robot base (meters)"
        path = scene_dir / SCENE_JSON
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path


def load_scene_scan(dataset_root: str | Path) -> SceneScan | None:
    """Read ``<dataset_root>/scene/scene.json``; ``None`` if the dataset has no scan."""
    path = Path(dataset_root) / SCENE_DIR / SCENE_JSON
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    data.pop("frame", None)
    table = TablePlane(**data.pop("table")) if data.get("table") else None
    data.pop("table", None)
    obstacles = [ObstacleBox(**o) for o in data.pop("obstacles", [])]
    return SceneScan(table=table, obstacles=obstacles, root=path.parent, **data)


# ==================================================================================================
# Geometry helpers
# ==================================================================================================


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ T[:3, :3].T + T[:3, 3]


def fuse_depth(depths: np.ndarray, min_valid_frac: float = 0.5, percentile: float = 50.0) -> np.ndarray:
    """Per-pixel percentile over valid (non-zero) depth across frames; 0 where too few frames are valid.

    50 (median) suppresses sensor noise in a static scan. A high percentile keeps the *farthest* consistent
    surface, which removes transient foreground such as a demonstrator's arm (it is always in front of the
    table) as long as it covers a pixel in fewer than ``100 - percentile`` % of the frames.
    """
    import warnings

    stack = np.where(depths > 0, depths, np.nan).astype(np.float32)
    valid_frac = np.isfinite(stack).mean(axis=0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # All-NaN pixels are handled below.
        fused = np.nanpercentile(stack, percentile, axis=0)
    fused[(valid_frac < min_valid_frac) | ~np.isfinite(fused)] = 0.0
    return fused


def backproject(depth_m: np.ndarray, K: np.ndarray, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Depth image -> camera-frame points ``(N, 3)`` and their ``(N, 2)`` pixel ``(v, u)`` indices."""
    h, w = depth_m.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = depth_m[v, u]
    keep = z > 0
    v, u, z = v[keep], u[keep], z[keep]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=-1), np.stack([v, u], axis=-1)


def depth_to_mesh(
    depth_m: np.ndarray, K: np.ndarray, T_B_C: np.ndarray, stride: int = 2, max_edge: float = 0.03
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate an organized depth image into a robot-frame mesh (skips depth discontinuities)."""
    sub = depth_m[::stride, ::stride]
    h, w = sub.shape
    v, u = np.mgrid[0:h, 0:w]
    z = sub
    x = (u * stride - K[0, 2]) * z / K[0, 0]
    y = (v * stride - K[1, 2]) * z / K[1, 1]
    pts = transform_points(T_B_C, np.stack([x, y, z], axis=-1).reshape(-1, 3))
    valid = (z > 0).reshape(-1)
    idx = np.arange(h * w).reshape(h, w)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])

    def edge_ok(f: np.ndarray) -> np.ndarray:
        p = pts[f]
        edges = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=-1).max(axis=1)
        return valid[f].all(axis=1) & (edges < max_edge)

    faces = faces[edge_ok(faces)]
    used = np.unique(faces)
    remap = -np.ones(len(pts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return pts[used], remap[faces]


def write_obj(path: str | Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write("# real2sim scene mesh (robot base frame, meters)\n")
        np.savetxt(f, vertices, fmt="v %.5f %.5f %.5f")
        np.savetxt(f, faces + 1, fmt="f %d %d %d")


def write_ply(path: str | Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    import open3d as o3d

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1).astype(np.float64))
    o3d.io.write_point_cloud(str(path), pcd)


def crop_to_box(points: np.ndarray, lo: list[float], hi: list[float]) -> np.ndarray:
    return np.all((points >= np.asarray(lo)) & (points <= np.asarray(hi)), axis=1)


def robot_surface_points(joint_pos: np.ndarray | None = None, samples_per_geom: int = 3000) -> np.ndarray:
    """Area-weighted surface samples of the Gen3 (+ gripper) geoms at ``joint_pos`` (default: home pose)."""
    import mujoco

    from .ik import Gen3Ik

    ik = Gen3Ik()
    q = ik.home_q if joint_pos is None else np.asarray(joint_pos, dtype=float)
    model, data = ik.model, ik.data
    data.qpos[:] = 0.0
    data.qpos[ik.qpos_adr] = q
    mujoco.mj_kinematics(model, data)
    rng = np.random.default_rng(0)
    pts = []
    for g in range(model.ngeom):
        R = data.geom_xmat[g].reshape(3, 3)
        p = data.geom_xpos[g]
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            m = model.geom_dataid[g]
            verts = model.mesh_vert[model.mesh_vertadr[m] : model.mesh_vertadr[m] + model.mesh_vertnum[m]]
            faces = model.mesh_face[model.mesh_faceadr[m] : model.mesh_faceadr[m] + model.mesh_facenum[m]]
            tri = verts[faces]  # (F, 3, 3)
            area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            pick = rng.choice(len(tri), samples_per_geom, p=area / area.sum())
            u, v = rng.random((2, samples_per_geom, 1))
            flip = (u + v) > 1.0
            u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
            t = tri[pick]
            local = t[:, 0] + u * (t[:, 1] - t[:, 0]) + v * (t[:, 2] - t[:, 0])
        else:
            # Primitive: fill its bounding sphere (conservative).
            r = model.geom_rbound[g]
            local = rng.uniform(-r, r, size=(samples_per_geom // 4, 3))
        pts.append(local @ R.T + p)
    return np.concatenate(pts)


def remove_near(points: np.ndarray, reference: np.ndarray, radius: float) -> np.ndarray:
    """Mask of ``points`` farther than ``radius`` from every ``reference`` point."""
    if len(reference) == 0 or len(points) == 0:
        return np.ones(len(points), dtype=bool)
    from scipy.spatial import cKDTree

    dist, _ = cKDTree(reference).query(points, k=1, distance_upper_bound=radius)
    return ~np.isfinite(dist)


def fit_table_plane(
    points: np.ndarray,
    distance_threshold: float = 0.008,
    min_normal_z: float = 0.95,
    max_planes: int = 8,
    extent_percentile: float = 1.0,
    min_relative_inliers: float = 0.3,
) -> tuple[TablePlane, np.ndarray]:
    """RANSAC the table: the highest near-horizontal plane with at least ``min_relative_inliers`` of the
    largest horizontal plane's inliers (rejects the floor or a table underside below it, and small box tops
    above it). Returns the plane and its inlier mask."""
    import open3d as o3d

    remaining = np.arange(len(points))
    candidates = []  # (inlier indices, normal)
    for _ in range(max_planes):
        if len(remaining) < 100:
            break
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[remaining]))
        (a, b, c, _d), inliers = pcd.segment_plane(distance_threshold, ransac_n=3, num_iterations=2000)
        normal = np.array([a, b, c]) / np.linalg.norm([a, b, c])
        if normal[2] < 0:
            normal = -normal
        idx = remaining[np.asarray(inliers)]
        if normal[2] >= min_normal_z:
            candidates.append((idx, normal))
        remaining = np.setdiff1d(remaining, idx)
    if not candidates:
        raise RuntimeError("No near-horizontal table plane found in the scan; check the crop box and T_B_C.")
    largest = max(len(idx) for idx, _ in candidates)
    big = [(idx, n) for idx, n in candidates if len(idx) >= min_relative_inliers * largest]
    idx, normal = max(big, key=lambda c: float(np.median(points[c[0], 2])))
    mask = np.zeros(len(points), dtype=bool)
    mask[idx] = True
    inl = points[idx]
    p_lo, p_hi = extent_percentile, 100.0 - extent_percentile
    plane = TablePlane(
        height=float(np.median(inl[:, 2])),
        x_range=[float(np.percentile(inl[:, 0], p_lo)), float(np.percentile(inl[:, 0], p_hi))],
        y_range=[float(np.percentile(inl[:, 1], p_lo)), float(np.percentile(inl[:, 1], p_hi))],
        normal=normal.tolist(),
        num_inliers=int(len(idx)),
    )
    return plane, mask


def cluster_obstacles(
    points: np.ndarray,
    table: TablePlane,
    min_height: float = 0.015,
    eps: float = 0.02,
    min_points: int = 60,
    min_size: float = 0.02,
) -> list[ObstacleBox]:
    """DBSCAN the points standing on the table into yaw-aligned boxes resting on the table top."""
    import cv2
    import open3d as o3d

    above = points[(points[:, 2] > table.height + min_height)]
    if len(above) < min_points:
        return []
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(above))
    labels = np.asarray(pcd.cluster_dbscan(eps=eps, min_points=min_points))
    boxes = []
    for k in range(labels.max() + 1 if len(labels) else 0):
        cluster = above[labels == k]
        (cx, cy), (sx, sy), angle = cv2.minAreaRect(cluster[:, :2].astype(np.float32))
        top = float(np.percentile(cluster[:, 2], 98))
        height = top - table.height
        if max(sx, sy) < min_size or height < min_height:
            continue
        boxes.append(
            ObstacleBox(
                name=f"obstacle_{len(boxes)}",
                center=[float(cx), float(cy), table.height + 0.5 * height],
                half_size=[0.5 * float(sx), 0.5 * float(sy), 0.5 * height],
                yaw=float(np.deg2rad(angle)),
            )
        )
    return boxes


# ==================================================================================================
# Pipelines
# ==================================================================================================


@dataclass
class SceneExtractionCfg:
    """Workspace crop and filtering parameters (robot base frame)."""

    crop_lo: list[float] = field(default_factory=lambda: [-0.3, -0.9, -0.15])
    crop_hi: list[float] = field(default_factory=lambda: [1.2, 0.9, 0.8])
    robot_joint_pos: list[float] | None = None
    """Arm configuration during the scan (default: the Gen3 home pose); robot points are removed."""
    robot_clearance: float = 0.03
    exclude_object_poses: list[list[list[float]]] = field(default_factory=list)
    """4x4 poses of demo objects (robot frame) whose surroundings are removed from the scan."""
    object_clearance: float = 0.06
    plane_threshold: float = 0.008
    obstacle_min_height: float = 0.015
    obstacle_eps: float = 0.02
    obstacle_min_points: int = 60
    voxel_size: float = 0.004


def extract_scene(points: np.ndarray, colors: np.ndarray | None, cfg: SceneExtractionCfg) -> tuple[SceneScan, dict]:
    """Crop, remove robot/objects, fit the table and cluster obstacles. Returns the scan + cleaned cloud."""
    import open3d as o3d

    keep = crop_to_box(points, cfg.crop_lo, cfg.crop_hi)
    points, colors = points[keep], (colors[keep] if colors is not None else None)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(colors)
    if cfg.voxel_size > 0:
        pcd = pcd.voxel_down_sample(cfg.voxel_size)
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors) if pcd.has_colors() else None

    keep = remove_near(points, robot_surface_points(cfg.robot_joint_pos), cfg.robot_clearance)
    for T in cfg.exclude_object_poses:
        keep &= np.linalg.norm(points - np.asarray(T)[:3, 3], axis=1) > cfg.object_clearance
    points, colors = points[keep], (colors[keep] if colors is not None else None)

    table, _ = fit_table_plane(points, cfg.plane_threshold)
    obstacles = cluster_obstacles(points, table, cfg.obstacle_min_height, cfg.obstacle_eps, cfg.obstacle_min_points)
    scan = SceneScan(table=table, obstacles=obstacles, params=asdict(cfg))
    return scan, {"points": points, "colors": colors}


def scan_from_depth(
    rgbs: list[np.ndarray],
    depths_m: list[np.ndarray],
    K: np.ndarray,
    T_B_C: np.ndarray,
    cfg: SceneExtractionCfg,
    mesh_stride: int = 2,
    depth_percentile: float = 50.0,
) -> tuple[SceneScan, dict]:
    """Fuse RealSense frames (per-pixel depth percentile), move them to the robot frame and extract the scene."""
    depth = fuse_depth(np.stack(depths_m), percentile=depth_percentile)
    cam_pts, pix = backproject(depth, K)
    colors = rgbs[0][pix[:, 0], pix[:, 1]].astype(np.float64) / 255.0 if rgbs else None
    points = transform_points(T_B_C, cam_pts)
    scan, cloud = extract_scene(points, colors, cfg)
    scan.source = "depth"
    scan.T_B_C = np.asarray(T_B_C).tolist()
    scan.params["depth_percentile"] = depth_percentile

    verts, faces = depth_to_mesh(depth, K, T_B_C, stride=mesh_stride)
    in_box = crop_to_box(verts, cfg.crop_lo, cfg.crop_hi)
    keep_v = in_box & remove_near(verts, robot_surface_points(cfg.robot_joint_pos), cfg.robot_clearance)
    faces = faces[keep_v[faces].all(axis=1)]
    used = np.unique(faces)
    remap = -np.ones(len(verts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    cloud["mesh"] = (verts[used], remap[faces])
    return scan, cloud


def register_scan_mesh(
    scan_mesh_path: str | Path,
    robot_base_mesh_path: str | Path,
    T_init: np.ndarray,
    crop_center: np.ndarray | None = None,
    crop_size: np.ndarray | None = None,
    threshold: float = 0.02,
    num_points: int = 20_000,
    max_iterations: int = 200,
    base_mesh_scale: float = 1.0,
    restart_offsets: tuple[float, ...] = (-0.06, -0.03, 0.0, 0.03, 0.06),
    fine_threshold: float = 0.005,
) -> tuple[np.ndarray, float, float]:
    """Upstream ICP: pose of the robot base mesh inside the scan (``T_scan_B``), fitness and RMSE.

    ``T_init`` is the initial guess of the robot base in scan coordinates; ``crop_size`` (scan frame) restricts
    the target to a box around ``crop_center`` (default: the base mesh center placed at ``T_init``).
    ``base_mesh_scale`` converts the robot base mesh to meters (the Gen3 ``base_link.stl`` is already in
    meters).

    Robot bases are nearly cylindrical, so single-threshold point-to-point ICP (upstream) can settle with the
    base slid along its axis. Registration therefore runs coarse-to-fine (``threshold`` down to
    ``fine_threshold``) from several starts offset along each base axis by ``restart_offsets`` and keeps the
    result with the best fine-scale fitness (then RMSE).
    """
    import open3d as o3d

    base_mesh = o3d.io.read_triangle_mesh(str(robot_base_mesh_path))
    base_mesh.scale(base_mesh_scale, center=np.zeros(3))
    source = base_mesh.sample_points_poisson_disk(num_points)
    scan_path = Path(scan_mesh_path)
    if scan_path.suffix.lower() == ".ply" and not o3d.io.read_triangle_mesh(str(scan_path)).has_triangles():
        target = o3d.io.read_point_cloud(str(scan_path))
    else:
        target = o3d.io.read_triangle_mesh(str(scan_path)).sample_points_poisson_disk(num_points * 5)
    if crop_size is not None:
        if crop_center is None:
            # Center the crop on the base mesh itself (its origin is usually at the bottom of the base, so a box
            # around the origin would cut off the top cap).
            crop_center = T_init[:3, :3] @ np.asarray(source.get_center()) + T_init[:3, 3]
        box = o3d.geometry.AxisAlignedBoundingBox(crop_center - crop_size / 2, crop_center + crop_size / 2)
        target = target.crop(box)
    if len(target.points) == 0:
        raise RuntimeError("ICP target is empty after cropping; check --init-xyz and --crop-size.")

    p2p = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iterations)
    schedule = [t for t in (2.5 * threshold, threshold, 0.5 * threshold, fine_threshold) if t >= fine_threshold]
    best = (-1.0, np.inf, T_init)
    for axis in range(3):
        for offset in restart_offsets:
            if axis > 0 and offset == 0.0:
                continue  # The zero offset is the same start for every axis.
            T = T_init.copy()
            T[:3, 3] += T_init[:3, axis] * offset  # Offset along the base's own axis.
            for th in schedule:
                result = o3d.pipelines.registration.registration_icp(source, target, th, T, p2p, criteria)
                T = np.asarray(result.transformation)
            ev = o3d.pipelines.registration.evaluate_registration(source, target, fine_threshold, T)
            if (ev.fitness, -ev.inlier_rmse) > (best[0], -best[1]):
                best = (float(ev.fitness), float(ev.inlier_rmse), T)
    return best[2], best[0], best[1]


def scan_from_mesh(
    scan_mesh_path: str | Path, T_B_scan: np.ndarray, cfg: SceneExtractionCfg, num_points: int = 200_000
) -> tuple[SceneScan, dict]:
    """Move an external scan mesh into the robot frame (``T_B_scan``) and extract the scene."""
    import trimesh

    mesh = trimesh.load(str(scan_mesh_path), force="mesh")
    mesh.apply_transform(T_B_scan)
    points, face_idx = trimesh.sample.sample_surface(mesh, num_points)
    colors = None
    if hasattr(mesh.visual, "vertex_colors") and len(mesh.visual.vertex_colors) == len(mesh.vertices):
        colors = mesh.visual.vertex_colors[mesh.faces[face_idx, 0], :3].astype(np.float64) / 255.0
    scan, cloud = extract_scene(np.asarray(points), colors, cfg)
    scan.source = "mesh"
    scan.params["scan_mesh"] = str(scan_mesh_path)
    scan.params["T_B_scan"] = np.asarray(T_B_scan).tolist()
    verts, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    faces = faces[crop_to_box(verts, cfg.crop_lo, cfg.crop_hi)[faces].all(axis=1)]
    used = np.unique(faces)
    remap = -np.ones(len(verts), dtype=np.int64)
    remap[used] = np.arange(len(used))
    cloud["mesh"] = (verts[used], remap[faces])
    return scan, cloud


def save_scene(dataset_root: str | Path, scan: SceneScan, cloud: dict, max_mesh_faces: int = 60_000) -> Path:
    """Write ``scene.json``, ``scene_points.ply`` and ``scene_mesh.obj`` into ``<dataset_root>/scene/``."""
    scene_dir = Path(dataset_root) / SCENE_DIR
    scene_dir.mkdir(parents=True, exist_ok=True)
    write_ply(scene_dir / SCENE_POINTS, cloud["points"], cloud.get("colors"))
    if "mesh" in cloud:
        verts, faces = cloud["mesh"]
        if len(faces) > max_mesh_faces:
            import open3d as o3d

            m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(faces))
            m = m.simplify_quadric_decimation(max_mesh_faces)
            verts, faces = np.asarray(m.vertices), np.asarray(m.triangles)
        write_obj(scene_dir / SCENE_MESH, verts, faces)
    else:
        scan.mesh = None
    return scan.save(dataset_root)


# ==================================================================================================
# Object meshes (upstream process_obj.py)
# ==================================================================================================

_UP = {
    "x": [1, 0, 0],
    "y": [0, 1, 0],
    "z": [0, 0, 1],
    "neg_x": [-1, 0, 0],
    "neg_y": [0, -1, 0],
    "neg_z": [0, 0, -1],
}


def process_object_mesh(
    mesh_path: str | Path,
    output_path: str | Path,
    center_origin: bool = True,
    current_up: str | None = None,
    new_up: str = "z",
    scale: float = 1.0,
) -> dict:
    """Center (bounding-box center), re-orient and scale an object mesh; write it to ``output_path``."""
    import trimesh

    mesh = trimesh.load(str(mesh_path), force="mesh")
    if scale != 1.0:
        mesh.apply_scale(scale)
    if center_origin:
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
    if current_up is not None:
        mesh.apply_transform(trimesh.geometry.align_vectors(_UP[current_up], _UP[new_up]))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path))
    return {"extents": mesh.extents.tolist(), "watertight": bool(mesh.is_watertight), "faces": len(mesh.faces)}


def set_object_mesh_path(objects_yaml: str | Path, name: str, mesh_path: str) -> None:
    """Point ``name`` in ``objects.yaml`` at ``mesh_path`` (drops ``box_size_m``; keeps comments above)."""
    import yaml

    path = Path(objects_yaml)
    text = path.read_text()
    header = "".join(line + "\n" for line in text.splitlines() if line.startswith("#"))
    data = yaml.safe_load(text) or {}
    objects = data.setdefault("objects", [])
    entry = next((o for o in objects if o.get("name") == name), None)
    if entry is None:
        entry = {"name": name, "prompt": name.replace("_", " ")}
        objects.append(entry)
    entry.pop("box_size_m", None)
    entry["mesh_path"] = mesh_path
    path.write_text(header + yaml.safe_dump(data, sort_keys=False))
