"""scan_scene.py.

Scan the robot's tabletop scene and save it into a human-demo dataset so ``MjReal2SimEnv`` can rebuild it
(port of human2sim2robot ``real_to_sim/``; helpers in ``kinova_lfd/envs/real2sim/scan.py``).
Outputs go to ``<dataset>/scene/``::

    raw/                RealSense scan frames (rgb/, depth/, cam_K.txt)        [capture]
    camera_pose.json    T_B_C of the scan camera (AprilTag)                     [depth, if estimated]
    scene.json          table plane, obstacle boxes, provenance (robot frame)   [depth / mesh]
    scene_points.ply    cropped, robot-free point cloud (robot frame)           [depth / mesh]
    scene_mesh.obj      scene surface mesh (robot frame)                        [depth / mesh]
    transform.txt       T_B_scan of an external scan mesh (ICP)                 [mesh]

Subcommands::

    # 1. record RealSense frames of the scene (arm in its home pose, AprilTag on the base visible)
    python scripts/perception/scan_scene.py capture --dataset _data/human_demo --num-frames 30

    # 2a. build the scene from those frames (camera located from the AprilTag in the frames)
    python scripts/perception/scan_scene.py depth --dataset _data/human_demo --visualize

    # 2b. ...or straight from a recorded demo episode's raw frames and its camera calibration
    python scripts/perception/scan_scene.py depth --dataset _data/human_demo --from-episode 0

    # 2c. ...or from an external LiDAR scan mesh (upstream route: ICP of the robot base into the scan)
    python scripts/perception/scan_scene.py mesh --dataset _data/human_demo --scan-mesh scan.obj \
        --init-xyz 0 0 0 --init-rpy-deg -90 0 0 --crop-size 0.5 0.5 0.3

    # 3. (optional) prepare an object mesh (center, z-up, scale) and register it in objects.yaml
    python scripts/perception/scan_scene.py object --dataset _data/human_demo --name mug \
        --mesh scans/mug.obj --current-up y

The env uses the scan automatically (``--env.use-scene-scan``, ``--env.add-scene-obstacles``,
``--env.add-scene-mesh``).

Written by Will Solow, 2026.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import tyro

from kinova_lfd.envs.real2sim.scan import (
    SCENE_DIR,
    SceneExtractionCfg,
    load_scene_scan,
    process_object_mesh,
    register_scan_mesh,
    save_scene,
    scan_from_depth,
    scan_from_mesh,
    set_object_mesh_path,
)

GEN3_BASE_MESH = (
    Path(__file__).resolve().parents[2] / "kinova_lfd/envs/base/mujoco/assets/kinova_gen3/xmls/assets/base_link.stl"
)


# ==================================================================================================
# Helpers
# ==================================================================================================


def _scene_dir(dataset: Path) -> Path:
    path = dataset / SCENE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _extraction_cfg(
    crop_lo: tuple[float, float, float],
    crop_hi: tuple[float, float, float],
    robot_joint_pos: tuple[float, ...] | None,
    exclude_objects: list[np.ndarray],
) -> SceneExtractionCfg:
    return SceneExtractionCfg(
        crop_lo=list(crop_lo),
        crop_hi=list(crop_hi),
        robot_joint_pos=list(robot_joint_pos) if robot_joint_pos else None,
        exclude_object_poses=[T.tolist() for T in exclude_objects],
    )


def _demo_object_poses(dataset: Path, episode: int | None) -> list[np.ndarray]:
    """First-frame robot-frame poses of the tracked objects of ``episode`` (removed from the scan)."""
    if episode is None:
        return []
    path = dataset / "6d_pose" / f"robot_episode_{episode:06d}.npz"
    if not path.exists():
        print(f"[scan] {path} not found; demo objects are not excluded from the scan.")
        return []
    data = np.load(path)
    poses = data["T_C_O"][:, 0]
    return [T for T, ok in zip(poses, data["valid"][:, 0]) if ok]


def _summary(dataset: Path) -> None:
    scan = load_scene_scan(dataset)
    if scan is None:
        return
    t = scan.table
    print("-" * 72)
    print(f"[scan] saved {dataset / SCENE_DIR}")
    if t is not None:
        print(
            f"[scan] table top z = {t.height:.4f} m, x {t.x_range[0]:.3f}..{t.x_range[1]:.3f}, "
            f"y {t.y_range[0]:.3f}..{t.y_range[1]:.3f}, normal {np.round(t.normal, 3)}"
        )
    for box in scan.obstacles:
        print(f"[scan] {box.name}: center {np.round(box.center, 3)}, half size {np.round(box.half_size, 3)}")
    print("-" * 72)


def _visualize(cloud: dict, scan) -> None:
    import open3d as o3d

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud["points"]))
    if cloud.get("colors") is not None:
        pcd.colors = o3d.utility.Vector3dVector(cloud["colors"])
    geoms = [pcd, o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)]
    t = scan.table
    if t is not None:
        lo = np.array([t.x_range[0], t.y_range[0], t.height - 0.01])
        hi = np.array([t.x_range[1], t.y_range[1], t.height])
        box = o3d.geometry.AxisAlignedBoundingBox(lo, hi)
        box.color = (1.0, 0.5, 0.0)
        geoms.append(box)
    for ob in scan.obstacles:
        R = o3d.geometry.get_rotation_matrix_from_xyz((0.0, 0.0, ob.yaw))
        obb = o3d.geometry.OrientedBoundingBox(np.asarray(ob.center), R, 2 * np.asarray(ob.half_size))
        obb.color = (1.0, 0.0, 0.0)
        geoms.append(obb)
    o3d.visualization.draw_geometries(geoms, window_name="real2sim scene scan (robot base frame)")


def _read_raw(raw_dir: Path, num_frames: int, skip: int = 0) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    from kinova_lfd.data_collection.human_demo.perception.episode_io import RawEpisode

    ep = RawEpisode(raw_dir)
    idx = range(skip, min(len(ep), skip + num_frames))
    return [ep.rgb(i) for i in idx], [ep.depth_m(i) for i in idx], ep.intrinsic_k


# ==================================================================================================
# Subcommands
# ==================================================================================================


def capture(
    dataset: Path,
    num_frames: int = 30,
    warmup_s: float = 2.0,
    interval_s: float = 0.1,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
) -> None:
    """Record RealSense RGB-D frames of the scene into ``<dataset>/scene/raw/``.

    Args:
        dataset: Human-demo dataset root.
        num_frames: Frames to record (fused by a per-pixel median in ``depth``).
        warmup_s: Seconds to let auto-exposure settle before recording.
        interval_s: Seconds between recorded frames.
        width: Stream width.
        height: Stream height.
        fps: Stream rate.
    """
    from kinova_lfd.envs.base.cameras.realsense_camera import RealsenseCamera

    raw = _scene_dir(dataset) / "raw"
    (raw / "rgb").mkdir(parents=True, exist_ok=True)
    (raw / "depth").mkdir(parents=True, exist_ok=True)
    cam = RealsenseCamera(width=width, height=height, fps=fps)
    cam.start()
    try:
        cam.wait_for_frame()
        time.sleep(warmup_s)
        last_ts = None
        for i in range(num_frames):
            frame = cam._get_latest_rgbd_raw()
            while frame is None or frame["timestamp"] == last_ts:
                time.sleep(0.005)
                frame = cam._get_latest_rgbd_raw()
            last_ts = frame["timestamp"]
            rgb = frame["rgb"].transpose(1, 2, 0)
            depth_mm = np.round(frame["depth"].astype(np.float64) * cam.depth_scale * 1000.0).astype(np.uint16)
            cv2.imwrite(str(raw / "rgb" / f"{i:05d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(raw / "depth" / f"{i:05d}.png"), depth_mm)
            if i == 0:
                np.savetxt(raw / "cam_K.txt", frame["intrinsic_k"])
            time.sleep(interval_s)
    finally:
        cam.stop()
    print(f"[scan] recorded {num_frames} frames to {raw}")


def depth(
    dataset: Path,
    from_episode: int | None = None,
    num_frames: int | None = None,
    depth_percentile: float | None = None,
    camera_pose: Path | None = None,
    exclude_demo_objects: int | None = 0,
    crop_lo: tuple[float, float, float] = (-0.3, -0.9, -0.15),
    crop_hi: tuple[float, float, float] = (1.2, 0.9, 0.8),
    robot_joint_pos: tuple[float, float, float, float, float, float, float] | None = None,
    mesh_stride: int = 2,
    visualize: bool = False,
) -> None:
    """Build ``<dataset>/scene/`` from RealSense RGB-D frames and the camera's robot-frame pose.

    Args:
        dataset: Human-demo dataset root.
        from_episode: Use the first frames of this demo episode (``raw/episode_XXXXXX``) and its
            ``camera_pose/episode_XXXXXX.json`` instead of ``scene/raw`` from ``capture``.
        num_frames: Frames fused per pixel (default: 30 for ``scene/raw``, all frames with ``--from-episode``).
        depth_percentile: Per-pixel depth percentile used for fusion (default: 50 = median for ``scene/raw``;
            90 with ``--from-episode`` so the demonstrator's arm, always in front of the table, is dropped).
        camera_pose: JSON with ``T_B_C``; default: the episode calibration, else an AprilTag estimate on the
            scan frames (saved to ``scene/camera_pose.json``).
        exclude_demo_objects: Remove points around the tracked objects' first-frame poses of this episode
            (``None`` keeps them).
        crop_lo: Workspace crop box lower corner (robot base frame, m).
        crop_hi: Workspace crop box upper corner (robot base frame, m).
        robot_joint_pos: Arm joints during the scan (default: home pose); robot points are removed.
        mesh_stride: Pixel stride when meshing the fused depth image.
        visualize: Show the extracted scene in an open3d window.
    """
    if from_episode is not None:
        raw_dir = dataset / "raw" / f"episode_{from_episode:06d}"
        camera_pose = camera_pose or dataset / "camera_pose" / f"episode_{from_episode:06d}.json"
    else:
        raw_dir = dataset / SCENE_DIR / "raw"
    if not raw_dir.exists():
        raise FileNotFoundError(f"{raw_dir} not found; run `scan_scene.py capture` or pass --from-episode.")
    if num_frames is None:
        num_frames = 10_000 if from_episode is not None else 30
    if depth_percentile is None:
        depth_percentile = 90.0 if from_episode is not None else 50.0
    rgbs, depths, K = _read_raw(raw_dir, num_frames)

    if camera_pose is not None and Path(camera_pose).exists():
        with open(camera_pose) as f:
            T_B_C = np.asarray(json.load(f)["T_B_C"], dtype=np.float64)
        print(f"[scan] camera pose from {camera_pose}")
    else:
        from kinova_lfd.data_collection.human_demo.perception.apriltag import AprilTagCfg, AprilTagEstimator
        from kinova_lfd.data_collection.human_demo.perception.episode_io import RawEpisode

        est = AprilTagEstimator(AprilTagCfg(num_frames=min(num_frames, len(depths))))
        T_B_C = est.estimate_camera_pose(RawEpisode(raw_dir))
        with open(_scene_dir(dataset) / "camera_pose.json", "w") as f:
            json.dump({"T_B_C": T_B_C.tolist(), "stats": est.stats}, f, indent=2)
        print(f"[scan] camera pose from AprilTag: {est.stats}")

    cfg = _extraction_cfg(crop_lo, crop_hi, robot_joint_pos, _demo_object_poses(dataset, exclude_demo_objects))
    scan, cloud = scan_from_depth(
        rgbs, depths, K, T_B_C, cfg, mesh_stride=mesh_stride, depth_percentile=depth_percentile
    )
    scan.params.update({"raw_dir": str(raw_dir), "num_frames": len(depths)})
    save_scene(dataset, scan, cloud)
    _summary(dataset)
    if visualize:
        _visualize(cloud, scan)


def mesh(
    dataset: Path,
    scan_mesh: Path,
    transform: Path | None = None,
    base_mesh: Path = GEN3_BASE_MESH,
    base_mesh_scale: float = 1.0,
    init_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    init_rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    crop_size: tuple[float, float, float] | None = (0.5, 0.5, 0.3),
    icp_threshold: float = 0.02,
    exclude_demo_objects: int | None = 0,
    crop_lo: tuple[float, float, float] = (-0.3, -0.9, -0.15),
    crop_hi: tuple[float, float, float] = (1.2, 0.9, 0.8),
    robot_joint_pos: tuple[float, float, float, float, float, float, float] | None = None,
    visualize: bool = False,
) -> None:
    """Build ``<dataset>/scene/`` from an external scan mesh registered to the robot base with ICP.

    Args:
        dataset: Human-demo dataset root.
        scan_mesh: Scene scan (.obj / .ply / .stl), e.g. from a LiDAR scanning app, containing the robot base.
        transform: Existing 4x4 ``T_B_scan`` (txt) to skip ICP.
        base_mesh: Robot base mesh registered into the scan.
        base_mesh_scale: Scale converting ``base_mesh`` to meters.
        init_xyz: Initial guess of the robot base position in scan coordinates.
        init_rpy_deg: Initial guess of the robot base orientation in scan coordinates (xyz Euler, deg).
        crop_size: Size of the box around the initial base pose that the ICP target is cropped to (None: no crop).
        icp_threshold: ICP correspondence distance (m).
        exclude_demo_objects: Remove points around the tracked objects of this episode (``None`` keeps them).
        crop_lo: Workspace crop box lower corner (robot base frame, m).
        crop_hi: Workspace crop box upper corner (robot base frame, m).
        robot_joint_pos: Arm joints in the scan (default: home pose); robot points are removed.
        visualize: Show the extracted scene in an open3d window.
    """
    from scipy.spatial.transform import Rotation

    scene_dir = _scene_dir(dataset)
    if transform is not None:
        T_B_scan = np.loadtxt(transform).reshape(4, 4)
        print(f"[scan] T_B_scan from {transform}")
    else:
        T_init = np.eye(4)
        T_init[:3, :3] = Rotation.from_euler("xyz", init_rpy_deg, degrees=True).as_matrix()
        T_init[:3, 3] = init_xyz
        T_scan_B, fitness, rmse = register_scan_mesh(
            scan_mesh,
            base_mesh,
            T_init,
            crop_size=np.asarray(crop_size) if crop_size else None,
            threshold=icp_threshold,
            base_mesh_scale=base_mesh_scale,
        )
        print(f"[scan] ICP fitness {fitness:.3f}, inlier RMSE {rmse * 1000:.1f} mm")
        if fitness < 0.3:
            print("[scan] WARNING: low ICP fitness; tune --init-xyz / --init-rpy-deg / --crop-size.")
        T_B_scan = np.linalg.inv(T_scan_B)
    np.savetxt(scene_dir / "transform.txt", T_B_scan)

    cfg = _extraction_cfg(crop_lo, crop_hi, robot_joint_pos, _demo_object_poses(dataset, exclude_demo_objects))
    scan, cloud = scan_from_mesh(scan_mesh, T_B_scan, cfg)
    save_scene(dataset, scan, cloud)
    _summary(dataset)
    if visualize:
        _visualize(cloud, scan)


def object_mesh(
    dataset: Path,
    name: str,
    mesh: Path,
    center_origin: bool = True,
    current_up: str | None = None,
    new_up: str = "z",
    scale: float = 1.0,
) -> None:
    """Center / re-orient / scale an object mesh into ``<dataset>/meshes/`` and set it in ``objects.yaml``.

    Args:
        dataset: Human-demo dataset root.
        name: Object name in ``objects.yaml`` (created if missing).
        mesh: Input mesh (.obj / .ply / .stl).
        center_origin: Move the bounding-box center to the origin.
        current_up: Current up axis (``x``, ``y``, ``z``, ``neg_x``, ...); None keeps the orientation.
        new_up: Up axis after re-orientation.
        scale: Scale factor (e.g. 0.001 for millimeter meshes).
    """
    out = dataset / "meshes" / f"{name}{mesh.suffix.lower()}"
    info = process_object_mesh(mesh, out, center_origin, current_up, new_up, scale)
    try:
        rel = str(out.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        rel = str(out.resolve())
    set_object_mesh_path(dataset / "objects.yaml", name, rel)
    print(f"[scan] wrote {out} (extents {np.round(info['extents'], 4)} m, watertight {info['watertight']})")
    print(f"[scan] objects.yaml: {name}.mesh_path = {rel}")


if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict({"capture": capture, "depth": depth, "mesh": mesh, "object": object_mesh})
