"""MjSpec builders for the real2sim scene: demo objects, the goal ghost, the table and the camera.

Fixed-base specs (no freejoint) are wrapped as mocap bodies by mjlab, so the goal ghost can be moved every
step with ``Entity.write_mocap_pose_to_sim`` (the analogue of human2sim2robot's goal-object actor).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from mjlab.sensor import CameraSensorCfg

from kinova_lfd.baselines.real2sim.demo import MESH_SUFFIXES_NATIVE, SceneObject, mat_to_quat


def _add_object_geom(spec: mujoco.MjSpec, body: mujoco.MjsBody, obj: SceneObject, prefix: str) -> mujoco.MjsGeom:
    """Add the object's mesh (or box) geom to ``body``. The geom frame equals the object/mesh frame."""
    if obj.box_size is not None:
        return body.add_geom(name=f"{prefix}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=tuple(obj.box_size / 2.0))
    mesh_name = f"{prefix}_mesh"
    if obj.mesh_path.suffix.lower() in MESH_SUFFIXES_NATIVE:
        asset_key = f"{prefix}_{obj.mesh_path.name}"
        spec.assets = {**spec.assets, asset_key: obj.mesh_path.read_bytes()}
        spec.add_mesh(name=mesh_name, file=asset_key)
    else:
        import trimesh  # Optional dependency, only for formats MuJoCo cannot read.

        tm = trimesh.load(str(obj.mesh_path), force="mesh")
        spec.add_mesh(
            name=mesh_name,
            uservert=np.asarray(tm.vertices, dtype=np.float32).reshape(-1).tolist(),
            userface=np.asarray(tm.faces, dtype=np.int32).reshape(-1).tolist(),
        )
    # No geom offset: MuJoCo re-centers meshes at their COM and compensates via the compiled geom pose,
    # so the body frame stays the mesh-file frame (the frame FoundationPose reports poses in).
    return body.add_geom(name=f"{prefix}_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name)


def object_spec(obj: SceneObject, mass: float, friction: float, condim: int = 4) -> mujoco.MjSpec:
    """A free-floating, collidable demo object."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name=obj.name)
    body.add_freejoint(name=f"{obj.name}_joint")
    geom = _add_object_geom(spec, body, obj, obj.name)
    geom.mass = mass
    geom.rgba = obj.rgba
    geom.friction = (friction, 0.005, 0.0001)
    geom.condim = condim
    geom.solref = (0.005, 1.0)
    geom.solimp = (0.99, 0.9999, 0.001, 0.5, 2)
    return spec


def ghost_spec(obj: SceneObject, name: str = "goal", alpha: float = 0.35) -> mujoco.MjSpec:
    """A non-colliding, translucent copy of ``obj`` used to visualize the goal pose (mocap)."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name=name)
    geom = _add_object_geom(spec, body, obj, name)
    geom.rgba = (*obj.rgba[:3], alpha)
    geom.contype = 0
    geom.conaffinity = 0
    geom.group = 2
    return spec


def table_spec(
    height: float,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    thickness: float = 0.05,
    friction: float = 0.5,
) -> mujoco.MjSpec:
    """A static box whose top surface is at ``height`` (robot base frame)."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="table")
    body.add_geom(
        name="table_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.5 * (x_range[1] - x_range[0]), 0.5 * (y_range[1] - y_range[0]), 0.5 * thickness),
        pos=(0.5 * (x_range[0] + x_range[1]), 0.5 * (y_range[0] + y_range[1]), height - 0.5 * thickness),
        rgba=(0.55, 0.45, 0.35, 1.0),
        friction=(friction, 0.005, 0.0001),
    )
    return spec


def obstacles_spec(boxes: list, friction: float = 0.5) -> mujoco.MjSpec:
    """Static boxes for obstacles found in the scene scan (``scan.ObstacleBox``)."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="scene_obstacles")
    for box in boxes:
        c, s = math.cos(box.yaw / 2.0), math.sin(box.yaw / 2.0)
        body.add_geom(
            name=box.name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=tuple(box.half_size),
            pos=tuple(box.center),
            quat=(c, 0.0, 0.0, s),
            rgba=(0.45, 0.5, 0.55, 1.0),
            friction=(friction, 0.005, 0.0001),
        )
    return spec


def scene_mesh_spec(mesh_path, rgba: tuple[float, float, float, float] = (0.7, 0.7, 0.7, 0.5)) -> mujoco.MjSpec:
    """The scanned scene surface as a visual-only (non-colliding) mesh in the robot base frame."""
    spec = mujoco.MjSpec()
    spec.assets = {"scene_mesh.obj": mesh_path.read_bytes()}
    mesh = spec.add_mesh(name="scene_mesh", file="scene_mesh.obj")
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL  # Open surface: no enclosed volume.
    body = spec.worldbody.add_body(name="scene_scan")
    body.add_geom(
        name="scene_mesh_geom",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="scene_mesh",
        rgba=rgba,
        contype=0,
        conaffinity=0,
        group=1,
    )
    return spec


def camera_cfg_from_extrinsics(
    T_B_C: np.ndarray,
    intrinsic_k: np.ndarray | None,
    width: int = 640,
    height: int = 480,
    name: str = "tabletop_camera",
) -> CameraSensorCfg:
    """Place a MuJoCo camera at the real camera's calibrated pose.

    ``T_B_C`` is the optical frame (z forward, y down); MuJoCo cameras look along -z with y up, so the
    rotation is flipped about the camera x axis.
    """
    rot = T_B_C[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    fovy = 60.0
    if intrinsic_k is not None:
        fovy = math.degrees(2.0 * math.atan(0.5 * height / float(intrinsic_k[1, 1])))
    return CameraSensorCfg(
        name=name,
        width=width,
        height=height,
        pos=tuple(float(v) for v in T_B_C[:3, 3]),
        quat=tuple(float(v) for v in mat_to_quat(rot)),
        fovy=fovy,
        data_types=("rgb", "depth"),
        use_shadows=True,
        use_textures=True,
        clone_data=True,
    )
