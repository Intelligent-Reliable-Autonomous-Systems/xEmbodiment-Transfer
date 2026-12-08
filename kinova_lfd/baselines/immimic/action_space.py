"""Shared human/robot action and proprio space for ImMimic co-training.

Both embodiments are expressed as an absolute end-effector pose in the robot base frame plus a
gripper scalar (0 = open, 1 = closed)::

    [x, y, z, r6d_0 .. r6d_5, gripper]      (POSE_DIM = 10)

``r6d`` is the first two columns of the rotation matrix (Zhou et al. 2019), which, unlike
axis-angle (ImMimic's choice), is continuous. Axis-angle flips sign around a rotation of pi, which
is where a top-down Gen3 gripper sits.

Convention (same for both domains, see ``ImMimic.md`` section 10):

- ``state[t]  = [pose[t],   gripper_cmd[t-1]]``  (where the arm is, last gripper command)
- ``action[t] = [pose[t+1], gripper_cmd[t]]``    (where the arm goes next, current command)

The last action repeats the final pose so trajectories keep length ``T``.
"""

import numpy as np
from scipy.spatial.transform import Rotation
