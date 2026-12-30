"""
Rule-based privileged-state solver for LIBERO-plus libero_goal:
Task: open_the_top_drawer_and_put_the_bowl_inside

Version: v1
Strategy:
- Finite State Machine (FSM) using MuJoCo privileged state & OSC_POSE delta control.
- Stage 1 (Open Top Drawer): Approach top drawer handle from front with pitched gripper
  (fingers opening vertically to pinch horizontal handle bar), close gripper, pull along
  cabinet's local -Y axis until top_level <= -0.145, release and retract.
- Stage 2 (Pick Bowl): Reorient gripper downward, approach +pull_dir rim of akita_black_bowl_1
  (so fingers straddle rim radially), descend onto rim, close gripper, lift to safe transit Z.
- Stage 3 (Place Bowl in Top Drawer): Move to above open wooden_cabinet_1_top_region
  (compensating for bowl-to-EEF offset), descend into drawer, open gripper, lift away.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def mat_to_axis_angle_error(R_target: np.ndarray, R_curr: np.ndarray) -> np.ndarray:
    """Compute world-frame rotation vector (axis-angle) to rotate R_curr to R_target."""
    R_err = R_target @ R_curr.T
    rotvec = Rotation.from_matrix(R_err).as_rotvec()
    return rotvec


def make_eef_frame(x_axis: np.ndarray, z_axis: np.ndarray) -> np.ndarray:
    """Construct orthonormal 3x3 rotation matrix [x, y, z] from desired x (finger axis) and z (pointing axis)."""
    z = z_axis / (np.linalg.norm(z_axis) + 1e-8)
    x = x_axis - np.dot(x_axis, z) * z
    x = x / (np.linalg.norm(x) + 1e-8)
    y = np.cross(z, x)
    y = y / (np.linalg.norm(y) + 1e-8)
    return np.column_stack([x, y, z])


class TopDrawerBowlSolverV1:
    VERSION = "v1"

    # Local coordinates in wooden_cabinet_1_cabinet_top frame (from wooden_cabinet.xml)
    HANDLE_LOCAL = np.array([-0.00278, -0.10161, 0.18393], dtype=np.float64)
    BOWL_RIM_RADIUS = 0.047
    BOWL_RIM_Z_OFFSET = 0.030  # slightly below top rim (0.0337) for solid grip

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "INIT_LIFT"
        self.state_steps = 0
        self.total_steps = 0
        self.grasp_offset = None  # bowl_pos - eef_pos once bowl is grasped
        self.state_history = ["INIT_LIFT"]

    def _transition(self, new_state: str):
        self.state = new_state
        self.state_steps = 0
        self.state_history.append(new_state)

    def _get_privileged_state(self, env):
        sim = env.env.sim
        grip_sid = sim.model.site_name2id("gripper0_grip_site")
        eef_pos = sim.data.site_xpos[grip_sid].copy()
        eef_mat = sim.data.site_xmat[grip_sid].reshape(3, 3).copy()

        cab_bid = sim.model.body_name2id("wooden_cabinet_1_cabinet_top")
        cab_pos = sim.data.body_xpos[cab_bid].copy()
        cab_mat = sim.data.body_xmat[cab_bid].reshape(3, 3).copy()

        drawer_qpos = float(sim.data.get_joint_qpos("wooden_cabinet_1_top_level"))

        handle_pos = cab_pos + cab_mat @ self.HANDLE_LOCAL
        pull_dir = cab_mat @ np.array([0.0, -1.0, 0.0])  # direction drawer opens
        pull_dir /= np.linalg.norm(pull_dir)

        top_region_sid = sim.model.site_name2id("wooden_cabinet_1_top_region")
        top_region_pos = sim.data.site_xpos[top_region_sid].copy()

        bowl_bid = sim.model.body_name2id("akita_black_bowl_1_main")
        bowl_pos = sim.data.body_xpos[bowl_bid].copy()

        return {
            "eef_pos": eef_pos,
            "eef_mat": eef_mat,
            "cab_pos": cab_pos,
            "cab_mat": cab_mat,
            "drawer_qpos": drawer_qpos,
            "handle_pos": handle_pos,
            "pull_dir": pull_dir,
            "top_region_pos": top_region_pos,
            "bowl_pos": bowl_pos,
        }

    def _compute_action(
        self,
        eef_pos: np.ndarray,
        eef_mat: np.ndarray,
        target_pos: np.ndarray,
        target_mat: np.ndarray,
        gripper: float,
        kp_pos: float = 8.0,
        kp_ori: float = 4.0,
        max_pos_cmd: float = 1.0,
        max_ori_cmd: float = 1.0,
    ) -> np.ndarray:
        pos_err = target_pos - eef_pos
        dpos = np.clip(pos_err * kp_pos, -max_pos_cmd, max_pos_cmd)

        ori_err = mat_to_axis_angle_error(target_mat, eef_mat)
        dori = np.clip(ori_err * kp_ori, -max_ori_cmd, max_ori_cmd)

        action = np.zeros(7, dtype=np.float64)
        action[:3] = dpos
        action[3:6] = dori
        action[6] = gripper
        return action

    def get_action(self, env, obs) -> np.ndarray:
        self.total_steps += 1
        self.state_steps += 1

        st = self._get_privileged_state(env)
        eef_pos = st["eef_pos"]
        eef_mat = st["eef_mat"]
        handle_pos = st["handle_pos"]
        pull_dir = st["pull_dir"]
        drawer_qpos = st["drawer_qpos"]
        top_region_pos = st["top_region_pos"]
        bowl_pos = st["bowl_pos"]

        # Desired gripper orientation for drawer handle:
        # Point toward cabinet (-pull_dir) with 20 deg downward pitch;
        # finger opening axis (x_eef) pointing mostly UP so fingers pinch horizontal handle bar from top & bottom.
        pitch = np.radians(20.0)
        z_handle = -np.cos(pitch) * pull_dir + np.sin(pitch) * np.array([0.0, 0.0, -1.0])
        x_handle = np.array([0.0, 0.0, 1.0])
        R_handle = make_eef_frame(x_handle, z_handle)

        # Desired gripper orientation for bowl rim grasp:
        # Point straight down (z = [0, 0, -1]);
        # grasp the +pull_dir side of the bowl rim so gripper stays clear of cabinet roof during placement.
        # Finger opening axis (x_eef) aligned with pull_dir (radial across the rim wall).
        R_bowl = make_eef_frame(pull_dir, np.array([0.0, 0.0, -1.0]))

        safe_z = 1.28

        if self.state == "INIT_LIFT":
            target_pos = np.array([eef_pos[0], eef_pos[1], max(eef_pos[2], 1.22)])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0)
            if eef_pos[2] >= 1.20 or self.state_steps >= 15:
                self._transition("PRE_HANDLE")
            return action

        elif self.state == "PRE_HANDLE":
            target_pos = handle_pos + pull_dir * 0.09 + np.array([0.0, 0.0, 0.01])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_handle, eef_mat))
            if (pos_dist < 0.015 and ori_dist < 0.12) or self.state_steps >= 60:
                self._transition("APPROACH_HANDLE")
            return action

        elif self.state == "APPROACH_HANDLE":
            target_pos = handle_pos + pull_dir * 0.005
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0, kp_pos=6.0, max_pos_cmd=0.6
            )
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            if pos_dist < 0.012 or self.state_steps >= 45:
                self._transition("GRASP_HANDLE")
            return action

        elif self.state == "GRASP_HANDLE":
            target_pos = handle_pos + pull_dir * 0.005
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=5.0)
            if self.state_steps >= 15:
                self._transition("PULL_DRAWER")
            return action

        elif self.state == "PULL_DRAWER":
            # Pull monotonically along pull_dir ahead of current handle_pos
            target_pos = handle_pos + pull_dir * 0.06
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=8.0, max_pos_cmd=0.8
            )
            if drawer_qpos <= -0.145 or self.state_steps >= 70:
                self._transition("RELEASE_HANDLE")
            return action

        elif self.state == "RELEASE_HANDLE":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0)
            if self.state_steps >= 10:
                self._transition("RETRACT_HANDLE")
            return action

        elif self.state == "RETRACT_HANDLE":
            target_pos = handle_pos + pull_dir * 0.10 + np.array([0.0, 0.0, 0.12])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_bowl, gripper=-1.0)
            if np.linalg.norm(target_pos - eef_pos) < 0.03 or self.state_steps >= 35:
                self._transition("PRE_BOWL")
            return action

        elif self.state == "PRE_BOWL":
            rim_pos = bowl_pos + pull_dir * self.BOWL_RIM_RADIUS + np.array([0.0, 0.0, self.BOWL_RIM_Z_OFFSET])
            target_pos = np.array([rim_pos[0], rim_pos[1], safe_z])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_bowl, gripper=-1.0)
            xy_dist = np.linalg.norm(target_pos[:2] - eef_pos[:2])
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_bowl, eef_mat))
            if (xy_dist < 0.015 and abs(eef_pos[2] - safe_z) < 0.03 and ori_dist < 0.12) or self.state_steps >= 70:
                self._transition("DESCEND_BOWL")
            return action

        elif self.state == "DESCEND_BOWL":
            rim_pos = bowl_pos + pull_dir * self.BOWL_RIM_RADIUS + np.array([0.0, 0.0, self.BOWL_RIM_Z_OFFSET])
            action = self._compute_action(
                eef_pos, eef_mat, rim_pos, R_bowl, gripper=-1.0, kp_pos=7.0, max_pos_cmd=0.7
            )
            if np.linalg.norm(rim_pos - eef_pos) < 0.010 or self.state_steps >= 55:
                self._transition("GRASP_BOWL")
            return action

        elif self.state == "GRASP_BOWL":
            rim_pos = bowl_pos + pull_dir * self.BOWL_RIM_RADIUS + np.array([0.0, 0.0, self.BOWL_RIM_Z_OFFSET])
            action = self._compute_action(eef_pos, eef_mat, rim_pos, R_bowl, gripper=1.0, kp_pos=4.0)
            if self.state_steps >= 18:
                self.grasp_offset = bowl_pos - eef_pos
                self._transition("LIFT_BOWL")
            return action

        elif self.state == "LIFT_BOWL":
            target_pos = np.array([eef_pos[0], eef_pos[1], safe_z])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_bowl, gripper=1.0, kp_pos=7.0, max_pos_cmd=0.8
            )
            if eef_pos[2] >= safe_z - 0.025 or self.state_steps >= 40:
                self._transition("MOVE_TO_DRAWER")
            return action

        elif self.state == "MOVE_TO_DRAWER":
            # Target bowl center slightly toward the open front of top_region (+pull_dir * 0.015)
            # so bowl clears the cabinet top shelf completely
            desired_bowl_xy = top_region_pos[:2] + pull_dir[:2] * 0.015
            offset_xy = self.grasp_offset[:2] if self.grasp_offset is not None else (-pull_dir[:2] * self.BOWL_RIM_RADIUS)
            target_eef_xy = desired_bowl_xy - offset_xy
            target_pos = np.array([target_eef_xy[0], target_eef_xy[1], safe_z])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_bowl, gripper=1.0, kp_pos=7.0, max_pos_cmd=0.8
            )
            if np.linalg.norm(target_pos[:2] - eef_pos[:2]) < 0.015 or self.state_steps >= 70:
                self._transition("LOWER_INTO_DRAWER")
            return action

        elif self.state == "LOWER_INTO_DRAWER":
            desired_bowl_pos = top_region_pos + pull_dir * 0.015 + np.array([0.0, 0.0, -0.010])
            offset = self.grasp_offset if self.grasp_offset is not None else np.array([0.0, -self.BOWL_RIM_RADIUS, -self.BOWL_RIM_Z_OFFSET])
            target_pos = desired_bowl_pos - offset
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_bowl, gripper=1.0, kp_pos=6.0, max_pos_cmd=0.6
            )
            if np.linalg.norm(target_pos - eef_pos) < 0.015 or self.state_steps >= 55:
                self._transition("RELEASE_BOWL")
            return action

        elif self.state == "RELEASE_BOWL":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_bowl, gripper=-1.0)
            if self.state_steps >= 15:
                self._transition("LIFT_DONE")
            return action

        else:  # LIFT_DONE
            target_pos = np.array([eef_pos[0], eef_pos[1], safe_z])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_bowl, gripper=-1.0)
            return action
