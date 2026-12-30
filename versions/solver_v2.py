"""
Rule-based privileged-state solver for LIBERO-plus libero_goal:
Task: open_the_top_drawer_and_put_the_bowl_inside

Version: v2
Changes from v1:
1. FIXED 180-degree wrist flip singularity!
   In v1, setting x_handle = [0, 0, +1] made y_handle = [-1, 0, 0], opposite to the Panda
   home pose y_eef = [+1, 0, 0], causing OSC_POSE to hit joint limits/singularities.
   In v2, x_handle = [0, 0, -1] keeps y_handle = [+1, 0, 0] aligned with home & bowl frames,
   so HOME -> R_handle -> R_bowl is a clean +-70 deg pitch with zero wrist flip.
2. Adaptive bowl rim selection for far-right displaced bowls (Objects Layout moved_level4/5):
   When bowl_x > 0.16, grasp the -X rim (closest to robot base, reducing reach by 4.7cm),
   and keep grasp offset exact via live (bowl_pos - eef_pos).
3. Added grasp/open verification & automatic retry for both drawer opening and bowl picking.
4. Smoother orientation gains & slightly tighter handle grip alignment.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def mat_to_axis_angle_error(R_target: np.ndarray, R_curr: np.ndarray) -> np.ndarray:
    """Compute world-frame rotation vector (axis-angle) to rotate R_curr to R_target."""
    R_err = R_target @ R_curr.T
    return Rotation.from_matrix(R_err).as_rotvec()


def make_eef_frame(x_axis: np.ndarray, z_axis: np.ndarray) -> np.ndarray:
    """Construct orthonormal 3x3 rotation matrix [x, y, z] from desired x (finger axis) and z (pointing axis)."""
    z = z_axis / (np.linalg.norm(z_axis) + 1e-8)
    x = x_axis - np.dot(x_axis, z) * z
    x = x / (np.linalg.norm(x) + 1e-8)
    y = np.cross(z, x)
    y = y / (np.linalg.norm(y) + 1e-8)
    return np.column_stack([x, y, z])


class TopDrawerBowlSolverV2:
    VERSION = "v2"

    # Local coordinates in wooden_cabinet_1_cabinet_top frame (from wooden_cabinet.xml)
    HANDLE_LOCAL = np.array([-0.00278, -0.10161, 0.18393], dtype=np.float64)
    BOWL_RIM_RADIUS = 0.047
    BOWL_RIM_Z_OFFSET = 0.028  # slightly below top rim (0.0337) for solid grip

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "PRE_HANDLE"
        self.state_steps = 0
        self.total_steps = 0
        self.grasp_offset = None
        self.rim_dir = None
        self.drawer_retries = 0
        self.bowl_retries = 0
        self.state_history = ["PRE_HANDLE"]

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
        pull_dir = cab_mat @ np.array([0.0, -1.0, 0.0])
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
        kp_ori: float = 3.5,
        max_pos_cmd: float = 1.0,
        max_ori_cmd: float = 0.8,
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

    def _get_bowl_frame_and_rim(self, bowl_pos: np.ndarray, pull_dir: np.ndarray):
        """Select rim grasp direction: +pull_dir normally, or -X when bowl is far right for reachability."""
        if self.rim_dir is None:
            if bowl_pos[0] > 0.16:
                self.rim_dir = np.array([-1.0, 0.0, 0.0])
            else:
                self.rim_dir = pull_dir.copy()
                self.rim_dir[2] = 0.0
                self.rim_dir /= np.linalg.norm(self.rim_dir)

        # Keep y_eef as close to +X (or +Y) as possible with zero unnecessary twist
        R_bowl = make_eef_frame(self.rim_dir, np.array([0.0, 0.0, -1.0]))
        rim_pos = bowl_pos + self.rim_dir * self.BOWL_RIM_RADIUS + np.array([0.0, 0.0, self.BOWL_RIM_Z_OFFSET])
        return R_bowl, rim_pos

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

        # Clean pitch from home frame: x_handle = [0, 0, -1] keeps y_handle = [+1, 0, 0] (NO wrist flip!)
        pitch = np.radians(25.0)
        z_handle = -np.cos(pitch) * pull_dir + np.sin(pitch) * np.array([0.0, 0.0, -1.0])
        x_handle = np.array([0.0, 0.0, -1.0])
        R_handle = make_eef_frame(x_handle, z_handle)

        # Home downward orientation (zero twist relative to R_handle)
        R_down = make_eef_frame(pull_dir, np.array([0.0, 0.0, -1.0]))

        R_bowl, rim_pos = self._get_bowl_frame_and_rim(bowl_pos, pull_dir)

        safe_z = 1.28

        if self.state == "PRE_HANDLE":
            target_pos = handle_pos + pull_dir * 0.09 + np.array([0.0, 0.0, 0.005])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_handle, eef_mat))
            if (pos_dist < 0.015 and ori_dist < 0.12) or self.state_steps >= 55:
                self._transition("APPROACH_HANDLE")
            return action

        elif self.state == "APPROACH_HANDLE":
            target_pos = handle_pos + pull_dir * 0.002
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0, kp_pos=6.5, max_pos_cmd=0.6
            )
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            if pos_dist < 0.010 or self.state_steps >= 40:
                self._transition("GRASP_HANDLE")
            return action

        elif self.state == "GRASP_HANDLE":
            target_pos = handle_pos + pull_dir * 0.002
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=5.0)
            if self.state_steps >= 14:
                self._transition("PULL_DRAWER")
            return action

        elif self.state == "PULL_DRAWER":
            target_pos = handle_pos + pull_dir * 0.07
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=8.0, max_pos_cmd=0.8
            )
            if drawer_qpos <= -0.148 or self.state_steps >= 65:
                if drawer_qpos > -0.10 and self.drawer_retries < 2:
                    self.drawer_retries += 1
                    self._transition("PRE_HANDLE")
                else:
                    self._transition("RELEASE_HANDLE")
            return action

        elif self.state == "RELEASE_HANDLE":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0)
            if self.state_steps >= 10:
                self._transition("RETRACT_HANDLE")
            return action

        elif self.state == "RETRACT_HANDLE":
            target_pos = handle_pos + pull_dir * 0.10 + np.array([0.0, 0.0, 0.16])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_down, eef_mat))
            if (pos_dist < 0.03 and ori_dist < 0.15) or self.state_steps >= 40:
                self._transition("PRE_BOWL")
            return action

        elif self.state == "PRE_BOWL":
            target_pos = np.array([rim_pos[0], rim_pos[1], safe_z])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_bowl, gripper=-1.0)
            xy_dist = np.linalg.norm(target_pos[:2] - eef_pos[:2])
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_bowl, eef_mat))
            if (xy_dist < 0.015 and abs(eef_pos[2] - safe_z) < 0.03 and ori_dist < 0.12) or self.state_steps >= 65:
                self._transition("DESCEND_BOWL")
            return action

        elif self.state == "DESCEND_BOWL":
            action = self._compute_action(
                eef_pos, eef_mat, rim_pos, R_bowl, gripper=-1.0, kp_pos=7.0, max_pos_cmd=0.7
            )
            if np.linalg.norm(rim_pos - eef_pos) < 0.008 or self.state_steps >= 55:
                self._transition("GRASP_BOWL")
            return action

        elif self.state == "GRASP_BOWL":
            action = self._compute_action(eef_pos, eef_mat, rim_pos, R_bowl, gripper=1.0, kp_pos=4.0)
            if self.state_steps >= 16:
                self.grasp_offset = bowl_pos - eef_pos
                self._transition("LIFT_BOWL")
            return action

        elif self.state == "LIFT_BOWL":
            target_pos = np.array([eef_pos[0], eef_pos[1], safe_z])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_bowl, gripper=1.0, kp_pos=7.0, max_pos_cmd=0.8
            )
            if eef_pos[2] >= safe_z - 0.03 or self.state_steps >= 40:
                if bowl_pos[2] < 0.96 and self.bowl_retries < 2:
                    self.bowl_retries += 1
                    self._transition("PRE_BOWL")
                else:
                    # Refresh live grasp offset after lifting
                    self.grasp_offset = bowl_pos - eef_pos
                    self._transition("MOVE_TO_DRAWER")
            return action

        elif self.state == "MOVE_TO_DRAWER":
            desired_bowl_xy = top_region_pos[:2] + pull_dir[:2] * 0.015
            offset_xy = self.grasp_offset[:2] if self.grasp_offset is not None else (-self.rim_dir[:2] * self.BOWL_RIM_RADIUS)
            target_eef_xy = desired_bowl_xy - offset_xy
            target_pos = np.array([target_eef_xy[0], target_eef_xy[1], safe_z])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_bowl, gripper=1.0, kp_pos=7.0, max_pos_cmd=0.8
            )
            if np.linalg.norm(target_pos[:2] - eef_pos[:2]) < 0.015 or self.state_steps >= 65:
                self._transition("LOWER_INTO_DRAWER")
            return action

        elif self.state == "LOWER_INTO_DRAWER":
            desired_bowl_pos = top_region_pos + pull_dir * 0.015 + np.array([0.0, 0.0, 0.005])
            offset = self.grasp_offset if self.grasp_offset is not None else np.array([0.0, -self.BOWL_RIM_RADIUS, -self.BOWL_RIM_Z_OFFSET])
            target_pos = desired_bowl_pos - offset
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_bowl, gripper=1.0, kp_pos=6.0, max_pos_cmd=0.6
            )
            if np.linalg.norm(target_pos - eef_pos) < 0.015 or self.state_steps >= 50:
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
