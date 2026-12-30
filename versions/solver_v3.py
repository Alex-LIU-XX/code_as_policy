"""
Rule-based privileged-state solver for LIBERO-plus libero_goal:
Task: open_the_top_drawer_and_put_the_bowl_inside

Version: v3
Changes from v2:
1. Obstacle-aware rim grasp selection for bowl:
   Fixes the v2 collision where grasping the +Y rim of the bowl at [-0.08, 0.014] caused
   the gripper to hit the open top drawer corner at [-0.069, 0.024, 1.091].
   Now evaluates 8 candidate rim directions and maximizes clearance from the open drawer
   bounding box and all confounding objects (Objects Layout add_*), while preferring reachability.
2. Forward-pitched extended reach for far-right displaced bowls (Objects Layout moved_level1..5):
   Since Panda's straight-down vertical reach from base [-0.66, 0, 0.912] stops at x ≈ 0.16m,
   for bowls with rim distance > 0.72m from robot base we pitch the gripper forward along the
   radial direction by up to 58 deg, gaining ~15cm extra horizontal reach (up to x ≈ 0.245m).
   During MOVE_TO_DRAWER, the gripper smoothly un-pitches back to straight down to drop the
   bowl level inside the open drawer.
3. Faster, more reliable handle approach & pull (higher max_pos_cmd=0.8, 55-step approach,
   75-step pull with +0.08m lead) so far-right cabinets open fully on the first try.
4. Safe transit height raised to 1.30m to clear tall confounding objects & cabinet top.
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


class TopDrawerBowlSolverV3:
    VERSION = "v3"

    HANDLE_LOCAL = np.array([-0.00278, -0.10161, 0.18393], dtype=np.float64)
    BOWL_RIM_RADIUS = 0.047
    BOWL_RIM_Z_OFFSET = 0.028

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "PRE_HANDLE"
        self.state_steps = 0
        self.total_steps = 0
        self.grasp_offset = None
        self.rim_dir = None
        self.grasp_pitch = 0.0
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

        base_bid = sim.model.body_name2id("robot0_base")
        base_pos = sim.data.body_xpos[base_bid].copy()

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

        # Gather positions of other objects (potential obstacles around bowl)
        obstacles = []
        for obj_name in env.env.objects_dict.keys():
            if obj_name == "akita_black_bowl_1":
                continue
            bid = env.env.obj_body_id.get(obj_name, None)
            if bid is not None:
                obstacles.append(sim.data.body_xpos[bid].copy())

        return {
            "eef_pos": eef_pos,
            "eef_mat": eef_mat,
            "base_pos": base_pos,
            "cab_pos": cab_pos,
            "cab_mat": cab_mat,
            "drawer_qpos": drawer_qpos,
            "handle_pos": handle_pos,
            "pull_dir": pull_dir,
            "top_region_pos": top_region_pos,
            "bowl_pos": bowl_pos,
            "obstacles": obstacles,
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
        max_ori_cmd: float = 0.85,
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

    def _dist_to_open_drawer_xy(self, pt_xy: np.ndarray, cab_pos: np.ndarray, cab_mat: np.ndarray) -> float:
        """Signed/unsigned 2D distance from pt_xy to the open top drawer + cabinet XY footprint."""
        # Transform pt into cabinet_top local frame (XY)
        delta = np.array([pt_xy[0] - cab_pos[0], pt_xy[1] - cab_pos[1], 0.0])
        local = cab_mat.T @ delta
        # Top drawer + handle spans roughly local x in [-0.12, 0.12], local y in [-0.12, +0.10]
        dx = max(0.0, abs(local[0]) - 0.125)
        dy = max(0.0, -0.125 - local[1], local[1] - 0.11)
        return float(np.hypot(dx, dy))

    def _select_rim_grasp(self, st):
        """Pick obstacle-free, reachable rim direction and optional forward pitch."""
        bowl_pos = st["bowl_pos"]
        base_pos = st["base_pos"]
        cab_pos = st["cab_pos"]
        cab_mat = st["cab_mat"]
        obstacles = st["obstacles"]

        # Vector from robot base to bowl center in XY
        radial = bowl_pos[:2] - base_pos[:2]
        bowl_r = float(np.linalg.norm(radial))
        u_radial = radial / (bowl_r + 1e-8)

        # If bowl is far from robot base (moved_level1..5), always grab the rim closest to robot base
        # and pitch forward to maximize horizontal reach.
        if bowl_r > 0.77:
            self.rim_dir = np.array([-u_radial[0], -u_radial[1], 0.0])
            rim_r = bowl_r - self.BOWL_RIM_RADIUS
            # Smooth forward pitch from 0 deg at rim_r=0.72 to 58 deg at rim_r>=0.88
            frac = np.clip((rim_r - 0.71) / 0.17, 0.0, 1.0)
            self.grasp_pitch = float(np.radians(58.0 * frac))
            return

        # Otherwise (normal workspace), evaluate 8 candidate rim directions for best clearance
        best_score = -1e9
        best_dir = np.array([-1.0, 0.0, 0.0])
        for k in range(8):
            ang = k * (np.pi / 4.0)
            d = np.array([np.cos(ang), np.sin(ang), 0.0])
            # Check clearance at both rim point and slightly outside (where outer finger & hand sit)
            p_rim = bowl_pos[:2] + d[:2] * self.BOWL_RIM_RADIUS
            p_out = bowl_pos[:2] + d[:2] * (self.BOWL_RIM_RADIUS + 0.045)

            d_drawer = min(
                self._dist_to_open_drawer_xy(p_rim, cab_pos, cab_mat),
                self._dist_to_open_drawer_xy(p_out, cab_pos, cab_mat),
            )
            d_obs = 1.0
            for obs_p in obstacles:
                # Ignore plate if it's flat on table far below? Still avoid knocking tall objects
                d_obs = min(d_obs, float(np.linalg.norm(p_out - obs_p[:2])))

            r_reach = float(np.linalg.norm(p_rim - base_pos[:2]))
            # Strongly penalize being within 6cm of open drawer or 8cm of an obstacle
            score = (
                3.0 * min(d_drawer, 0.12)
                + 1.5 * min(d_obs, 0.15)
                - 0.3 * r_reach
            )
            # Slight preference for -X or +pull_dir (less yaw rotation & keeps gripper clear of cabinet roof)
            if d[0] < -0.5 or d[1] > 0.5:
                score += 0.02
            if score > best_score:
                best_score = score
                best_dir = d

        self.rim_dir = best_dir
        self.grasp_pitch = 0.0

    def _get_bowl_frames_and_rim(self, st):
        bowl_pos = st["bowl_pos"]
        if self.rim_dir is None:
            self._select_rim_grasp(st)

        rim_dir = self.rim_dir
        alpha = self.grasp_pitch

        # Pointing axis z_grasp: pitched forward along -rim_dir (i.e. +u_radial) by alpha
        u_fwd = -rim_dir  # points from rim toward bowl center / away from robot base
        z_grasp = np.sin(alpha) * u_fwd + np.cos(alpha) * np.array([0.0, 0.0, -1.0])
        # Finger axis x_grasp in the vertical radial plane so jaws straddle the rim wall
        # Choose sign so y_grasp stays close to [+1, 0, 0] or [0, +1, 0] (no 180 flip)
        x_grasp = np.cos(alpha) * rim_dir + np.sin(alpha) * np.array([0.0, 0.0, -1.0])
        R_grasp = make_eef_frame(x_grasp, z_grasp)

        # Level placement frame (alpha=0, same yaw around Z so bowl doesn't twist wildly)
        R_place = make_eef_frame(rim_dir, np.array([0.0, 0.0, -1.0]))

        # Slight height compensation when pitched so finger pads grip rim cleanly
        z_off = self.BOWL_RIM_Z_OFFSET + 0.008 * np.sin(alpha)
        rim_pos = bowl_pos + rim_dir * self.BOWL_RIM_RADIUS + np.array([0.0, 0.0, z_off])
        return R_grasp, R_place, rim_pos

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

        # Singularity-free handle orientation: x_handle=[0,0,-1] keeps y_handle=[+1,0,0]
        pitch = np.radians(25.0)
        z_handle = -np.cos(pitch) * pull_dir + np.sin(pitch) * np.array([0.0, 0.0, -1.0])
        R_handle = make_eef_frame(np.array([0.0, 0.0, -1.0]), z_handle)
        R_down = make_eef_frame(pull_dir, np.array([0.0, 0.0, -1.0]))

        safe_z = 1.30

        if self.state == "PRE_HANDLE":
            target_pos = handle_pos + pull_dir * 0.085 + np.array([0.0, 0.0, 0.005])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_handle, eef_mat))
            if (pos_dist < 0.015 and ori_dist < 0.12) or self.state_steps >= 55:
                self._transition("APPROACH_HANDLE")
            return action

        elif self.state == "APPROACH_HANDLE":
            target_pos = handle_pos + pull_dir * 0.002
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0, kp_pos=7.5, max_pos_cmd=0.8
            )
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            if pos_dist < 0.010 or self.state_steps >= 50:
                self._transition("GRASP_HANDLE")
            return action

        elif self.state == "GRASP_HANDLE":
            target_pos = handle_pos + pull_dir * 0.002
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=5.0)
            if self.state_steps >= 14:
                self._transition("PULL_DRAWER")
            return action

        elif self.state == "PULL_DRAWER":
            target_pos = handle_pos + pull_dir * 0.085
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=8.5, max_pos_cmd=0.9
            )
            if drawer_qpos <= -0.150 or self.state_steps >= 70:
                if drawer_qpos > -0.11 and self.drawer_retries < 2:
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
            target_pos = handle_pos + pull_dir * 0.10 + np.array([0.0, 0.0, 0.18])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_down, eef_mat))
            if (pos_dist < 0.03 and ori_dist < 0.15) or self.state_steps >= 35:
                self.rim_dir = None  # compute obstacle-free rim after drawer is open!
                self._transition("PRE_BOWL")
            return action

        R_grasp, R_place, rim_pos = self._get_bowl_frames_and_rim(st)

        if self.state == "PRE_BOWL":
            # Approach along -z_grasp (retreated back along gripper axis by 0.14m so pitched approach is clean)
            z_g = R_grasp[:, 2]
            if self.grasp_pitch > 0.05:
                target_pos = rim_pos - z_g * 0.15
                target_pos[2] = max(target_pos[2], 1.12)
            else:
                target_pos = np.array([rim_pos[0], rim_pos[1], safe_z])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_grasp, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_grasp, eef_mat))
            if (pos_dist < 0.02 and ori_dist < 0.15) or self.state_steps >= 65:
                self._transition("DESCEND_BOWL")
            return action

        elif self.state == "DESCEND_BOWL":
            action = self._compute_action(
                eef_pos, eef_mat, rim_pos, R_grasp, gripper=-1.0, kp_pos=7.5, max_pos_cmd=0.75
            )
            if np.linalg.norm(rim_pos - eef_pos) < 0.010 or self.state_steps >= 55:
                self._transition("GRASP_BOWL")
            return action

        elif self.state == "GRASP_BOWL":
            action = self._compute_action(eef_pos, eef_mat, rim_pos, R_grasp, gripper=1.0, kp_pos=5.0)
            if self.state_steps >= 16:
                self.grasp_offset = bowl_pos - eef_pos
                self._transition("LIFT_BOWL")
            return action

        elif self.state == "LIFT_BOWL":
            # Lift up (and pull slightly closer to robot if pitched at max reach)
            target_pos = np.array([min(eef_pos[0], 0.15), eef_pos[1], safe_z])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=7.0, max_pos_cmd=0.8
            )
            if eef_pos[2] >= safe_z - 0.035 or self.state_steps >= 40:
                if bowl_pos[2] < 0.96 and self.bowl_retries < 2:
                    self.bowl_retries += 1
                    self._transition("PRE_BOWL")
                else:
                    self.grasp_offset = bowl_pos - eef_pos
                    self._transition("MOVE_TO_DRAWER")
            return action

        elif self.state == "MOVE_TO_DRAWER":
            # Keep live grasp_offset updated as bowl settles vertically under R_place
            live_offset = bowl_pos - eef_pos
            desired_bowl_xy = top_region_pos[:2] + pull_dir[:2] * 0.015
            target_eef_xy = desired_bowl_xy - live_offset[:2]
            target_pos = np.array([target_eef_xy[0], target_eef_xy[1], safe_z])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=7.5, max_pos_cmd=0.8
            )
            if np.linalg.norm(target_pos[:2] - eef_pos[:2]) < 0.015 or self.state_steps >= 65:
                self.grasp_offset = bowl_pos - eef_pos
                self._transition("LOWER_INTO_DRAWER")
            return action

        elif self.state == "LOWER_INTO_DRAWER":
            live_offset = bowl_pos - eef_pos
            desired_bowl_pos = top_region_pos + pull_dir * 0.015 + np.array([0.0, 0.0, 0.005])
            target_pos = desired_bowl_pos - live_offset
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=6.5, max_pos_cmd=0.65
            )
            if np.linalg.norm(desired_bowl_pos - bowl_pos) < 0.015 or self.state_steps >= 55:
                self._transition("RELEASE_BOWL")
            return action

        elif self.state == "RELEASE_BOWL":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_place, gripper=-1.0)
            if self.state_steps >= 15:
                self._transition("LIFT_DONE")
            return action

        else:  # LIFT_DONE
            target_pos = np.array([eef_pos[0], eef_pos[1], safe_z])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_place, gripper=-1.0)
            return action
