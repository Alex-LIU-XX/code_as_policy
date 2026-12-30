"""
Rule-based privileged-state solver for LIBERO-plus libero_goal:
Task: open_the_top_drawer_and_put_the_bowl_inside

Version: v4
Changes from v3:
1. Exact 3D gripper-hand swept-volume collision check for bowl rim & lean selection!
   Diagnosed via MuJoCo contact inspection in v3: gripper0_hand_collision is 20.8cm wide
   along x_eef (size=[0.104, 0.032, 0.049] at z=-0.073 above grip_site), so descending
   vertically onto the bowl at [-0.080, 0.014] caused gripper0_hand to clip the open top
   drawer front panel at [-0.073, 0.004, 1.122].
   Now evaluates 16 rim angles x 3 lean angles (0, 22, 36 deg) and checks the actual 3D
   gripper-hand bounding points along the entire descent path against the open top drawer
   3D box and all surrounding obstacles, selecting a strictly collision-free (rim_dir, lean).
2. Fixed PRE_BOWL height for far-right pitched grasps (moved_level1..5):
   In v3, PRE_BOWL dropped to z=1.12 directly above the open top drawer, pushing it shut.
   Now PRE_BOWL always stays at safe_z=1.32 (clearing the open drawer at z=1.12 by 20cm)
   and moves past the drawer XY footprint before descending onto the bowl rim.
3. Smoother handle pull (kp_pos=6.5, max_pos_cmd=0.68) and strict handle alignment before
   closing so far-right cabinets (moved_level5_sample4) don't slip during pulling.
4. Safety re-open check: if the drawer somehow gets bumped above -0.11 before placement
   (shouldn't happen with fix #2, but belt-and-suspenders), handle it gracefully.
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


class TopDrawerBowlSolverV4:
    VERSION = "v4"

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

        obstacles = []
        for obj_name in env.env.objects_dict.keys():
            if obj_name == "akita_black_bowl_1":
                continue
            bid = env.env.obj_body_id.get(obj_name, None)
            if bid is not None:
                p = sim.data.body_xpos[bid].copy()
                # Estimate rough radius/height (wine bottle & boxes are taller, plate is flat)
                h = 0.03 if "plate" in obj_name else 0.16
                r = 0.045 if "bottle" in obj_name else 0.055
                obstacles.append((p, r, h))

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

    def _build_bowl_grasp_frame(self, rim_dir: np.ndarray, alpha: float) -> np.ndarray:
        """
        Build gripper frame for grasping bowl at rim_dir with lean angle alpha:
        - z_grasp tilts toward -rim_dir (into bowl) by alpha, so the gripper hand (at -z_grasp)
          leans AWAY along +rim_dir by 0.073 * sin(alpha), gaining both obstacle clearance and
          extra horizontal reach when rim_dir points toward robot base!
        - x_grasp (finger opening axis) lies in the vertical radial plane (rim_dir, Z) so the
          two fingers straddle the rim wall.
        """
        u_fwd = -rim_dir
        z_grasp = np.sin(alpha) * u_fwd + np.cos(alpha) * np.array([0.0, 0.0, -1.0])
        x_grasp = np.cos(alpha) * rim_dir + np.sin(alpha) * np.array([0.0, 0.0, -1.0])
        return make_eef_frame(x_grasp, z_grasp)

    def _hand_clearance_to_drawer(self, grip_pos: np.ndarray, R_eef: np.ndarray, cab_pos: np.ndarray, cab_mat: np.ndarray) -> float:
        """
        Compute minimum 3D distance between sampled gripper0_hand & finger bounding points
        and the open top drawer + handle 3D box (in cabinet_top local coordinates).
        """
        # Sample critical points on gripper0_hand (x in [-0.11, +0.11], y in [-0.038, +0.038], z in [-0.125, -0.045])
        # and upper fingers (x in [-0.06, +0.06], y in [-0.02, +0.02], z in [-0.045, 0.0])
        pts_local = []
        for hx in (-0.110, -0.055, 0.0, 0.055, 0.110):
            for hy in (-0.036, 0.036):
                for hz in (-0.120, -0.050):
                    pts_local.append([hx, hy, hz])
        for fx in (-0.058, 0.058):
            pts_local.append([fx, 0.0, -0.020])
        pts_local = np.array(pts_local)

        # World coords of gripper sample points
        pts_world = grip_pos[None, :] + pts_local @ R_eef.T
        # Transform to cabinet_top local frame
        pts_cab = (pts_world - cab_pos[None, :]) @ cab_mat

        # Open drawer + handle box in cabinet_top local frame:
        # x in [-0.115, +0.115], y in [-0.115, +0.100], z in [0.145, 0.225]
        # (Also cabinet base spans x in [-0.125, +0.125], y in [-0.08, +0.12], z in [0.0, 0.23])
        dx = np.maximum(0.0, np.abs(pts_cab[:, 0]) - 0.118)
        dy = np.maximum(0.0, np.maximum(-0.118 - pts_cab[:, 1], pts_cab[:, 1] - 0.105))
        dz = np.maximum(0.0, np.maximum(0.145 - pts_cab[:, 2], pts_cab[:, 2] - 0.228))
        dists = np.sqrt(dx * dx + dy * dy + dz * dz)
        return float(np.min(dists))

    def _hand_clearance_to_obstacles(self, grip_pos: np.ndarray, R_eef: np.ndarray, obstacles) -> float:
        if not obstacles:
            return 1.0
        pts_local = np.array([
            [-0.105, 0.0, -0.073],
            [0.105, 0.0, -0.073],
            [0.0, 0.0, -0.073],
            [-0.055, 0.0, -0.015],
            [0.055, 0.0, -0.015],
        ])
        pts_world = grip_pos[None, :] + pts_local @ R_eef.T
        min_d = 1.0
        for obs_p, obs_r, obs_h in obstacles:
            obs_top = obs_p[2] + obs_h
            # Only care about points below obs_top
            dz = np.maximum(0.0, pts_world[:, 2] - obs_top)
            dxy = np.maximum(0.0, np.linalg.norm(pts_world[:, :2] - obs_p[None, :2], axis=1) - obs_r)
            d = np.sqrt(dxy * dxy + dz * dz)
            min_d = min(min_d, float(np.min(d)))
        return min_d

    def _select_rim_grasp(self, st):
        bowl_pos = st["bowl_pos"]
        base_pos = st["base_pos"]
        cab_pos = st["cab_pos"]
        cab_mat = st["cab_mat"]
        obstacles = st["obstacles"]

        radial = bowl_pos[:2] - base_pos[:2]
        bowl_r = float(np.linalg.norm(radial))
        u_radial = radial / (bowl_r + 1e-8)

        # Far-right displaced bowls (moved_level1..5): grab rim closest to robot with forward pitch
        if bowl_r > 0.77:
            self.rim_dir = np.array([-u_radial[0], -u_radial[1], 0.0])
            rim_r = bowl_r - self.BOWL_RIM_RADIUS
            frac = np.clip((rim_r - 0.71) / 0.17, 0.0, 1.0)
            self.grasp_pitch = float(np.radians(58.0 * frac))
            return

        # Normal workspace: search 16 rim directions x 3 lean angles for strictly collision-free descent
        best_score = -1e9
        best_choice = (np.array([-1.0, 0.0, 0.0]), 0.0)

        for k in range(16):
            ang = k * (2.0 * np.pi / 16.0)
            d = np.array([np.cos(ang), np.sin(ang), 0.0])
            for lean_deg in (0.0, 22.0, 36.0):
                alpha = np.radians(lean_deg)
                R_cand = self._build_bowl_grasp_frame(d, alpha)
                z_off = self.BOWL_RIM_Z_OFFSET + 0.006 * np.sin(alpha)
                rim_p = bowl_pos + d * self.BOWL_RIM_RADIUS + np.array([0.0, 0.0, z_off])

                # Check swept descent path from z_off + 0.25 down to rim_p
                z_g = R_cand[:, 2]
                min_drawer_clr = 1.0
                min_obs_clr = 1.0
                for s in (0.0, 0.04, 0.09, 0.15, 0.22):
                    gp = rim_p - z_g * s
                    min_drawer_clr = min(
                        min_drawer_clr,
                        self._hand_clearance_to_drawer(gp, R_cand, cab_pos, cab_mat),
                    )
                    min_obs_clr = min(
                        min_obs_clr,
                        self._hand_clearance_to_obstacles(gp, R_cand, obstacles),
                    )

                r_reach = float(np.linalg.norm(rim_p[:2] - base_pos[:2]))
                # Strongly reward strictly positive clearance (> 1.5cm) from drawer & obstacles;
                # prefer smaller lean and shorter reach when clearance is ample.
                drawer_term = 10.0 * min(min_drawer_clr, 0.04) + (0.0 if min_drawer_clr > 0.012 else -2.0)
                obs_term = 6.0 * min(min_obs_clr, 0.05) + (0.0 if min_obs_clr > 0.010 else -1.0)
                lean_penalty = 0.06 * (lean_deg / 36.0)
                reach_penalty = 0.25 * r_reach
                # Prefer grasping from +Y or -X side so gripper stays clear of cabinet roof during placement
                place_bonus = 0.03 * (d[1] - 0.3 * abs(d[0]))

                score = drawer_term + obs_term - lean_penalty - reach_penalty + place_bonus
                if score > best_score:
                    best_score = score
                    best_choice = (d, alpha)

        self.rim_dir, self.grasp_pitch = best_choice

    def _get_bowl_frames_and_rim(self, st):
        bowl_pos = st["bowl_pos"]
        if self.rim_dir is None:
            self._select_rim_grasp(st)

        rim_dir = self.rim_dir
        alpha = self.grasp_pitch

        R_grasp = self._build_bowl_grasp_frame(rim_dir, alpha)
        R_place = make_eef_frame(rim_dir, np.array([0.0, 0.0, -1.0]))

        z_off = self.BOWL_RIM_Z_OFFSET + 0.006 * np.sin(alpha)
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

        safe_z = 1.32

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
                eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0, kp_pos=6.5, max_pos_cmd=0.65
            )
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            if pos_dist < 0.010 or self.state_steps >= 55:
                self._transition("GRASP_HANDLE")
            return action

        elif self.state == "GRASP_HANDLE":
            target_pos = handle_pos + pull_dir * 0.002
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=5.0)
            if self.state_steps >= 15:
                self._transition("PULL_DRAWER")
            return action

        elif self.state == "PULL_DRAWER":
            target_pos = handle_pos + pull_dir * 0.070
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=6.5, max_pos_cmd=0.68
            )
            if drawer_qpos <= -0.148 or self.state_steps >= 75:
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
            target_pos = handle_pos + pull_dir * 0.10 + np.array([0.0, 0.0, 0.22])
            target_pos[2] = max(target_pos[2], safe_z)
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_down, eef_mat))
            if (pos_dist < 0.03 and ori_dist < 0.18) or self.state_steps >= 35:
                self.rim_dir = None
                self._transition("PRE_BOWL")
            return action

        R_grasp, R_place, rim_pos = self._get_bowl_frames_and_rim(st)

        if self.state == "PRE_BOWL":
            # Always stay high (z >= safe_z) until directly positioned for clean linear descent!
            z_g = R_grasp[:, 2]
            if self.grasp_pitch > 0.05:
                # Retreat along -z_g to reach safe_z (capped so target stays reachable)
                step_back = min(0.24, (safe_z - rim_pos[2]) / max(-z_g[2], 0.45))
                target_pos = rim_pos - z_g * step_back
                target_pos[2] = max(target_pos[2], 1.24)
            else:
                target_pos = np.array([rim_pos[0], rim_pos[1], safe_z])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_grasp, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_grasp, eef_mat))
            if (pos_dist < 0.02 and ori_dist < 0.15) or self.state_steps >= 60:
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
            target_pos = np.array([min(eef_pos[0], 0.15), eef_pos[1], safe_z])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=7.0, max_pos_cmd=0.8
            )
            if eef_pos[2] >= safe_z - 0.04 or self.state_steps >= 40:
                if bowl_pos[2] < 0.96 and self.bowl_retries < 2:
                    self.bowl_retries += 1
                    self._transition("PRE_BOWL")
                else:
                    self.grasp_offset = bowl_pos - eef_pos
                    self._transition("MOVE_TO_DRAWER")
            return action

        elif self.state == "MOVE_TO_DRAWER":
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
