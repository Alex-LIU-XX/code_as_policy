"""
Rule-based privileged-state solver for LIBERO-plus libero_goal:
Task: open_the_top_drawer_and_put_the_bowl_inside

Version: v5
Changes from v4:
1. Exact MuJoCo geom AABBs for all non-bowl obstacles (replaces rough hardcoded heights,
   which previously underestimated wine_bottle height as 0.16m instead of 0.24m and caused
   table_1 to pick rd=[-1,0,0] through the wine bottle).
2. Swept-volume check now models BOTH gripper0_hand_collision AND robot0_link6 (wrist),
   checking along the full approach corridor up to s=0.34m.
3. Smart Staging Order for Far-Right Displaced Bowls (Objects Layout moved_level1..5):
   Diagnosed via MuJoCo contact inspection in v4: when bowl_x > 0.14, reaching across
   an already-open top drawer caused robot0_link6 to collide with wooden_cabinet_1_g18
   (handle). Now when bowl_x > 0.14 (and drawer is still closed), the solver FIRST picks
   the far-right bowl while the drawer is closed, stages it at a clear nearby spot
   (around [-0.18, +0.16]), THEN opens the top drawer, THEN picks & places the staged bowl
   cleanly inside the open drawer.
4. Snappier state transitions & velocity gains so normal tasks finish in ~240-290 steps
   and staged far-bowl tasks finish in ~360-420 steps.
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


class TopDrawerBowlSolverV5:
    VERSION = "v5"

    HANDLE_LOCAL = np.array([-0.00278, -0.10161, 0.18393], dtype=np.float64)
    BOWL_RIM_RADIUS = 0.047
    BOWL_RIM_Z_OFFSET = 0.028

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "INIT_DECIDE"
        self.state_steps = 0
        self.total_steps = 0
        self.grasp_offset = None
        self.rim_dir = None
        self.grasp_pitch = 0.0
        self.staging_mode = False
        self.stage_xy = np.array([-0.18, 0.16])
        self.drawer_retries = 0
        self.bowl_retries = 0
        self.state_history = ["INIT_DECIDE"]

    def _transition(self, new_state: str):
        self.state = new_state
        self.state_steps = 0
        self.state_history.append(new_state)

    def _get_object_aabbs(self, env):
        """Compute exact world-frame 3D AABBs [xmin, xmax, ymin, ymax, zmin, zmax] for all non-bowl objects."""
        sim = env.env.sim
        aabbs = []
        for obj_name in env.env.objects_dict.keys():
            if obj_name == "akita_black_bowl_1":
                continue
            prefix = obj_name + "_"
            mins = np.array([1e9, 1e9, 1e9])
            maxs = np.array([-1e9, -1e9, -1e9])
            found = False
            for gid in range(sim.model.ngeom):
                gname = sim.model.geom_id2name(gid)
                if gname and gname.startswith(prefix):
                    # Use conservative bounding radius = max(geom_size) or rotated box half-extents
                    pos = sim.data.geom_xpos[gid]
                    gsize = sim.model.geom_size[gid]
                    gmat = sim.data.geom_xmat[gid].reshape(3, 3)
                    gtype = sim.model.geom_type[gid]
                    if gtype == 6:  # box
                        ext = np.abs(gmat) @ gsize
                    else:
                        r = float(np.max(gsize))
                        ext = np.array([r, r, r])
                    mins = np.minimum(mins, pos - ext)
                    maxs = np.maximum(maxs, pos + ext)
                    found = True
            if found:
                # Ignore very flat objects like plates (height < 3.5cm above table) for hand-above collisions
                if maxs[2] > 0.935:
                    aabbs.append((obj_name, mins, maxs))
        return aabbs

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
        }

    def _compute_action(
        self,
        eef_pos: np.ndarray,
        eef_mat: np.ndarray,
        target_pos: np.ndarray,
        target_mat: np.ndarray,
        gripper: float,
        kp_pos: float = 9.0,
        kp_ori: float = 4.0,
        max_pos_cmd: float = 1.0,
        max_ori_cmd: float = 0.9,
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
        u_fwd = -rim_dir
        z_grasp = np.sin(alpha) * u_fwd + np.cos(alpha) * np.array([0.0, 0.0, -1.0])
        x_grasp = np.cos(alpha) * rim_dir + np.sin(alpha) * np.array([0.0, 0.0, -1.0])
        return make_eef_frame(x_grasp, z_grasp)

    def _gripper_sample_points(self, grip_pos: np.ndarray, R_eef: np.ndarray) -> np.ndarray:
        pts_local = []
        # Hand collision bar (20.8cm wide along x_eef)
        for hx in (-0.112, -0.056, 0.0, 0.056, 0.112):
            for hy in (-0.036, 0.036):
                for hz in (-0.125, -0.048):
                    pts_local.append([hx, hy, hz])
        # Wrist / link6 cylinder above hand
        for wx in (-0.045, 0.0, 0.045):
            for wy in (-0.045, 0.045):
                pts_local.append([wx, wy, -0.175])
        # Fingers
        for fx in (-0.058, 0.058):
            pts_local.append([fx, 0.0, -0.020])
        pts_local = np.array(pts_local)
        return grip_pos[None, :] + pts_local @ R_eef.T

    def _clearance_to_drawer(self, pts_world: np.ndarray, cab_pos: np.ndarray, cab_mat: np.ndarray) -> float:
        pts_cab = (pts_world - cab_pos[None, :]) @ cab_mat
        # Drawer + handle box in cabinet_top local coords
        dx = np.maximum(0.0, np.abs(pts_cab[:, 0]) - 0.120)
        dy = np.maximum(0.0, np.maximum(-0.120 - pts_cab[:, 1], pts_cab[:, 1] - 0.105))
        dz = np.maximum(0.0, np.maximum(0.140 - pts_cab[:, 2], pts_cab[:, 2] - 0.232))
        return float(np.min(np.sqrt(dx * dx + dy * dy + dz * dz)))

    def _clearance_to_aabbs(self, pts_world: np.ndarray, aabbs) -> float:
        if not aabbs:
            return 1.0
        min_d = 1.0
        for _, mins, maxs in aabbs:
            dx = np.maximum(0.0, np.maximum(mins[0] - pts_world[:, 0], pts_world[:, 0] - maxs[0]))
            dy = np.maximum(0.0, np.maximum(mins[1] - pts_world[:, 1], pts_world[:, 1] - maxs[1]))
            dz = np.maximum(0.0, np.maximum(mins[2] - pts_world[:, 2], pts_world[:, 2] - maxs[2]))
            d = float(np.min(np.sqrt(dx * dx + dy * dy + dz * dz)))
            if d < min_d:
                min_d = d
        return min_d

    def _pick_staging_spot(self, env, st) -> np.ndarray:
        """Pick an open table spot close to robot and far from cabinet/obstacles for staging a far bowl."""
        aabbs = self._get_object_aabbs(env)
        cab_pos = st["cab_pos"]
        candidates = [
            np.array([-0.15, 0.18]),
            np.array([-0.18, 0.12]),
            np.array([-0.12, 0.20]),
            np.array([-0.22, 0.18]),
            np.array([-0.16, 0.05]),
        ]
        best_pt = candidates[0]
        best_score = -1e9
        for c in candidates:
            d_cab = float(np.linalg.norm(c - cab_pos[:2]))
            d_obs = 1.0
            for _, mins, maxs in aabbs:
                center_xy = 0.5 * (mins[:2] + maxs[:2])
                rad = 0.5 * float(np.linalg.norm(maxs[:2] - mins[:2]))
                d_obs = min(d_obs, float(np.linalg.norm(c - center_xy)) - rad)
            score = min(d_obs, 0.15) + 0.5 * min(d_cab, 0.35)
            if score > best_score:
                best_score = score
                best_pt = c
        return best_pt

    def _select_rim_grasp(self, env, st):
        bowl_pos = st["bowl_pos"]
        base_pos = st["base_pos"]
        cab_pos = st["cab_pos"]
        cab_mat = st["cab_mat"]
        aabbs = self._get_object_aabbs(env)

        radial = bowl_pos[:2] - base_pos[:2]
        bowl_r = float(np.linalg.norm(radial))
        u_radial = radial / (bowl_r + 1e-8)

        # Far-right displaced bowls (moved_level1..5): grab rim closest to robot with forward pitch
        if bowl_r > 0.77:
            self.rim_dir = np.array([-u_radial[0], -u_radial[1], 0.0])
            rim_r = bowl_r - self.BOWL_RIM_RADIUS
            frac = np.clip((rim_r - 0.70) / 0.18, 0.0, 1.0)
            self.grasp_pitch = float(np.radians(60.0 * frac))
            return

        # Normal workspace: search 16 rim directions x 3 lean angles with EXACT AABBs & wrist clearance
        best_score = -1e9
        best_choice = (np.array([0.0, 1.0, 0.0]), np.radians(25.0))

        for k in range(16):
            ang = k * (2.0 * np.pi / 16.0)
            d = np.array([np.cos(ang), np.sin(ang), 0.0])
            for lean_deg in (0.0, 22.0, 34.0):
                alpha = np.radians(lean_deg)
                R_cand = self._build_bowl_grasp_frame(d, alpha)
                z_off = self.BOWL_RIM_Z_OFFSET + 0.006 * np.sin(alpha)
                rim_p = bowl_pos + d * self.BOWL_RIM_RADIUS + np.array([0.0, 0.0, z_off])

                z_g = R_cand[:, 2]
                min_drawer_clr = 1.0
                min_obs_clr = 1.0
                # Check entire swept descent corridor from s=0 up to s=0.34m
                for s in (0.0, 0.04, 0.09, 0.15, 0.22, 0.30):
                    gp = rim_p - z_g * s
                    pts = self._gripper_sample_points(gp, R_cand)
                    min_drawer_clr = min(min_drawer_clr, self._clearance_to_drawer(pts, cab_pos, cab_mat))
                    min_obs_clr = min(min_obs_clr, self._clearance_to_aabbs(pts, aabbs))

                r_reach = float(np.linalg.norm(rim_p[:2] - base_pos[:2]))
                drawer_term = 12.0 * min(min_drawer_clr, 0.04) + (0.0 if min_drawer_clr > 0.015 else -3.0)
                obs_term = 12.0 * min(min_obs_clr, 0.04) + (0.0 if min_obs_clr > 0.015 else -3.0)
                lean_penalty = 0.05 * (lean_deg / 34.0)
                reach_penalty = 0.20 * r_reach
                # Prefer grasping from +Y or -X side so gripper stays clear of cabinet roof during placement
                place_bonus = 0.03 * d[1]

                score = drawer_term + obs_term - lean_penalty - reach_penalty + place_bonus
                if score > best_score:
                    best_score = score
                    best_choice = (d, alpha)

        self.rim_dir, self.grasp_pitch = best_choice

    def _get_bowl_frames_and_rim(self, env, st):
        bowl_pos = st["bowl_pos"]
        if self.rim_dir is None:
            self._select_rim_grasp(env, st)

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

        # Decide execution order at step 1:
        # If bowl is far right (bowl_x > 0.14), stage it first while drawer is CLOSED so link6
        # never hits the open drawer handle!
        if self.state == "INIT_DECIDE":
            if bowl_pos[0] > 0.14 and drawer_qpos > -0.05:
                self.staging_mode = True
                self.stage_xy = self._pick_staging_spot(env, st)
                self.rim_dir = None
                self._transition("PRE_BOWL")
            else:
                self.staging_mode = False
                self._transition("PRE_HANDLE")

        pitch = np.radians(25.0)
        z_handle = -np.cos(pitch) * pull_dir + np.sin(pitch) * np.array([0.0, 0.0, -1.0])
        R_handle = make_eef_frame(np.array([0.0, 0.0, -1.0]), z_handle)
        R_down = make_eef_frame(pull_dir, np.array([0.0, 0.0, -1.0]))

        safe_z = 1.32

        # ---------------- STAGE 1: OPEN TOP DRAWER ----------------
        if self.state == "PRE_HANDLE":
            target_pos = handle_pos + pull_dir * 0.085 + np.array([0.0, 0.0, 0.005])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_handle, eef_mat))
            if (pos_dist < 0.015 and ori_dist < 0.12) or self.state_steps >= 50:
                self._transition("APPROACH_HANDLE")
            return action

        elif self.state == "APPROACH_HANDLE":
            target_pos = handle_pos + pull_dir * 0.002
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0, kp_pos=7.0, max_pos_cmd=0.7
            )
            if np.linalg.norm(target_pos - eef_pos) < 0.010 or self.state_steps >= 45:
                self._transition("GRASP_HANDLE")
            return action

        elif self.state == "GRASP_HANDLE":
            target_pos = handle_pos + pull_dir * 0.002
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=5.0)
            if self.state_steps >= 12:
                self._transition("PULL_DRAWER")
            return action

        elif self.state == "PULL_DRAWER":
            target_pos = handle_pos + pull_dir * 0.075
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=7.0, max_pos_cmd=0.72
            )
            if drawer_qpos <= -0.148 or self.state_steps >= 65:
                if drawer_qpos > -0.11 and self.drawer_retries < 2:
                    self.drawer_retries += 1
                    self._transition("PRE_HANDLE")
                else:
                    self._transition("RELEASE_HANDLE")
            return action

        elif self.state == "RELEASE_HANDLE":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0)
            if self.state_steps >= 8:
                self._transition("RETRACT_HANDLE")
            return action

        elif self.state == "RETRACT_HANDLE":
            target_pos = handle_pos + pull_dir * 0.10 + np.array([0.0, 0.0, 0.22])
            target_pos[2] = max(target_pos[2], safe_z)
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_down, eef_mat))
            if (pos_dist < 0.035 and ori_dist < 0.20) or self.state_steps >= 30:
                self.rim_dir = None
                self.bowl_retries = 0
                self._transition("PRE_BOWL")
            return action

        # ---------------- STAGE 2: PICK BOWL ----------------
        R_grasp, R_place, rim_pos = self._get_bowl_frames_and_rim(env, st)

        if self.state == "PRE_BOWL":
            z_g = R_grasp[:, 2]
            if self.grasp_pitch > 0.05:
                step_back = min(0.22, (safe_z - rim_pos[2]) / max(-z_g[2], 0.45))
                target_pos = rim_pos - z_g * step_back
                target_pos[2] = max(target_pos[2], 1.18)
            else:
                target_pos = np.array([rim_pos[0], rim_pos[1], safe_z])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_grasp, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_grasp, eef_mat))
            if (pos_dist < 0.02 and ori_dist < 0.15) or self.state_steps >= 50:
                self._transition("DESCEND_BOWL")
            return action

        elif self.state == "DESCEND_BOWL":
            action = self._compute_action(
                eef_pos, eef_mat, rim_pos, R_grasp, gripper=-1.0, kp_pos=8.0, max_pos_cmd=0.8
            )
            if np.linalg.norm(rim_pos - eef_pos) < 0.010 or self.state_steps >= 50:
                self._transition("GRASP_BOWL")
            return action

        elif self.state == "GRASP_BOWL":
            action = self._compute_action(eef_pos, eef_mat, rim_pos, R_grasp, gripper=1.0, kp_pos=5.0)
            if self.state_steps >= 14:
                self.grasp_offset = bowl_pos - eef_pos
                self._transition("LIFT_BOWL")
            return action

        elif self.state == "LIFT_BOWL":
            lift_z = 1.24 if self.staging_mode else safe_z
            target_pos = np.array([min(eef_pos[0], 0.12), eef_pos[1], lift_z])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=8.0, max_pos_cmd=0.9
            )
            if eef_pos[2] >= lift_z - 0.04 or self.state_steps >= 35:
                if bowl_pos[2] < 0.955 and self.bowl_retries < 2:
                    self.bowl_retries += 1
                    self._transition("PRE_BOWL")
                else:
                    self.grasp_offset = bowl_pos - eef_pos
                    if self.staging_mode:
                        self._transition("MOVE_TO_STAGE")
                    else:
                        self._transition("MOVE_TO_DRAWER")
            return action

        # ---------------- OPTIONAL STAGING FOR FAR-RIGHT BOWLS ----------------
        elif self.state == "MOVE_TO_STAGE":
            live_offset = bowl_pos - eef_pos
            target_eef_xy = self.stage_xy - live_offset[:2]
            target_pos = np.array([target_eef_xy[0], target_eef_xy[1], 1.24])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=8.5, max_pos_cmd=0.9
            )
            if np.linalg.norm(target_pos[:2] - eef_pos[:2]) < 0.025 or self.state_steps >= 45:
                self._transition("LOWER_TO_STAGE")
            return action

        elif self.state == "LOWER_TO_STAGE":
            live_offset = bowl_pos - eef_pos
            desired_bowl_pos = np.array([self.stage_xy[0], self.stage_xy[1], 0.915])
            target_pos = desired_bowl_pos - live_offset
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=7.5, max_pos_cmd=0.8
            )
            if bowl_pos[2] <= 0.920 or self.state_steps >= 35:
                self._transition("RELEASE_STAGE")
            return action

        elif self.state == "RELEASE_STAGE":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_place, gripper=-1.0)
            if self.state_steps >= 8:
                self._transition("LIFT_FROM_STAGE")
            return action

        elif self.state == "LIFT_FROM_STAGE":
            target_pos = np.array([eef_pos[0], eef_pos[1], 1.22])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            if eef_pos[2] >= 1.18 or self.state_steps >= 22:
                self.staging_mode = False
                self.rim_dir = None
                self._transition("PRE_HANDLE")
            return action

        # ---------------- STAGE 3: PLACE BOWL INTO OPEN TOP DRAWER ----------------
        elif self.state == "MOVE_TO_DRAWER":
            live_offset = bowl_pos - eef_pos
            desired_bowl_xy = top_region_pos[:2] + pull_dir[:2] * 0.015
            target_eef_xy = desired_bowl_xy - live_offset[:2]
            target_pos = np.array([target_eef_xy[0], target_eef_xy[1], safe_z])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=8.5, max_pos_cmd=0.9
            )
            if np.linalg.norm(target_pos[:2] - eef_pos[:2]) < 0.018 or self.state_steps >= 55:
                self.grasp_offset = bowl_pos - eef_pos
                self._transition("LOWER_INTO_DRAWER")
            return action

        elif self.state == "LOWER_INTO_DRAWER":
            live_offset = bowl_pos - eef_pos
            desired_bowl_pos = top_region_pos + pull_dir * 0.015 + np.array([0.0, 0.0, 0.005])
            target_pos = desired_bowl_pos - live_offset
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=7.0, max_pos_cmd=0.7
            )
            if np.linalg.norm(desired_bowl_pos - bowl_pos) < 0.018 or self.state_steps >= 50:
                self._transition("RELEASE_BOWL")
            return action

        elif self.state == "RELEASE_BOWL":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_place, gripper=-1.0)
            if self.state_steps >= 12:
                self._transition("LIFT_DONE")
            return action

        else:  # LIFT_DONE
            target_pos = np.array([eef_pos[0], eef_pos[1], safe_z])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_place, gripper=-1.0)
            return action
