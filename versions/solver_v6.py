"""
Rule-based privileged-state solver for LIBERO-plus libero_goal:
Task: open_the_top_drawer_and_put_the_bowl_inside

Version: v6
Changes from v5:
1. Exact per-geom MuJoCo AABBs using actual mesh vertices (`mesh_vert`) and cylinder
   extents for ALL non-bowl objects AND fixtures (`objects_dict + fixtures_dict`),
   eliminating v5's bug where `max(geom_size)` inflated wine_bottle/plate into 21cm cubes
   and missed fixtures like `flat_stove_1` and the exact cabinet body/drawer geoms.
2. Exact `gripper0_hand_collision`, finger, `link7`, and `link6` sample points matching
   the verified MuJoCo geom poses in `grip_site` frame (including bottom of hand at hz=-0.024).
3. Automatic staging trigger: stage the bowl FIRST (while drawer is closed) whenever
   either `bowl_x > 0.14` OR no collision-free grasp (`clearance > 0.012m`) exists if the
   drawer were open. Dense 2D grid staging spot selector avoids ALL objects, fixtures
   (`flat_stove_1`, `wine_rack_1`), and the open-drawer swept footprint.
4. Deeper, tighter bowl rim descent (`BOWL_RIM_Z_OFFSET = 0.024`, `kp_pos=9.0`,
   `max_pos_cmd=0.9`, wait up to 65 steps until `< 0.008m`) to eliminate rim-slip
   on staged bowls (fixes v5's `moved_level3_sample3` failure).
5. On bowl grasp retry, re-selects rim grasp (blocking the previously failed direction)
   so retries explore alternative angles instead of repeating a stuck descent.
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


def exact_geom_aabb(sim, gid: int):
    """Exact world-frame AABB (lo, hi) for any MuJoCo geom (box, cylinder, mesh, sphere, capsule)."""
    gtype = int(sim.model.geom_type[gid])
    pos = sim.data.geom_xpos[gid]
    R = sim.data.geom_xmat[gid].reshape(3, 3)
    sz = sim.model.geom_size[gid]
    if gtype == 6:  # box
        ext = np.abs(R) @ sz
        return pos - ext, pos + ext
    elif gtype == 5 or gtype == 3:  # cylinder or capsule
        r, h = float(sz[0]), float(sz[1])
        ax = np.abs(R[:, 2])
        if gtype == 3:
            ext = ax * h + r
        else:
            ext = ax * h + r * np.sqrt(np.maximum(0.0, 1.0 - ax * ax))
        return pos - ext, pos + ext
    elif gtype == 7:  # mesh
        mid = int(sim.model.geom_dataid[gid])
        adr = int(sim.model.mesh_vertadr[mid])
        num = int(sim.model.mesh_vertnum[mid])
        verts = sim.model.mesh_vert[adr:adr + num]
        wverts = pos[None, :] + verts @ R.T
        return wverts.min(axis=0), wverts.max(axis=0)
    else:
        r = float(np.max(sz))
        return pos - r, pos + r


class TopDrawerBowlSolverV6:
    VERSION = "v6"

    HANDLE_LOCAL = np.array([-0.00278, -0.10161, 0.18393], dtype=np.float64)
    BOWL_RIM_RADIUS = 0.047
    BOWL_RIM_Z_OFFSET = 0.024

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "INIT_DECIDE"
        self.state_steps = 0
        self.total_steps = 0
        self.grasp_offset = None
        self.rim_dir = None
        self.grasp_pitch = 0.0
        self.failed_rim_dirs = []
        self.staging_mode = False
        self.stage_xy = np.array([-0.10, 0.22])
        self.drawer_retries = 0
        self.bowl_retries = 0
        self.state_history = ["INIT_DECIDE"]

    def _transition(self, new_state: str):
        self.state = new_state
        self.state_steps = 0
        self.state_history.append(new_state)

    def _get_scene_geom_boxes(self, env, simulate_drawer_open: bool = False):
        """
        Return vectorized (box_mins, box_maxs) of shape (B, 3) for ALL collision geoms
        belonging to non-bowl objects and fixtures.
        If simulate_drawer_open=True and drawer is currently closed, shifts `cabinet_top`
        geoms forward by +0.16m along pull_dir to preview open-drawer collisions.
        """
        sim = env.env.sim
        prefixes = tuple(
            nm + "_"
            for nm in list(env.env.objects_dict.keys()) + list(env.env.fixtures_dict.keys())
            if nm != "akita_black_bowl_1"
        )
        cab_top_bid = sim.model.body_name2id("wooden_cabinet_1_cabinet_top")
        drawer_qpos = float(sim.data.get_joint_qpos("wooden_cabinet_1_top_level"))
        cab_mat = sim.data.body_xmat[cab_top_bid].reshape(3, 3)
        pull_dir = cab_mat @ np.array([0.0, -1.0, 0.0])
        pull_dir /= np.linalg.norm(pull_dir)
        open_shift = pull_dir * max(0.0, 0.16 + drawer_qpos) if simulate_drawer_open else np.zeros(3)

        los = []
        his = []
        for gid in range(sim.model.ngeom):
            if sim.model.geom_contype[gid] <= 0:
                continue
            gname = sim.model.geom_id2name(gid)
            if not gname or not gname.startswith(prefixes):
                continue
            lo, hi = exact_geom_aabb(sim, gid)
            if simulate_drawer_open and sim.model.geom_bodyid[gid] == cab_top_bid:
                lo = lo + open_shift
                hi = hi + open_shift
            los.append(lo)
            his.append(hi)
        if not los:
            return np.zeros((0, 3)), np.zeros((0, 3))
        return np.array(los, dtype=np.float64), np.array(his, dtype=np.float64)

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
        """Sample points covering hand_collision, open fingers, link7, and link6 in grip_site frame."""
        pts_local = []
        # gripper0_hand_collision: rel_pos=[0,0,-0.073], extents x=±0.104, y=±0.032, z=[-0.122,-0.024]
        for hx in (-0.106, -0.053, 0.0, 0.053, 0.106):
            for hy in (-0.034, 0.034):
                for hz in (-0.122, -0.073, -0.024):
                    pts_local.append([hx, hy, hz])
        # Open fingers: rel_pos=[±0.051, 0, -0.021], tips down to +0.010
        for fx in (-0.056, 0.056):
            for fz in (-0.020, 0.008):
                pts_local.append([fx, 0.0, fz])
        # link7 & link6 above hand
        for wx in (-0.050, 0.0, 0.050):
            for wy in (-0.055, 0.055):
                pts_local.append([wx, wy, -0.170])
                pts_local.append([wx, wy, -0.230])
        pts_local = np.array(pts_local, dtype=np.float64)
        return grip_pos[None, :] + pts_local @ R_eef.T

    @staticmethod
    def _min_clearance_to_boxes(pts_world: np.ndarray, box_mins: np.ndarray, box_maxs: np.ndarray) -> float:
        """Exact Euclidean distance from point cloud (M,3) to union of AABBs (B,3)."""
        if box_mins.shape[0] == 0:
            return 1.0
        # pts: (M, 1, 3), boxes: (1, B, 3)
        dx = np.maximum(0.0, np.maximum(box_mins[None, :, 0] - pts_world[:, None, 0], pts_world[:, None, 0] - box_maxs[None, :, 0]))
        dy = np.maximum(0.0, np.maximum(box_mins[None, :, 1] - pts_world[:, None, 1], pts_world[:, None, 1] - box_maxs[None, :, 1]))
        dz = np.maximum(0.0, np.maximum(box_mins[None, :, 2] - pts_world[:, None, 2], pts_world[:, None, 2] - box_maxs[None, :, 2]))
        d2 = dx * dx + dy * dy + dz * dz
        return float(np.sqrt(np.min(d2)))

    def _pick_staging_spot(self, env, st) -> np.ndarray:
        """Grid-search a flat, obstacle-free, easily reachable table spot clear of ALL objects, fixtures & open drawer."""
        box_mins, box_maxs = self._get_scene_geom_boxes(env, simulate_drawer_open=True)
        # Keep only boxes overlapping z in [0.88, 1.25]
        mask = (box_maxs[:, 2] > 0.89) & (box_mins[:, 2] < 1.25)
        bmin2 = box_mins[mask, :2]
        bmax2 = box_maxs[mask, :2]

        base_xy = st["base_pos"][:2]
        best_pt = np.array([-0.10, 0.22])
        best_score = -1e9
        for x in np.linspace(-0.26, 0.08, 18):
            for y in np.linspace(-0.08, 0.28, 19):
                p = np.array([x, y])
                # Must be comfortably reachable with straight-down gripper (r < 0.74m)
                r = float(np.linalg.norm(p - base_xy))
                if r > 0.74 or r < 0.42:
                    continue
                if bmin2.shape[0] > 0:
                    dx = np.maximum(0.0, np.maximum(bmin2[:, 0] - x, x - bmax2[:, 0]))
                    dy = np.maximum(0.0, np.maximum(bmin2[:, 1] - y, y - bmax2[:, 1]))
                    d_obs = float(np.min(np.sqrt(dx * dx + dy * dy)))
                else:
                    d_obs = 1.0
                # Bowl outer radius is 0.055m; we want > 0.12m clearance from every obstacle/open-drawer
                score = min(d_obs, 0.18) - 0.15 * abs(r - 0.58)
                if score > best_score:
                    best_score = score
                    best_pt = p
        return best_pt

    def _evaluate_best_grasp(self, env, st, simulate_drawer_open: bool = False):
        """
        Evaluate 16 rim directions x 4 lean angles using exact per-geom AABBs.
        Returns (best_dir, best_alpha, best_clearance).
        """
        bowl_pos = st["bowl_pos"]
        base_pos = st["base_pos"]
        box_mins, box_maxs = self._get_scene_geom_boxes(env, simulate_drawer_open=simulate_drawer_open)

        radial = bowl_pos[:2] - base_pos[:2]
        bowl_r = float(np.linalg.norm(radial))
        u_radial = radial / (bowl_r + 1e-8)

        # Far-right displaced bowls: radial -u_radial rim with forward pitch
        if bowl_r > 0.77:
            d = np.array([-u_radial[0], -u_radial[1], 0.0])
            rim_r = bowl_r - self.BOWL_RIM_RADIUS
            frac = np.clip((rim_r - 0.70) / 0.18, 0.0, 1.0)
            alpha = float(np.radians(60.0 * frac))
            return d, alpha, 0.05

        best_score = -1e9
        best_choice = (np.array([0.0, 1.0, 0.0]), np.radians(22.0), 0.0)

        for k in range(16):
            ang = k * (2.0 * np.pi / 16.0)
            d = np.array([np.cos(ang), np.sin(ang), 0.0])
            # Penalize previously failed rim directions on retry
            retry_pen = 0.0
            for fd in self.failed_rim_dirs:
                if float(np.dot(d, fd)) > 0.85:
                    retry_pen = -2.0
                    break
            for lean_deg in (0.0, 18.0, 30.0, 40.0):
                alpha = np.radians(lean_deg)
                R_cand = self._build_bowl_grasp_frame(d, alpha)
                z_off = self.BOWL_RIM_Z_OFFSET + 0.005 * np.sin(alpha)
                rim_p = bowl_pos + d * self.BOWL_RIM_RADIUS + np.array([0.0, 0.0, z_off])

                z_g = R_cand[:, 2]
                min_clr = 1.0
                for s in (0.0, 0.03, 0.07, 0.12, 0.18, 0.25, 0.32):
                    gp = rim_p - z_g * s
                    pts = self._gripper_sample_points(gp, R_cand)
                    clr = self._min_clearance_to_boxes(pts, box_mins, box_maxs)
                    if clr < min_clr:
                        min_clr = clr
                    if min_clr <= 0.002:
                        break

                r_reach = float(np.linalg.norm(rim_p[:2] - base_pos[:2]))
                reach_pen = 0.25 * r_reach + (2.0 if r_reach > 0.78 else 0.0)
                clr_term = 20.0 * min(min_clr, 0.05) + (0.0 if min_clr > 0.014 else -4.0)
                lean_pen = 0.06 * (lean_deg / 40.0)
                place_bonus = 0.02 * d[1]

                score = clr_term - lean_pen - reach_pen + place_bonus + retry_pen
                if score > best_score:
                    best_score = score
                    best_choice = (d, alpha, min_clr)

        return best_choice

    def _select_rim_grasp(self, env, st):
        d, alpha, _ = self._evaluate_best_grasp(env, st, simulate_drawer_open=False)
        self.rim_dir = d
        self.grasp_pitch = alpha

    def _get_bowl_frames_and_rim(self, env, st):
        bowl_pos = st["bowl_pos"]
        if self.rim_dir is None:
            self._select_rim_grasp(env, st)

        rim_dir = self.rim_dir
        alpha = self.grasp_pitch

        R_grasp = self._build_bowl_grasp_frame(rim_dir, alpha)
        R_place = make_eef_frame(rim_dir, np.array([0.0, 0.0, -1.0]))

        z_off = self.BOWL_RIM_Z_OFFSET + 0.005 * np.sin(alpha)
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

        # Step 1 decision: should we stage the bowl BEFORE opening the drawer?
        # Trigger staging if:
        #   (a) bowl_x > 0.14 (far-right displaced bowl -> link6 would hit open drawer), OR
        #   (b) no collision-free grasp exists when drawer is open (best_clr < 0.012m).
        if self.state == "INIT_DECIDE":
            need_stage = False
            if drawer_qpos > -0.05:
                if bowl_pos[0] > 0.14:
                    need_stage = True
                else:
                    _, _, open_clr = self._evaluate_best_grasp(env, st, simulate_drawer_open=True)
                    if open_clr < 0.012:
                        need_stage = True
            if need_stage:
                self.staging_mode = True
                self.stage_xy = self._pick_staging_spot(env, st)
                self.rim_dir = None
                self.failed_rim_dirs = []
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
                eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0, kp_pos=7.5, max_pos_cmd=0.72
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
                self.failed_rim_dirs = []
                self.bowl_retries = 0
                self._transition("PRE_BOWL")
            return action

        # ---------------- STAGE 2: PICK BOWL ----------------
        R_grasp, R_place, rim_pos = self._get_bowl_frames_and_rim(env, st)

        if self.state == "PRE_BOWL":
            z_g = R_grasp[:, 2]
            if self.grasp_pitch > 0.05:
                step_back = min(0.24, (safe_z - rim_pos[2]) / max(-z_g[2], 0.45))
                target_pos = rim_pos - z_g * step_back
                target_pos[2] = max(target_pos[2], 1.18)
            else:
                target_pos = np.array([rim_pos[0], rim_pos[1], safe_z])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_grasp, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_grasp, eef_mat))
            if (pos_dist < 0.020 and ori_dist < 0.15) or self.state_steps >= 50:
                self._transition("DESCEND_BOWL")
            return action

        elif self.state == "DESCEND_BOWL":
            action = self._compute_action(
                eef_pos, eef_mat, rim_pos, R_grasp, gripper=-1.0, kp_pos=9.0, max_pos_cmd=0.90
            )
            if np.linalg.norm(rim_pos - eef_pos) < 0.008 or self.state_steps >= 65:
                self._transition("GRASP_BOWL")
            return action

        elif self.state == "GRASP_BOWL":
            action = self._compute_action(eef_pos, eef_mat, rim_pos, R_grasp, gripper=1.0, kp_pos=6.0)
            if self.state_steps >= 14:
                self.grasp_offset = bowl_pos - eef_pos
                self._transition("LIFT_BOWL")
            return action

        elif self.state == "LIFT_BOWL":
            lift_z = 1.24 if self.staging_mode else safe_z
            target_pos = np.array([min(eef_pos[0], 0.12), eef_pos[1], lift_z])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=8.5, max_pos_cmd=0.9
            )
            if eef_pos[2] >= lift_z - 0.04 or self.state_steps >= 35:
                if bowl_pos[2] < 0.96 and self.bowl_retries < 2:
                    self.bowl_retries += 1
                    if self.rim_dir is not None:
                        self.failed_rim_dirs.append(self.rim_dir.copy())
                    self.rim_dir = None
                    self._transition("PRE_BOWL")
                else:
                    self.grasp_offset = bowl_pos - eef_pos
                    if self.staging_mode:
                        self._transition("MOVE_TO_STAGE")
                    else:
                        self._transition("MOVE_TO_DRAWER")
            return action

        # ---------------- OPTIONAL STAGING ----------------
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
            desired_bowl_pos = np.array([self.stage_xy[0], self.stage_xy[1], 0.912])
            target_pos = desired_bowl_pos - live_offset
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=7.5, max_pos_cmd=0.8
            )
            if bowl_pos[2] <= 0.916 or self.state_steps >= 40:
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
                self.failed_rim_dirs = []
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
