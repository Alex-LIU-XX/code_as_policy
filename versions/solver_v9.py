"""
Rule-based privileged-state solver for LIBERO-plus libero_goal:
Task: open_the_top_drawer_and_put_the_bowl_inside

Version: v9
Changes from v8:
1. Rolled-wrist far-right rim grasp (`phi = 55 deg` toward horizontal `u_lat`):
   Diagnosed via 3D geometry: pitching `x_eef` vertically by alpha=55 deg drove the
   20.8cm-wide `gripper0_hand_collision` bar 7.4cm below `grip_site` into the tabletop
   and `plate_1`. Rolling `x_eef` 55 deg toward horizontal keeps `hand_collision` flat
   above the table while the fingers still cleanly straddle the front-left rim wall,
   gaining +5cm of clean reach across moved_level1..5.
2. `ESCAPE_INIT` startup state: if the perturbed robot initial pose (`Robot Initial States`,
   e.g. `initstate_434`) spawns in contact with or within 5cm of a fixture (`wine_rack_1`),
   lift straight up to `z = 1.32m` before beginning manipulation.
3. Gentle lift orientation: hold `R_grasp` during `LIFT_BOWL` so the bowl is lifted cleanly
   without rotational slip, then smoothly un-pitch to `R_place` during `MOVE_TO_STAGE` /
   `MOVE_TO_DRAWER` (`max_ori_cmd = 0.65`).
4. Extended `PRE_HANDLE` timeout (55 steps) for long transits from `+Y` staging spots.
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


class TopDrawerBowlSolverV9:
    VERSION = "v9"

    HANDLE_LOCAL = np.array([-0.00278, -0.10161, 0.18393], dtype=np.float64)
    BOWL_RIM_RADIUS = 0.047
    BOWL_RIM_Z_OFFSET = 0.024

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "INIT_CHECK"
        self.state_steps = 0
        self.total_steps = 0
        self.grasp_offset = None
        self.rim_dir = None
        self.grasp_pitch = 0.0
        self.grasp_R = None
        self.place_R = None
        self.escape_R = None
        self.failed_rim_dirs = []
        self.staging_mode = False
        self.stage_xy = np.array([-0.10, 0.22])
        self.drawer_retries = 0
        self.bowl_retries = 0
        self.state_history = ["INIT_CHECK"]

    def _transition(self, new_state: str):
        self.state = new_state
        self.state_steps = 0
        self.state_history.append(new_state)

    def _get_scene_geom_boxes(self, env, simulate_drawer_open: bool = False):
        """Return vectorized (box_mins, box_maxs) of shape (B, 3) for ALL non-bowl collision geoms."""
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
        kp_pos: float = 13.0,
        kp_ori: float = 5.0,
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

    def _build_bowl_grasp_frame(self, rim_dir: np.ndarray, alpha: float) -> np.ndarray:
        u_fwd = -rim_dir
        z_grasp = np.sin(alpha) * u_fwd + np.cos(alpha) * np.array([0.0, 0.0, -1.0])
        x_grasp = np.cos(alpha) * rim_dir + np.sin(alpha) * np.array([0.0, 0.0, -1.0])
        return make_eef_frame(x_grasp, z_grasp)

    def _gripper_sample_points(self, grip_pos: np.ndarray, R_eef: np.ndarray) -> np.ndarray:
        """Sample points covering hand_collision, open fingers, link7, and link6 in grip_site frame."""
        pts_local = []
        for hx in (-0.106, -0.053, 0.0, 0.053, 0.106):
            for hy in (-0.034, 0.034):
                for hz in (-0.122, -0.073, -0.024):
                    pts_local.append([hx, hy, hz])
        for fx in (-0.056, 0.056):
            for fz in (-0.020, 0.008):
                pts_local.append([fx, 0.0, fz])
        for wx in (-0.050, 0.0, 0.050):
            for wy in (-0.055, 0.055):
                pts_local.append([wx, wy, -0.170])
                pts_local.append([wx, wy, -0.230])
        pts_local = np.array(pts_local, dtype=np.float64)
        return grip_pos[None, :] + pts_local @ R_eef.T

    @staticmethod
    def _min_clearance_to_boxes(pts_world: np.ndarray, box_mins: np.ndarray, box_maxs: np.ndarray) -> float:
        if box_mins.shape[0] == 0:
            return 1.0
        dx = np.maximum(0.0, np.maximum(box_mins[None, :, 0] - pts_world[:, None, 0], pts_world[:, None, 0] - box_maxs[None, :, 0]))
        dy = np.maximum(0.0, np.maximum(box_mins[None, :, 1] - pts_world[:, None, 1], pts_world[:, None, 1] - box_maxs[None, :, 1]))
        dz = np.maximum(0.0, np.maximum(box_mins[None, :, 2] - pts_world[:, None, 2], pts_world[:, None, 2] - box_maxs[None, :, 2]))
        return float(np.sqrt(np.min(dx * dx + dy * dy + dz * dz)))

    def _pick_staging_spot(self, env, st) -> np.ndarray:
        """Grid-search a flat, obstacle-free, easily reachable table spot clear of ALL objects, fixtures & open drawer."""
        box_mins, box_maxs = self._get_scene_geom_boxes(env, simulate_drawer_open=True)
        mask = (box_maxs[:, 2] > 0.89) & (box_mins[:, 2] < 1.25)
        bmin2 = box_mins[mask, :2]
        bmax2 = box_maxs[mask, :2]

        base_xy = st["base_pos"][:2]
        best_pt = np.array([-0.10, 0.22])
        best_score = -1e9
        for x in np.linspace(-0.26, 0.08, 18):
            for y in np.linspace(-0.08, 0.28, 19):
                p = np.array([x, y])
                r = float(np.linalg.norm(p - base_xy))
                if r > 0.74 or r < 0.42:
                    continue
                if bmin2.shape[0] > 0:
                    dx = np.maximum(0.0, np.maximum(bmin2[:, 0] - x, x - bmax2[:, 0]))
                    dy = np.maximum(0.0, np.maximum(bmin2[:, 1] - y, y - bmax2[:, 1]))
                    d_obs = float(np.min(np.sqrt(dx * dx + dy * dy)))
                else:
                    d_obs = 1.0
                score = min(d_obs, 0.18) - 0.15 * abs(r - 0.58)
                if score > best_score:
                    best_score = score
                    best_pt = p
        return best_pt

    def _build_far_rolled_grasp(self, bowl_pos: np.ndarray, base_pos: np.ndarray, retry_idx: int = 0):
        """
        Rolled-wrist forward-pitched rim grasp for far-right bowls (bowl_r > 0.77m).
        Rolling x_eef by phi=55 deg toward horizontal u_lat keeps the 20.8cm hand_collision
        clear of the tabletop and plate_1 even at 55-60 deg forward pitch.
        """
        rad = bowl_pos[:2] - base_pos[:2]
        bowl_r = float(np.linalg.norm(rad))
        u_r = np.array([rad[0] / (bowl_r + 1e-8), rad[1] / (bowl_r + 1e-8), 0.0])
        u_lat = np.array([-u_r[1], u_r[0], 0.0])

        rim_r = bowl_r - self.BOWL_RIM_RADIUS
        alpha = float(np.radians(np.clip((rim_r - 0.68) / 0.22 * 56.0, 18.0, 60.0)))
        if retry_idx == 1:
            alpha = min(alpha + np.radians(5.0), np.radians(64.0))

        z_g = np.sin(alpha) * u_r + np.cos(alpha) * np.array([0.0, 0.0, -1.0])
        x_vert = -np.cos(alpha) * u_r - np.sin(alpha) * np.array([0.0, 0.0, 1.0])
        phi = np.radians(55.0 if retry_idx != 2 else -55.0)
        x_g = np.cos(phi) * x_vert + np.sin(phi) * u_lat
        R_grasp = make_eef_frame(x_g, z_g)

        if bowl_r > 0.93:
            # Extreme reach: minimize radial loss by grabbing almost pure -u_r rim
            sign = 1.0 if retry_idx != 2 else -1.0
            rim_dir = -0.96 * u_r + sign * 0.28 * u_lat
        else:
            sign = 1.0 if retry_idx != 2 else -1.0
            rim_dir = -0.85 * u_r + sign * 0.52 * u_lat
        rim_dir /= np.linalg.norm(rim_dir)

        # Straight-down placement frame aligned with horizontal finger projection (smooth un-pitch)
        x_place = np.array([x_g[0], x_g[1], 0.0])
        x_place /= (np.linalg.norm(x_place) + 1e-8)
        R_place = make_eef_frame(x_place, np.array([0.0, 0.0, -1.0]))
        return rim_dir, alpha, R_grasp, R_place

    def _evaluate_best_grasp(self, env, st, simulate_drawer_open: bool = False):
        bowl_pos = st["bowl_pos"]
        base_pos = st["base_pos"]
        box_mins, box_maxs = self._get_scene_geom_boxes(env, simulate_drawer_open=simulate_drawer_open)

        radial = bowl_pos[:2] - base_pos[:2]
        bowl_r = float(np.linalg.norm(radial))

        if bowl_r > 0.77:
            d, alpha, R_g, R_p = self._build_far_rolled_grasp(bowl_pos, base_pos, retry_idx=self.bowl_retries)
            return d, alpha, R_g, R_p, 0.05

        best_score = -1e9
        best_choice = (
            np.array([0.0, 1.0, 0.0]),
            np.radians(22.0),
            self._build_bowl_grasp_frame(np.array([0.0, 1.0, 0.0]), np.radians(22.0)),
            make_eef_frame(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])),
            0.0,
        )

        for k in range(16):
            ang = k * (2.0 * np.pi / 16.0)
            d = np.array([np.cos(ang), np.sin(ang), 0.0])
            retry_pen = 0.0
            for fd in self.failed_rim_dirs:
                if float(np.dot(d, fd)) > 0.85:
                    retry_pen = -2.0
                    break
            for lean_deg in (0.0, 18.0, 30.0, 40.0):
                alpha = np.radians(lean_deg)
                R_cand = self._build_bowl_grasp_frame(d, alpha)
                z_off = self.BOWL_RIM_Z_OFFSET + 0.008 * np.sin(alpha)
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
                    R_p = make_eef_frame(d, np.array([0.0, 0.0, -1.0]))
                    best_choice = (d, alpha, R_cand, R_p, min_clr)

        return best_choice

    def _select_rim_grasp(self, env, st):
        d, alpha, R_g, R_p, _ = self._evaluate_best_grasp(env, st, simulate_drawer_open=False)
        self.rim_dir = d
        self.grasp_pitch = alpha
        self.grasp_R = R_g
        self.place_R = R_p

    def _get_bowl_frames_and_rim(self, env, st):
        bowl_pos = st["bowl_pos"]
        if self.rim_dir is None or self.grasp_R is None:
            self._select_rim_grasp(env, st)

        rim_dir = self.rim_dir
        alpha = self.grasp_pitch
        R_grasp = self.grasp_R
        R_place = self.place_R

        # Rolled far-right grasp works best at z_off ~ 0.028m; vertical staged grasp at 0.024m
        bowl_r = float(np.linalg.norm(bowl_pos[:2] - st["base_pos"][:2]))
        if bowl_r > 0.77:
            z_off = 0.028
        else:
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

        # Step 0: Check if perturbed robot initial pose starts trapped inside/near an obstacle (e.g. wine_rack_1)
        if self.state == "INIT_CHECK":
            box_mins, box_maxs = self._get_scene_geom_boxes(env, simulate_drawer_open=False)
            pts = self._gripper_sample_points(eef_pos, eef_mat)
            init_clr = self._min_clearance_to_boxes(pts, box_mins, box_maxs)
            if init_clr < 0.025:
                self.escape_R = eef_mat.copy()
                self._transition("ESCAPE_INIT")
            else:
                self._transition("INIT_DECIDE")

        if self.state == "ESCAPE_INIT":
            # Pull straight up & slightly toward table center (+Y) to clear wine_rack_1 / fixtures
            target_pos = np.array([eef_pos[0], max(eef_pos[1], -0.08), 1.33])
            action = self._compute_action(eef_pos, eef_mat, target_pos, self.escape_R, gripper=-1.0)
            if eef_pos[2] >= 1.28 or self.state_steps >= 28:
                self._transition("INIT_DECIDE")
            return action

        if self.state == "INIT_DECIDE":
            need_stage = False
            if drawer_qpos > -0.05:
                if bowl_pos[0] > 0.14:
                    need_stage = True
                else:
                    _, _, _, _, open_clr = self._evaluate_best_grasp(env, st, simulate_drawer_open=True)
                    if open_clr < 0.035:
                        need_stage = True
            if need_stage:
                self.staging_mode = True
                self.stage_xy = self._pick_staging_spot(env, st)
                self.rim_dir = None
                self.grasp_R = None
                self.failed_rim_dirs = []
                self._transition("PRE_BOWL")
            else:
                self.staging_mode = False
                self._transition("PRE_HANDLE")

        pitch = np.radians(25.0)
        z_handle = -np.cos(pitch) * pull_dir + np.sin(pitch) * np.array([0.0, 0.0, -1.0])
        R_handle = make_eef_frame(np.array([0.0, 0.0, -1.0]), z_handle)
        R_down = make_eef_frame(pull_dir, np.array([0.0, 0.0, -1.0]))

        safe_z = 1.25
        stage_z = 1.13

        # ---------------- STAGE 1: OPEN TOP DRAWER ----------------
        if self.state == "PRE_HANDLE":
            target_pos = handle_pos + pull_dir * 0.080 + np.array([0.0, 0.0, 0.004])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_handle, eef_mat))
            if (pos_dist < 0.015 and ori_dist < 0.12) or self.state_steps >= 55:
                self._transition("APPROACH_HANDLE")
            return action

        elif self.state == "APPROACH_HANDLE":
            target_pos = handle_pos + pull_dir * 0.002
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0, kp_pos=10.5, max_pos_cmd=0.85
            )
            if np.linalg.norm(target_pos - eef_pos) < 0.010 or self.state_steps >= 35:
                self._transition("GRASP_HANDLE")
            return action

        elif self.state == "GRASP_HANDLE":
            target_pos = handle_pos + pull_dir * 0.002
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=7.0)
            if self.state_steps >= 8:
                self._transition("PULL_DRAWER")
            return action

        elif self.state == "PULL_DRAWER":
            target_pos = handle_pos + pull_dir * 0.12
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=9.5, max_pos_cmd=0.85
            )
            if drawer_qpos <= -0.150 or self.state_steps >= 55:
                if drawer_qpos > -0.11 and self.drawer_retries < 2:
                    self.drawer_retries += 1
                    self._transition("PRE_HANDLE")
                else:
                    self._transition("RELEASE_HANDLE")
            return action

        elif self.state == "RELEASE_HANDLE":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0)
            if self.state_steps >= 6:
                self._transition("RETRACT_HANDLE")
            return action

        elif self.state == "RETRACT_HANDLE":
            target_pos = handle_pos + pull_dir * 0.09 + np.array([0.0, 0.0, 0.18])
            target_pos[2] = max(target_pos[2], safe_z)
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_down, eef_mat))
            if (pos_dist < 0.035 and ori_dist < 0.22) or self.state_steps >= 24:
                self.rim_dir = None
                self.grasp_R = None
                self.failed_rim_dirs = []
                self.bowl_retries = 0
                self._transition("PRE_BOWL")
            return action

        # ---------------- STAGE 2: PICK BOWL ----------------
        R_grasp, R_place, rim_pos = self._get_bowl_frames_and_rim(env, st)

        if self.state == "PRE_BOWL":
            z_g = R_grasp[:, 2]
            top_z = stage_z if self.staging_mode else safe_z
            if self.grasp_pitch > 0.05:
                step_back = min(0.20, (top_z - rim_pos[2]) / max(-z_g[2], 0.45))
                target_pos = rim_pos - z_g * step_back
                target_pos[2] = max(target_pos[2], 1.10 if self.staging_mode else safe_z)
            else:
                target_pos = np.array([rim_pos[0], rim_pos[1], top_z])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_grasp, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_grasp, eef_mat))
            if (pos_dist < 0.022 and ori_dist < 0.16) or self.state_steps >= 38:
                self._transition("DESCEND_BOWL")
            return action

        elif self.state == "DESCEND_BOWL":
            action = self._compute_action(
                eef_pos, eef_mat, rim_pos, R_grasp, gripper=-1.0, kp_pos=11.5, max_pos_cmd=0.95
            )
            if np.linalg.norm(rim_pos - eef_pos) < 0.008 or self.state_steps >= 48:
                self._transition("GRASP_BOWL")
            return action

        elif self.state == "GRASP_BOWL":
            action = self._compute_action(eef_pos, eef_mat, rim_pos, R_grasp, gripper=1.0, kp_pos=7.0)
            if self.state_steps >= 12:
                self.grasp_offset = bowl_pos - eef_pos
                self._transition("LIFT_BOWL")
            return action

        elif self.state == "LIFT_BOWL":
            lift_z = stage_z if self.staging_mode else safe_z
            target_pos = np.array([min(eef_pos[0], 0.12), eef_pos[1], lift_z])
            # Hold R_grasp during lift to avoid twisting bowl out of rim grasp!
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_grasp, gripper=1.0, kp_pos=12.0, max_pos_cmd=1.0
            )
            if eef_pos[2] >= lift_z - 0.035 or self.state_steps >= 28:
                if bowl_pos[2] < 0.955 and self.bowl_retries < 2:
                    self.bowl_retries += 1
                    if self.rim_dir is not None:
                        self.failed_rim_dirs.append(self.rim_dir.copy())
                    self.rim_dir = None
                    self.grasp_R = None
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
            target_pos = np.array([target_eef_xy[0], target_eef_xy[1], stage_z])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=11.0, kp_ori=3.5, max_pos_cmd=0.95, max_ori_cmd=0.65
            )
            if np.linalg.norm(target_pos[:2] - eef_pos[:2]) < 0.025 or self.state_steps >= 38:
                self._transition("LOWER_TO_STAGE")
            return action

        elif self.state == "LOWER_TO_STAGE":
            live_offset = bowl_pos - eef_pos
            desired_bowl_pos = np.array([self.stage_xy[0], self.stage_xy[1], 0.912])
            target_pos = desired_bowl_pos - live_offset
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=11.0, max_pos_cmd=0.95
            )
            if bowl_pos[2] <= 0.916 or self.state_steps >= 30:
                self._transition("RELEASE_STAGE")
            return action

        elif self.state == "RELEASE_STAGE":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_place, gripper=-1.0)
            if self.state_steps >= 6:
                self._transition("LIFT_FROM_STAGE")
            return action

        elif self.state == "LIFT_FROM_STAGE":
            target_pos = np.array([eef_pos[0], eef_pos[1], 1.12])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            if eef_pos[2] >= 1.09 or self.state_steps >= 16:
                self.staging_mode = False
                self.rim_dir = None
                self.grasp_R = None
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
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=12.0, kp_ori=4.0, max_pos_cmd=1.0, max_ori_cmd=0.75
            )
            if np.linalg.norm(target_pos[:2] - eef_pos[:2]) < 0.022 or self.state_steps >= 40:
                self.grasp_offset = bowl_pos - eef_pos
                self._transition("LOWER_INTO_DRAWER")
            return action

        elif self.state == "LOWER_INTO_DRAWER":
            live_offset = bowl_pos - eef_pos
            desired_bowl_pos = top_region_pos + pull_dir * 0.015 + np.array([0.0, 0.0, 0.005])
            target_pos = desired_bowl_pos - live_offset
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=10.0, max_pos_cmd=0.85
            )
            if np.linalg.norm(desired_bowl_pos - bowl_pos) < 0.020 or self.state_steps >= 40:
                self._transition("RELEASE_BOWL")
            return action

        elif self.state == "RELEASE_BOWL":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_place, gripper=-1.0)
            if self.state_steps >= 8:
                self._transition("LIFT_DONE")
            return action

        else:  # LIFT_DONE
            target_pos = np.array([eef_pos[0], eef_pos[1], safe_z])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_place, gripper=-1.0)
            return action
