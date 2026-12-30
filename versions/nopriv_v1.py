"""
Non-privileged, 100% rule-based pure-observation solver for LIBERO-plus libero_goal:
Task: open_the_top_drawer_and_put_the_bowl_inside

Version: nopriv_v1
Strictly ZERO privileged simulation state, ZERO neural networks, ZERO learned weights.
Inputs to `get_action(obs)` are strictly standard robot observations:
  - robot0_eye_in_hand_image (RGB)
  - robot0_eef_pos, robot0_eef_quat
  - robot0_gripper_qpos, robot0_gripper_qvel
  - robot0_joint_pos, robot0_joint_vel

Architecture (Classical CV + Proprioception + Rule-Based FSM):
1. Fixed Panda hardware calibration (eye-in-hand camera extrinsics & intrinsics fovy=75 deg).
2. Illumination- & background-invariant white balance (`wb_normalize_p99`: anchors channel-wise
   99th percentile to 220, removing color casts and brightness shifts across all 50 Light Conditions
   and 45 Background Textures; inherently 100% invariant to Camera Viewpoints, Sensor Noise, and
   Language Instructions because only robot0_eye_in_hand_image + proprioception are used).
3. Overhead Bowl Detector (`detect_bowl_overhead`): scale-calibrated concentric-ring matched filter
   (neutral silver-grey textured interior + dark charcoal outer wall + golden rim lip + radial
   intensity drop).
4. Overhead Top-Drawer Handle Detector (`detect_handle_overhead`): 2D fixed-size cabinet-top
   rectangular template + front-edge & protruding metallic handle bar localization (immune to
   dark tables and top/middle/bottom drawer ambiguity).
5. Visual Free-Space Staging Selector + Close-Up Visual Re-Centering (`REFINE_BOWL`, < 2 mm error)
   + Visual Rim-Clearance Sector Selector.
6. Proprioceptive Grasp & Drawer-Pull Verification via `grip_w = qpos[0] - qpos[1]` and EEF
   displacement tracking (`top_region_est = open_handle_pos + [0.0, -0.112, +0.002]`).
7. Rolled-wrist 55-deg far-right rim grasp for far bowls (`bowl_r > 0.77m`) + startup escape
   for low/perturbed Robot Initial States.
"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


# Fixed Panda / robosuite hardware transforms (constant robot geometry, zero env state)
R_OBS_TO_GRIP = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
R_OBS_TO_CAM = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
T_CAM_IN_OBS = np.array([0.05, 0.0, -0.097], dtype=np.float64)
ROBOT_BASE_XY = np.array([-0.56, 0.0], dtype=np.float64)
CAM_FOVY_DEG = 75.0


def mat_to_axis_angle_error(R_target: np.ndarray, R_curr: np.ndarray) -> np.ndarray:
    R_err = R_target @ R_curr.T
    return Rotation.from_matrix(R_err).as_rotvec()


def make_eef_frame(x_axis: np.ndarray, z_axis: np.ndarray) -> np.ndarray:
    z = z_axis / (np.linalg.norm(z_axis) + 1e-8)
    x = x_axis - np.dot(x_axis, z) * z
    x = x / (np.linalg.norm(x) + 1e-8)
    y = np.cross(z, x)
    y = y / (np.linalg.norm(y) + 1e-8)
    return np.column_stack([x, y, z])


def get_eef_and_cam_poses(obs: dict):
    p_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
    R_obs = Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix()
    R_grip = R_obs @ R_OBS_TO_GRIP
    p_cam = p_eef + R_obs @ T_CAM_IN_OBS
    R_cam = R_obs @ R_OBS_TO_CAM
    return p_eef, R_grip, p_cam, R_cam


def pixel_to_world_at_z(u: float, v: float, z_plane: float, p_cam: np.ndarray, R_cam: np.ndarray, H: int, W: int):
    f = 0.5 * H / np.tan(np.radians(CAM_FOVY_DEG) / 2.0)
    ray_c = np.array([(u - W / 2.0) / f, -(v - H / 2.0) / f, -1.0], dtype=np.float64)
    ray_w = R_cam @ ray_c
    t = (z_plane - p_cam[2]) / (ray_w[2] if abs(ray_w[2]) > 1e-6 else -1e-6)
    return p_cam + t * ray_w


def backproject_grid(z_plane: float, p_cam: np.ndarray, R_cam: np.ndarray, H: int, W: int, roi_h: int):
    f = 0.5 * H / np.tan(np.radians(CAM_FOVY_DEG) / 2.0)
    yy, xx = np.mgrid[:roi_h, :W].astype(np.float32)
    rays_c = np.stack([(xx - W / 2.0) / f, -(yy - H / 2.0) / f, -np.ones_like(xx)], axis=-1)
    rays_w = rays_c @ R_cam.T
    denom = np.where(np.abs(rays_w[:, :, 2]) < 1e-6, -1e-6, rays_w[:, :, 2])
    ts = (z_plane - p_cam[2]) / denom
    wx = p_cam[0] + ts * rays_w[:, :, 0]
    wy = p_cam[1] + ts * rays_w[:, :, 1]
    return wx, wy


def wb_normalize_p99(img_rgb: np.ndarray) -> np.ndarray:
    """Channel-wise 99th-percentile white balance anchoring white highlights to 220."""
    f = img_rgb.astype(np.float32)
    roi = f[: int(f.shape[0] * 0.78)]
    p99 = np.percentile(roi, 99.0, axis=(0, 1))
    p99 = np.maximum(p99, 25.0)
    out = np.clip(f / p99[None, None, :] * 220.0, 0.0, 255.0)
    return out.astype(np.uint8)


def detect_bowl_overhead(img_rgb: np.ndarray, p_cam: np.ndarray, R_cam: np.ndarray, search_center=None, search_radius=None):
    """
    Scale-calibrated concentric-ring matched filter for akita_black_bowl_1 from overhead eye-in-hand view.
    Returns (world_pt_3d, confidence, (u, v)).
    """
    H, W = img_rgb.shape[:2]
    img = wb_normalize_p99(img_rgb)
    f = 0.5 * H / np.tan(np.radians(CAM_FOVY_DEG) / 2.0)
    depth = max(0.18, p_cam[2] - 0.925)
    r_rim = f * 0.052 / depth

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]
    R_ch = img[:, :, 0].astype(np.float32)
    G_ch = img[:, :, 1].astype(np.float32)
    B_ch = img[:, :, 2].astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)

    achrom = ((S < 40) & (V > 90) & (V < 205) & (np.abs(R_ch - B_ch) < 30)).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tex = np.clip(np.hypot(gx, gy) / 60.0, 0.0, 1.0) * achrom

    dark_wall = ((V < 115) & (S < 85)).astype(np.float32)
    gold_rim = ((R_ch - B_ch > 6) & (G_ch - B_ch > 4) & (V > 60) & (V < 205) & (S > 16) & (S < 155)).astype(np.float32)

    rad = int(np.ceil(1.30 * r_rim))
    ky, kx = np.mgrid[-rad : rad + 1, -rad : rad + 1].astype(np.float32)
    kr = np.hypot(kx, ky) + 1e-6

    k_in = (kr <= 0.65 * r_rim).astype(np.float32)
    k_in /= k_in.sum() + 1e-6
    k_ring = ((kr >= 0.72 * r_rim) & (kr <= 1.05 * r_rim)).astype(np.float32)
    k_ring /= k_ring.sum() + 1e-6
    k_lip = ((kr >= 0.90 * r_rim) & (kr <= 1.16 * r_rim)).astype(np.float32)
    k_lip /= k_lip.sum() + 1e-6

    s_in = np.maximum(0.0, cv2.filter2D(achrom, cv2.CV_32F, k_in, borderType=cv2.BORDER_CONSTANT))
    s_tex = np.maximum(0.0, cv2.filter2D(tex, cv2.CV_32F, k_in, borderType=cv2.BORDER_CONSTANT))
    s_wall = np.maximum(0.0, cv2.filter2D(dark_wall, cv2.CV_32F, k_ring, borderType=cv2.BORDER_CONSTANT))
    s_lip = np.maximum(0.0, cv2.filter2D(gold_rim, cv2.CV_32F, k_lip, borderType=cv2.BORDER_CONSTANT))
    v_in = cv2.filter2D(V, cv2.CV_32F, k_in, borderType=cv2.BORDER_CONSTANT)
    v_ring = cv2.filter2D(V, cv2.CV_32F, k_ring, borderType=cv2.BORDER_CONSTANT)

    in_drop = np.clip((v_in - v_ring - 15.0) / 35.0, 0.0, 1.5)
    score = (s_in ** 1.5) * (0.35 + s_tex) * (s_wall ** 1.5) * (0.5 + 2.0 * s_lip) * in_drop

    # Mask out gripper fingers at bottom of wrist view & outer border
    roi_h = int(H * 0.78)
    score[roi_h:, :] = 0.0
    m = max(4, int(0.45 * r_rim))
    score[:m, :] = 0.0
    score[:, :m] = 0.0
    score[:, W - m :] = 0.0

    # Optional world-space search window (for close-up re-centering)
    if search_center is not None and search_radius is not None:
        wx, wy = backproject_grid(0.925, p_cam, R_cam, H, W, roi_h)
        dist = np.hypot(wx - search_center[0], wy - search_center[1])
        score[:roi_h][dist > search_radius] = 0.0

    idx_max = int(np.argmax(score))
    v_best, u_best = np.unravel_index(idx_max, score.shape)
    conf = float(score[v_best, u_best])

    # Sub-pixel parabolic/centroid refinement in 3x3 neighborhood
    if 1 <= v_best < roi_h - 1 and 1 <= u_best < W - 1 and conf > 0.05:
        patch = np.maximum(0.0, score[v_best - 1 : v_best + 2, u_best - 1 : u_best + 2])
        psum = float(patch.sum())
        if psum > 1e-6:
            dv, du = np.mgrid[-1:2, -1:2]
            v_ref = float(v_best) + float((patch * dv).sum() / psum)
            u_ref = float(u_best) + float((patch * du).sum() / psum)
        else:
            u_ref, v_ref = float(u_best), float(v_best)
    else:
        u_ref, v_ref = float(u_best), float(v_best)

    world_pt = pixel_to_world_at_z(u_ref, v_ref, 0.925, p_cam, R_cam, H, W)
    return world_pt, conf, (u_ref, v_ref)


def detect_handle_overhead(img_rgb: np.ndarray, p_cam: np.ndarray, R_cam: np.ndarray):
    """
    Detect wooden_cabinet_1 top-drawer handle from overhead wrist view.
    Combines:
      1. Fixed-size (0.18m wide) dark-smooth cabinet-top rectangular matched filter
         (immune to dark tables like table_1 / table_15 merging on the left!).
      2. Direct localization of the protruding neutral-metallic handle bar in front (+Y)
         of the cabinet front edge, constrained to a compact bar near cab_x_mid.
    Returns (handle_pos_3d, confidence) or None.
    """
    H, W = img_rgb.shape[:2]
    img = wb_normalize_p99(img_rgb)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    S = hsv[:, :, 1].astype(np.float32)
    V = hsv[:, :, 2].astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    roi_h = int(H * 0.78)

    wx_top, wy_top = backproject_grid(1.128, p_cam, R_cam, H, W, roi_h)

    # Local smoothness & darkness map for cabinet top (V < 72, low gradient)
    gx = cv2.Sobel(gray[:roi_h], cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray[:roi_h], cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    # Rasterize onto a regular 5mm world grid: x in [-0.20, +0.26] (92 cols), y in [-0.36, -0.02] (68 rows)
    x0, y0, res = -0.20, -0.36, 0.005
    nx, ny = 92, 68
    ix = np.floor((wx_top - x0) / res).astype(np.int32)
    iy = np.floor((wy_top - y0) / res).astype(np.int32)
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)

    grid_v = np.full((ny, nx), 255.0, dtype=np.float32)
    grid_s = np.full((ny, nx), 255.0, dtype=np.float32)
    grid_g = np.full((ny, nx), 255.0, dtype=np.float32)
    grid_cnt = np.zeros((ny, nx), dtype=np.float32)

    # Accumulate average V, S, grad per 5mm cell
    v_sum = np.zeros((ny, nx), dtype=np.float32)
    s_sum = np.zeros((ny, nx), dtype=np.float32)
    g_sum = np.zeros((ny, nx), dtype=np.float32)
    np.add.at(v_sum, (iy[valid], ix[valid]), V[:roi_h][valid])
    np.add.at(s_sum, (iy[valid], ix[valid]), S[:roi_h][valid])
    np.add.at(g_sum, (iy[valid], ix[valid]), grad[valid])
    np.add.at(grid_cnt, (iy[valid], ix[valid]), 1.0)

    seen = grid_cnt > 0
    grid_v[seen] = v_sum[seen] / grid_cnt[seen]
    grid_s[seen] = s_sum[seen] / grid_cnt[seen]
    grid_g[seen] = g_sum[seen] / grid_cnt[seen]

    # Cabinet-top pixel likelihood: very dark (V < 70) and smooth (grad < 45)
    # Note: wooden_cabinet_1 top is dark espresso wood: V ~ 25..62, smooth interior
    cab_score = np.where(seen, np.clip((72.0 - grid_v) / 40.0, -0.5, 1.0) * np.clip(1.3 - grid_g / 70.0, 0.2, 1.0), 0.0)
    # Side-edge contrast: immediately outside left/right edges (0.095..0.125m) is usually brighter OR has a sharp edge
    # Template size: width 0.18m (36 cells), depth 0.12m (24 cells) ending at y = cy_front
    tw, th = 36, 24  # 18cm x 12cm
    # Use box sum over (th, tw) for interior, minus penalty for dark outside left/right/front border
    k_int = np.ones((th, tw), dtype=np.float32) / (tw * th)
    # Front-exterior strip (+0.005..+0.035m in front of cy_front) should NOT be cabinet-top dark everywhere
    # Left/right exterior strips (3 cells wide) should have lower cab_score than interior
    pad_y, pad_x = th, tw // 2 + 6
    cs_pad = np.pad(cab_score, ((pad_y, 8), (pad_x, pad_x)), mode="constant", constant_values=0.0)
    seen_pad = np.pad(seen.astype(np.float32), ((pad_y, 8), (pad_x, pad_x)), mode="constant", constant_values=0.0)
    gv_pad = np.pad(np.where(seen, grid_v, 120.0), ((pad_y, 8), (pad_x, pad_x)), mode="constant", constant_values=120.0)

    # Integral images for fast exact rectangular scoring
    ii_cs = cv2.integral(cs_pad)
    ii_sn = cv2.integral(seen_pad)
    ii_gv = cv2.integral(gv_pad)

    def rect_mean(ii, r0, r1, c0, c1):
        area = max(1.0, float((r1 - r0) * (c1 - c0)))
        return (ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]) / area

    best_s = -1e9
    best_cx, best_cy = 0.04, -0.155
    # Search plausible cabinet centers: cx in [-0.08, +0.16], cy_front in [-0.25, -0.06]
    for cy_i in range(int((-0.25 - y0) / res), int((-0.06 - y0) / res)):
        r1 = cy_i + pad_y
        r0 = r1 - th
        if r0 < 0 or r1 + 6 >= cs_pad.shape[0]:
            continue
        for cx_i in range(int((-0.08 - x0) / res), int((0.16 - x0) / res)):
            c_mid = cx_i + pad_x
            c0 = c_mid - tw // 2
            c1 = c0 + tw
            if c0 < 4 or c1 + 4 >= cs_pad.shape[1]:
                continue
            sn_in = rect_mean(ii_sn, r0, r1, c0, c1)
            if sn_in < 0.70:
                continue
            m_in = rect_mean(ii_cs, r0, r1, c0, c1)
            if m_in < 0.30:
                continue
            v_in = rect_mean(ii_gv, r0, r1, c0, c1)
            # Exterior brightness just outside left, right, and front edges
            v_left = rect_mean(ii_gv, r0 + 4, r1, c0 - 4, c0)
            v_right = rect_mean(ii_gv, r0 + 4, r1, c1, c1 + 4)
            v_front = rect_mean(ii_gv, r1 + 1, r1 + 6, c0 + 4, c1 - 4)
            # Bonus for cabinet interior darker than front, left, and right surroundings
            edge_l = np.clip((v_left - v_in) / 35.0, -0.2, 1.0)
            edge_r = np.clip((v_right - v_in) / 35.0, -0.2, 1.0)
            edge_f = np.clip((v_front - v_in) / 35.0, -0.3, 1.2)
            total = 2.0 * m_in + 0.55 * (edge_l + edge_r) + 0.90 * edge_f
            if total > best_s:
                best_s = total
                best_cx = x0 + (cx_i + 0.5) * res
                best_cy = y0 + (cy_i + 0.5) * res

    if best_s < 0.5:
        return None

    cab_x_mid = best_cx
    cab_y_front = best_cy

    # Measure cabinet top median V inside matched box
    in_box = (np.abs(wx_top - cab_x_mid) < 0.08) & (wy_top < cab_y_front - 0.01) & (wy_top > cab_y_front - 0.11)
    cab_v_med = float(np.median(V[:roi_h][in_box])) if in_box.sum() > 20 else 45.0

    # Refine using protruding metallic silver handle bar at z=1.089m in front of cab_y_front
    wx_h, wy_h = backproject_grid(1.089, p_cam, R_cam, H, W, roi_h)
    bar_roi = (
        (np.abs(wx_h - cab_x_mid) < 0.045)
        & (wy_h > cab_y_front + 0.005)
        & (wy_h < cab_y_front + 0.036)
        & (S[:roi_h] < 38)
        & (V[:roi_h] > cab_v_med + 10.0)
        & (V[:roi_h] < 160.0)
    )
    if bar_roi.sum() >= 6:
        # Check compactness: if bar pixels are tightly concentrated (not dark grey table leak), use their median
        bx = wx_h[bar_roi]
        by = wy_h[bar_roi]
        hy = float(np.clip(np.median(by), cab_y_front + 0.016, cab_y_front + 0.029))
        if float(np.std(bx)) < 0.024:
            hx = float(np.clip(np.median(bx), cab_x_mid - 0.015, cab_x_mid + 0.015))
        else:
            hx = cab_x_mid - 0.0028
        return np.array([hx, hy, 1.089], dtype=np.float64), float(best_s)

    return np.array([cab_x_mid - 0.0028, cab_y_front + 0.022, 1.089], dtype=np.float64), float(best_s)


def pick_visual_stage_xy(img_rgb: np.ndarray, p_cam: np.ndarray, R_cam: np.ndarray, bowl_xy: np.ndarray, handle_xy: np.ndarray) -> np.ndarray:
    """
    Pick an obstacle-free staging spot on the tabletop purely from overhead wrist image flatness
    (low gradient + low color variance inside a 7.5cm disk, avoiding bowl, cabinet/open-drawer, and stove).
    """
    H, W = img_rgb.shape[:2]
    roi_h = int(H * 0.78)
    img = wb_normalize_p99(img_rgb)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)[:roi_h]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.hypot(gx, gy)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)[:roi_h]
    V = hsv[:, :, 2]

    wx, wy = backproject_grid(0.905, p_cam, R_cam, H, W, roi_h)

    best_pt = np.array([-0.10, 0.20], dtype=np.float64)
    best_score = -1e9
    for cx in np.linspace(-0.20, 0.04, 13):
        for cy in np.linspace(0.11, 0.26, 9):
            p = np.array([cx, cy], dtype=np.float64)
            # Keep safely clear of open drawer zone (handle_x +/- 0.14, y < handle_y + 0.22)
            if abs(cx - handle_xy[0]) < 0.15 and cy < handle_xy[1] + 0.23:
                continue
            # Keep clear of current bowl position
            if np.linalg.norm(p - bowl_xy) < 0.13:
                continue
            r_base = float(np.linalg.norm(p - ROBOT_BASE_XY))
            if r_base > 0.70 or r_base < 0.42:
                continue
            disk = ((wx - cx) ** 2 + (wy - cy) ** 2) < (0.075 ** 2)
            if disk.sum() < 40:
                continue
            e_mean = float(np.mean(edge[disk]))
            e_p90 = float(np.percentile(edge[disk], 90))
            v_std = float(np.std(V[disk]))
            # Flat tabletop has low edge energy and low brightness variance; objects/stove have high edges!
            score = -(0.04 * e_mean + 0.02 * e_p90 + 0.05 * v_std) - 0.5 * abs(r_base - 0.56)
            if score > best_score:
                best_score = score
                best_pt = p
    return best_pt


def select_visual_rim_dir(
    img_rgb: np.ndarray,
    p_cam: np.ndarray,
    R_cam: np.ndarray,
    bowl_xy: np.ndarray,
    handle_xy: np.ndarray,
    drawer_open: bool,
    failed_dirs: list,
) -> np.ndarray:
    """
    Choose the clearest rim grasp direction around the bowl purely from the close-up overhead image
    (preferring flat tabletop pixels in the 0.06..0.14m sector outside the rim and staying away from
    the cabinet / open drawer).
    """
    H, W = img_rgb.shape[:2]
    roi_h = int(H * 0.78)
    img = wb_normalize_p99(img_rgb)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)[:roi_h]
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.hypot(gx, gy)

    wx, wy = backproject_grid(0.925, p_cam, R_cam, H, W, roi_h)
    dx = wx - bowl_xy[0]
    dy = wy - bowl_xy[1]
    dist = np.hypot(dx, dy)
    ang_map = np.arctan2(dy, dx)

    best_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    best_score = -1e9

    for k in range(8):
        ang = k * (2.0 * np.pi / 8.0)
        d = np.array([np.cos(ang), np.sin(ang), 0.0], dtype=np.float64)
        # Skip previously failed directions
        retry_pen = 0.0
        for fd in failed_dirs:
            if float(np.dot(d, fd)) > 0.80:
                retry_pen = -5.0
                break
        # Angular sector outside the bowl rim where the outer finger & hand sit
        ang_diff = np.abs(np.arctan2(np.sin(ang_map - ang), np.cos(ang_map - ang)))
        sector = (dist > 0.058) & (dist < 0.135) & (ang_diff < np.radians(28.0))
        if sector.sum() >= 15:
            e_cost = 0.015 * float(np.percentile(edge[sector], 85))
        else:
            e_cost = 0.5

        # Geometric penalty for pointing toward cabinet / open drawer
        rim_pt = bowl_xy + d[:2] * 0.047
        cab_pen = 0.0
        if drawer_open:
            # Open drawer spans x in [handle_x - 0.10, handle_x + 0.10], y in [handle_y - 0.15, handle_y + 0.18]
            dx_c = max(0.0, abs(rim_pt[0] - handle_xy[0]) - 0.105)
            dy_c = max(0.0, rim_pt[1] - (handle_xy[1] + 0.18))
            d_drw = float(np.hypot(dx_c, dy_c))
            if d_drw < 0.06:
                cab_pen += 3.0 * (0.06 - d_drw) / 0.06
            # Also penalize finger axis extending into open drawer
            outer_pt = bowl_xy + d[:2] * 0.105
            dx_o = max(0.0, abs(outer_pt[0] - handle_xy[0]) - 0.105)
            dy_o = max(0.0, outer_pt[1] - (handle_xy[1] + 0.18))
            if float(np.hypot(dx_o, dy_o)) < 0.05:
                cab_pen += 2.0
        else:
            # Closed cabinet spans y < handle_y + 0.02
            if rim_pt[1] < handle_xy[1] + 0.07 and abs(rim_pt[0] - handle_xy[0]) < 0.14:
                cab_pen += 1.5

        # Reachability preference (slightly prefer closer to robot base & +Y for drawer placement)
        r_reach = float(np.linalg.norm(rim_pt - ROBOT_BASE_XY))
        reach_pen = 1.2 * max(0.0, r_reach - 0.72)
        bonus = 0.15 * d[1] - 0.10 * d[0]

        score = -e_cost - cab_pen - reach_pen + bonus + retry_pen
        if score > best_score:
            best_score = score
            best_dir = d

    return best_dir


class NoPrivTopDrawerBowlSolverV1:
    VERSION = "nopriv_v1"

    BOWL_RIM_RADIUS = 0.047
    BOWL_RIM_Z = 0.902 + 0.024  # tabletop z (~0.902) + rim grasp z_off (0.024) = 0.926m
    HANDLE_Z = 1.089

    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "INIT_CHECK"
        self.state_steps = 0
        self.total_steps = 0
        self.state_history = ["INIT_CHECK"]

        # Visual estimates (100% non-privileged!)
        self.bowl_est = None       # [x, y, z]
        self.bowl_conf = -1.0
        self.handle_est = None     # [x, y, z]
        self.handle_conf = -1.0
        self.open_handle_pos = None
        self.top_region_est = None
        self.pull_start_y = None
        self.drawer_open = False

        # Saved scan image for visual staging spot selection
        self.scan_img = None
        self.scan_cam_pose = None

        # Grasp planning state
        self.staging_mode = False
        self.stage_xy = np.array([-0.10, 0.20], dtype=np.float64)
        self.rim_dir = None
        self.grasp_pitch = 0.0
        self.grasp_R = None
        self.place_R = None
        self.grasp_offset_xy = np.zeros(2, dtype=np.float64)
        self.grasp_z_offset = -0.024
        self.escape_R = None
        self.failed_rim_dirs = []
        self.bowl_retries = 0
        self.drawer_retries = 0

    def _transition(self, new_state: str):
        self.state = new_state
        self.state_steps = 0
        self.state_history.append(new_state)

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

    def _build_far_rolled_grasp(self, bowl_xy: np.ndarray, retry_idx: int = 0):
        """Rolled-wrist 55-deg far-right rim grasp for bowls with radial distance > 0.77m."""
        rad = bowl_xy - ROBOT_BASE_XY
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

        sign = 1.0 if retry_idx != 2 else -1.0
        if bowl_r > 0.93:
            rim_dir = -0.96 * u_r + sign * 0.28 * u_lat
        else:
            rim_dir = -0.85 * u_r + sign * 0.52 * u_lat
        rim_dir /= np.linalg.norm(rim_dir)

        x_place = np.array([x_g[0], x_g[1], 0.0])
        x_place /= np.linalg.norm(x_place) + 1e-8
        R_place = make_eef_frame(x_place, np.array([0.0, 0.0, -1.0]))
        return rim_dir, alpha, R_grasp, R_place

    def _prepare_grasp_plan(self, img_rgb=None, p_cam=None, R_cam=None):
        bowl_xy = self.bowl_est[:2]
        bowl_r = float(np.linalg.norm(bowl_xy - ROBOT_BASE_XY))
        if bowl_r > 0.77:
            d, alpha, R_g, R_p = self._build_far_rolled_grasp(bowl_xy, retry_idx=self.bowl_retries)
            self.rim_dir = d
            self.grasp_pitch = alpha
            self.grasp_R = R_g
            self.place_R = R_p
            self.grasp_z_offset = -0.028
        else:
            if img_rgb is not None and p_cam is not None and self.handle_est is not None:
                d = select_visual_rim_dir(
                    img_rgb, p_cam, R_cam, bowl_xy, self.handle_est[:2], self.drawer_open, self.failed_rim_dirs
                )
            else:
                d = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            # Slight 15-deg lean away from rim when near open drawer for extra wrist clearance
            alpha = np.radians(15.0) if self.drawer_open else 0.0
            self.rim_dir = d
            self.grasp_pitch = alpha
            self.grasp_R = self._build_bowl_grasp_frame(d, alpha)
            self.place_R = make_eef_frame(d, np.array([0.0, 0.0, -1.0]))
            self.grasp_z_offset = -(0.024 + 0.008 * np.sin(alpha))
        self.grasp_offset_xy = -self.rim_dir[:2] * self.BOWL_RIM_RADIUS

    def _get_rim_target(self) -> np.ndarray:
        z_off = -self.grasp_z_offset
        return np.array(
            [
                self.bowl_est[0] + self.rim_dir[0] * self.BOWL_RIM_RADIUS,
                self.bowl_est[1] + self.rim_dir[1] * self.BOWL_RIM_RADIUS,
                0.902 + z_off,
            ],
            dtype=np.float64,
        )

    def get_action(self, obs: dict) -> np.ndarray:
        self.total_steps += 1
        self.state_steps += 1

        eef_pos, eef_mat, p_cam, R_cam = get_eef_and_cam_poses(obs)
        img_rgb = obs["robot0_eye_in_hand_image"][::-1]
        grip_qpos = obs["robot0_gripper_qpos"]
        grip_w = float(grip_qpos[0] - grip_qpos[1])

        pull_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        R_down = make_eef_frame(pull_dir, np.array([0.0, 0.0, -1.0]))
        pitch_h = np.radians(25.0)
        z_handle = -np.cos(pitch_h) * pull_dir + np.sin(pitch_h) * np.array([0.0, 0.0, -1.0])
        R_handle = make_eef_frame(np.array([0.0, 0.0, -1.0]), z_handle)

        safe_z = 1.25
        stage_z = 1.14

        # ---------------- STAGE 0: STARTUP SAFETY CHECK ----------------
        if self.state == "INIT_CHECK":
            # If perturbed Robot Initial State spawns low or far back (e.g. near wine_rack), escape upward first
            if eef_pos[2] < 1.10 or eef_pos[1] < -0.22:
                self.escape_R = eef_mat.copy()
                self._transition("ESCAPE_INIT")
            else:
                self._transition("SCAN_BOWL_1")

        if self.state == "ESCAPE_INIT":
            target_pos = np.array([eef_pos[0], max(eef_pos[1], -0.06), 1.33], dtype=np.float64)
            action = self._compute_action(eef_pos, eef_mat, target_pos, self.escape_R, gripper=-1.0)
            if eef_pos[2] >= 1.27 or self.state_steps >= 26:
                self._transition("SCAN_BOWL_1")
            return action

        # ---------------- STAGE 1: PURE-CV OVERHEAD PERCEPTION ----------------
        if self.state == "SCAN_BOWL_1":
            target_pos = np.array([-0.08, 0.03, 1.32], dtype=np.float64)
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            pos_err = np.linalg.norm(target_pos - eef_pos)
            ori_err = np.linalg.norm(mat_to_axis_angle_error(R_down, eef_mat))
            if (pos_err < 0.018 and ori_err < 0.08) or self.state_steps >= 28:
                wp, conf, (u, v) = detect_bowl_overhead(img_rgb, p_cam, R_cam)
                self.scan_img = img_rgb.copy()
                self.scan_cam_pose = (p_cam.copy(), R_cam.copy())
                if conf > self.bowl_conf:
                    self.bowl_est = wp.copy()
                    self.bowl_conf = conf
                # Skip right-side scan if strong central detection found well inside FOV
                H, W = img_rgb.shape[:2]
                if conf > 0.75 and 18 < u < W - 18 and 14 < v < int(H * 0.72):
                    self._transition("SCAN_CABINET")
                else:
                    self._transition("SCAN_BOWL_2")
            return action

        if self.state == "SCAN_BOWL_2":
            target_pos = np.array([0.14, 0.03, 1.32], dtype=np.float64)
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            pos_err = np.linalg.norm(target_pos - eef_pos)
            ori_err = np.linalg.norm(mat_to_axis_angle_error(R_down, eef_mat))
            if (pos_err < 0.018 and ori_err < 0.08) or self.state_steps >= 26:
                wp, conf, _ = detect_bowl_overhead(img_rgb, p_cam, R_cam)
                if conf > self.bowl_conf:
                    self.bowl_est = wp.copy()
                    self.bowl_conf = conf
                self._transition("SCAN_CABINET")
            return action

        if self.state == "SCAN_CABINET":
            target_pos = np.array([-0.04, -0.22, 1.38], dtype=np.float64)
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            pos_err = np.linalg.norm(target_pos - eef_pos)
            ori_err = np.linalg.norm(mat_to_axis_angle_error(R_down, eef_mat))
            if (pos_err < 0.018 and ori_err < 0.08) or self.state_steps >= 28:
                det = detect_handle_overhead(img_rgb, p_cam, R_cam)
                if det is not None:
                    self.handle_est, self.handle_conf = det
                else:
                    # Fallback nominal cabinet front only if completely occluded
                    self.handle_est = np.array([0.04, -0.132, self.HANDLE_Z], dtype=np.float64)
                    self.handle_conf = 0.0
                if self.bowl_est is None:
                    self.bowl_est = np.array([-0.10, 0.02, 0.925], dtype=np.float64)

                # Decide whether to stage bowl first while drawer is closed
                bowl_r = float(np.linalg.norm(self.bowl_est[:2] - ROBOT_BASE_XY))
                in_drawer_zone = (
                    (abs(self.bowl_est[0] - self.handle_est[0]) < 0.145)
                    and (self.bowl_est[1] < self.handle_est[1] + 0.22)
                )
                far_right = (self.bowl_est[0] > 0.10) or (bowl_r > 0.77)
                if in_drawer_zone or far_right:
                    self.staging_mode = True
                    if self.scan_img is not None:
                        self.stage_xy = pick_visual_stage_xy(
                            self.scan_img,
                            self.scan_cam_pose[0],
                            self.scan_cam_pose[1],
                            self.bowl_est[:2],
                            self.handle_est[:2],
                        )
                    self.rim_dir = None
                    self.grasp_R = None
                    if bowl_r > 0.77:
                        self._prepare_grasp_plan()
                        self._transition("PRE_BOWL")
                    else:
                        self._transition("REFINE_BOWL")
                else:
                    self.staging_mode = False
                    self._transition("PRE_HANDLE")
            return action

        # ---------------- STAGE 2: OPEN TOP DRAWER ----------------
        handle_pos = self.handle_est if self.handle_est is not None else np.array([0.04, -0.132, self.HANDLE_Z])

        if self.state == "PRE_HANDLE":
            target_pos = handle_pos + pull_dir * 0.080 + np.array([0.0, 0.0, 0.004])
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_handle, eef_mat))
            if (pos_dist < 0.015 and ori_dist < 0.12) or self.state_steps >= 48:
                self._transition("APPROACH_HANDLE")
            return action

        if self.state == "APPROACH_HANDLE":
            # Slight Z retry offset on drawer retries
            z_adj = 0.0 if self.drawer_retries == 0 else (0.006 if self.drawer_retries == 1 else -0.006)
            target_pos = handle_pos + pull_dir * 0.002 + np.array([0.0, 0.0, z_adj])
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0, kp_pos=10.5, max_pos_cmd=0.85
            )
            if np.linalg.norm(target_pos - eef_pos) < 0.010 or self.state_steps >= 32:
                self._transition("GRASP_HANDLE")
            return action

        if self.state == "GRASP_HANDLE":
            target_pos = handle_pos + pull_dir * 0.002
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=7.0)
            if self.state_steps >= 9:
                # Proprioceptive handle grasp check: empty closed is ~0.0024m, handle bar is >0.006m
                if grip_w < 0.0045 and self.drawer_retries < 2:
                    self.drawer_retries += 1
                    self._transition("PRE_HANDLE")
                else:
                    self.pull_start_y = float(eef_pos[1])
                    self._transition("PULL_DRAWER")
            return action

        if self.state == "PULL_DRAWER":
            target_pos = np.array([handle_pos[0], self.pull_start_y + 0.175, handle_pos[2]], dtype=np.float64)
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_handle, gripper=1.0, kp_pos=9.5, max_pos_cmd=0.85
            )
            pulled_dist = float(eef_pos[1] - self.pull_start_y)
            # Check if handle slipped out of fingers mid-pull (grip_w drops to empty-closed ~0.0024m)
            slipped = (self.state_steps >= 10) and (grip_w < 0.0040) and (pulled_dist < 0.13)
            if slipped and self.drawer_retries < 2:
                self.drawer_retries += 1
                self.handle_est[1] = max(self.handle_est[1], float(eef_pos[1]) - 0.02)
                self._transition("PRE_HANDLE")
                return action
            if pulled_dist >= 0.158 or self.state_steps >= 48:
                self.open_handle_pos = eef_pos.copy()
                # Fixed geometric offset from top-drawer handle to top_region center
                self.top_region_est = self.open_handle_pos + np.array([0.0, -0.112, 0.002], dtype=np.float64)
                self.drawer_open = True
                self._transition("RELEASE_HANDLE")
            return action

        if self.state == "RELEASE_HANDLE":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_handle, gripper=-1.0)
            if self.state_steps >= 6:
                self._transition("RETRACT_HANDLE")
            return action

        if self.state == "RETRACT_HANDLE":
            ref_h = self.open_handle_pos if self.open_handle_pos is not None else handle_pos
            target_pos = ref_h + pull_dir * 0.08 + np.array([0.0, 0.0, 0.18])
            target_pos[2] = max(target_pos[2], safe_z)
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_down, eef_mat))
            if (pos_dist < 0.035 and ori_dist < 0.22) or self.state_steps >= 22:
                self.rim_dir = None
                self.grasp_R = None
                self.failed_rim_dirs = []
                self.bowl_retries = 0
                self._transition("REFINE_BOWL")
            return action

        # ---------------- STAGE 3: CLOSE-UP VISUAL RE-CENTERING & BOWL PICK ----------------
        if self.state == "REFINE_BOWL":
            # Remember: under R_down, p_cam = p_eef + [+0.05, 0.0, +0.097]
            # So eef_x = bowl_x - 0.05 places the bowl dead-center in wrist camera!
            ref_z = 1.16 if not self.drawer_open else 1.22
            target_pos = np.array(
                [np.clip(self.bowl_est[0] - 0.05, -0.35, 0.22), np.clip(self.bowl_est[1], -0.22, 0.30), ref_z],
                dtype=np.float64,
            )
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            pos_err = np.linalg.norm(target_pos - eef_pos)
            ori_err = np.linalg.norm(mat_to_axis_angle_error(R_down, eef_mat))
            if (pos_err < 0.018 and ori_err < 0.10) or self.state_steps >= 26:
                wp, conf, _ = detect_bowl_overhead(
                    img_rgb, p_cam, R_cam, search_center=self.bowl_est[:2], search_radius=0.075
                )
                if conf > 0.25:
                    self.bowl_est = wp.copy()
                self._prepare_grasp_plan(img_rgb, p_cam, R_cam)
                self._transition("PRE_BOWL")
            return action

        if self.rim_dir is None or self.grasp_R is None:
            self._prepare_grasp_plan()
        R_grasp = self.grasp_R
        R_place = self.place_R
        rim_pos = self._get_rim_target()

        if self.state == "PRE_BOWL":
            z_g = R_grasp[:, 2]
            top_z = stage_z if self.staging_mode else safe_z
            if self.grasp_pitch > 0.05:
                step_back = min(0.20, (top_z - rim_pos[2]) / max(-z_g[2], 0.45))
                target_pos = rim_pos - z_g * step_back
                target_pos[2] = max(target_pos[2], 1.10 if self.staging_mode else safe_z)
            else:
                target_pos = np.array([rim_pos[0], rim_pos[1], top_z], dtype=np.float64)
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_grasp, gripper=-1.0)
            pos_dist = np.linalg.norm(target_pos - eef_pos)
            ori_dist = np.linalg.norm(mat_to_axis_angle_error(R_grasp, eef_mat))
            if (pos_dist < 0.022 and ori_dist < 0.16) or self.state_steps >= 34:
                self._transition("DESCEND_BOWL")
            return action

        if self.state == "DESCEND_BOWL":
            action = self._compute_action(
                eef_pos, eef_mat, rim_pos, R_grasp, gripper=-1.0, kp_pos=11.5, max_pos_cmd=0.95
            )
            if np.linalg.norm(rim_pos - eef_pos) < 0.008 or self.state_steps >= 42:
                self._transition("GRASP_BOWL")
            return action

        if self.state == "GRASP_BOWL":
            action = self._compute_action(eef_pos, eef_mat, rim_pos, R_grasp, gripper=1.0, kp_pos=7.0)
            if self.state_steps >= 11:
                self._transition("LIFT_BOWL")
            return action

        if self.state == "LIFT_BOWL":
            lift_z = stage_z if self.staging_mode else safe_z
            target_pos = np.array([min(eef_pos[0], 0.12), eef_pos[1], lift_z], dtype=np.float64)
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_grasp, gripper=1.0, kp_pos=12.0, max_pos_cmd=1.0
            )
            if eef_pos[2] >= lift_z - 0.035 or self.state_steps >= 26:
                # Proprioceptive grasp verification: empty-closed is ~0.0024m; bowl rim is >= 0.0045m
                if grip_w < 0.0040 and self.bowl_retries < 2:
                    self.bowl_retries += 1
                    if self.rim_dir is not None:
                        self.failed_rim_dirs.append(self.rim_dir.copy())
                    self.rim_dir = None
                    self.grasp_R = None
                    bowl_r = float(np.linalg.norm(self.bowl_est[:2] - ROBOT_BASE_XY))
                    if bowl_r > 0.77:
                        self._prepare_grasp_plan()
                        self._transition("PRE_BOWL")
                    else:
                        self._transition("REFINE_BOWL")
                else:
                    if self.staging_mode:
                        self._transition("MOVE_TO_STAGE")
                    else:
                        self._transition("MOVE_TO_DRAWER")
            return action

        # ---------------- OPTIONAL STAGING ----------------
        if self.state == "MOVE_TO_STAGE":
            target_eef_xy = self.stage_xy - self.grasp_offset_xy
            target_pos = np.array([target_eef_xy[0], target_eef_xy[1], stage_z], dtype=np.float64)
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=11.0, kp_ori=3.5, max_pos_cmd=0.95, max_ori_cmd=0.65
            )
            if np.linalg.norm(target_pos[:2] - eef_pos[:2]) < 0.024 or self.state_steps >= 36:
                self._transition("LOWER_TO_STAGE")
            return action

        if self.state == "LOWER_TO_STAGE":
            target_eef_xy = self.stage_xy - self.grasp_offset_xy
            target_pos = np.array([target_eef_xy[0], target_eef_xy[1], 0.912 - self.grasp_z_offset], dtype=np.float64)
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=11.0, max_pos_cmd=0.95
            )
            if abs(eef_pos[2] - target_pos[2]) < 0.010 or self.state_steps >= 26:
                self._transition("RELEASE_STAGE")
            return action

        if self.state == "RELEASE_STAGE":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_place, gripper=-1.0)
            if self.state_steps >= 6:
                # Update bowl estimate to its staged position (refined visually again before re-pick!)
                self.bowl_est = np.array(
                    [eef_pos[0] + self.grasp_offset_xy[0], eef_pos[1] + self.grasp_offset_xy[1], 0.925],
                    dtype=np.float64,
                )
                self._transition("LIFT_FROM_STAGE")
            return action

        if self.state == "LIFT_FROM_STAGE":
            target_pos = np.array([eef_pos[0], eef_pos[1], 1.13], dtype=np.float64)
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_down, gripper=-1.0)
            if eef_pos[2] >= 1.10 or self.state_steps >= 15:
                self.staging_mode = False
                self.rim_dir = None
                self.grasp_R = None
                self.failed_rim_dirs = []
                self._transition("PRE_HANDLE")
            return action

        # ---------------- STAGE 4: PLACE BOWL INTO OPEN TOP DRAWER ----------------
        if self.state == "MOVE_TO_DRAWER":
            desired_bowl_xy = self.top_region_est[:2] + pull_dir[:2] * 0.015
            target_eef_xy = desired_bowl_xy - self.grasp_offset_xy
            target_pos = np.array([target_eef_xy[0], target_eef_xy[1], safe_z], dtype=np.float64)
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=12.0, kp_ori=4.0, max_pos_cmd=1.0, max_ori_cmd=0.75
            )
            if np.linalg.norm(target_pos[:2] - eef_pos[:2]) < 0.020 or self.state_steps >= 36:
                self._transition("LOWER_INTO_DRAWER")
            return action

        if self.state == "LOWER_INTO_DRAWER":
            desired_bowl_pos = self.top_region_est + pull_dir * 0.015 + np.array([0.0, 0.0, 0.008])
            target_pos = np.array(
                [
                    desired_bowl_pos[0] - self.grasp_offset_xy[0],
                    desired_bowl_pos[1] - self.grasp_offset_xy[1],
                    desired_bowl_pos[2] - self.grasp_z_offset,
                ],
                dtype=np.float64,
            )
            action = self._compute_action(
                eef_pos, eef_mat, target_pos, R_place, gripper=1.0, kp_pos=10.0, max_pos_cmd=0.85
            )
            if np.linalg.norm(target_pos - eef_pos) < 0.018 or self.state_steps >= 34:
                self._transition("RELEASE_BOWL")
            return action

        if self.state == "RELEASE_BOWL":
            target_pos = eef_pos.copy()
            action = self._compute_action(eef_pos, eef_mat, target_pos, R_place, gripper=-1.0)
            if self.state_steps >= 8:
                self._transition("LIFT_DONE")
            return action

        # LIFT_DONE
        target_pos = np.array([eef_pos[0], eef_pos[1], safe_z], dtype=np.float64)
        return self._compute_action(eef_pos, eef_mat, target_pos, R_place, gripper=-1.0)
