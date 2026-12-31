# LIBERO-plus `libero_goal` Rule-Based Solver — Iteration & Version Log

- **Suite**: `libero_goal` (LIBERO-plus)
- **Selected Task**: `open_the_top_drawer_and_put_the_bowl_inside` (**324 perturbation variants across all 7 LIBERO-plus dimensions**: Background Textures 45, Camera Viewpoints 48, Language Instructions 50, Light Conditions 50, Objects Layout 45 [27 `add_*` + 18 `moved_level1..5`], Robot Initial States 45, Sensor Noise 41)
- **Goal Predicate**: `(And (In akita_black_bowl_1 wooden_cabinet_1_top_region))`
- **Strict Rule-Based Constraint**: **100% classical geometry / computer vision / proprioception / finite-state machine (FSM)**. Zero RL, zero neural networks, zero learned weights.
- **Two Complete Phases**:
  - **Phase A (Privileged State)**: Uses exact MuJoCo simulation state (`env.env.sim`) for EEF/object/cabinet poses and obstacle AABBs. **Champion: `versions/solver_v9.py` — `316 / 324 (97.53%)`**.
  - **Phase B (Non-Privileged Pure-Observation Challenge)**: Strictly **ZERO** privileged simulation state (`eval_runner.py --no_privileged`). Inputs to `get_action(safe_obs)` are exclusively `robot0_eye_in_hand_image` (RGB) + proprioception (`robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`, `robot0_joint_pos`). **Champion: `versions/nopriv_v8.py` — `315 / 324 (97.22%)`** (**100.00% across 6 of 7 dimensions, 279/279**, within 1 task of the privileged oracle!).

---

## Final 324-Task Benchmark Comparison (Phase A vs Phase B)

| LIBERO-plus Perturbation Dimension | Tasks | Phase A Privileged (`solver_v9.py`, 450 steps) | Phase B Non-Privileged (`nopriv_v8.py`, 500 steps) |
| :--- | :---: | :---: | :---: |
| **Background Textures** | 45 | **45 / 45 (100.00%)** | **45 / 45 (100.00%)** |
| **Camera Viewpoints** | 48 | **48 / 48 (100.00%)** | **48 / 48 (100.00%)** |
| **Language Instructions** | 50 | **50 / 50 (100.00%)** | **50 / 50 (100.00%)** |
| **Light Conditions** | 50 | **50 / 50 (100.00%)** | **50 / 50 (100.00%)** |
| **Robot Initial States** | 45 | **45 / 45 (100.00%)** | **45 / 45 (100.00%)** |
| **Sensor Noise** | 41 | **41 / 41 (100.00%)** | **41 / 41 (100.00%)** |
| **Objects Layout** (`27 add_*` + `18 moved_*`) | 45 | **37 / 45 (82.22%)** (`27/27 add_*`, `10/18 moved_*`) | **36 / 45 (80.00%)** (`27/27 add_*`, `9/18 moved_*`) |
| **TOTAL (All 7 Dimensions)** | **324** | **316 / 324 (97.53%)** | **315 / 324 (97.22%)** |

- Official JSON Reports:
  - Phase A Champion: `results/v9_full324.json`
  - Phase B Champion: `results/nopriv_v8_full324.json`

---

## Phase A — Privileged Rule-Based Solver (`versions/solver_v1.py` .. `solver_v11.py`)

### v1 — Baseline Multi-Stage FSM (`versions/solver_v1.py`)
- **Design**:
  - Stage 1 (Open Top Drawer): Approach top drawer handle from front with 20° pitched gripper (`x_eef` vertical so fingers pinch horizontal handle bar from top/bottom), close gripper, pull along cabinet local `-Y` (`pull_dir`) until `drawer_qpos <= -0.145`, release & retract.
  - Stage 2 (Pick Bowl): Point gripper straight down, grasp `+pull_dir` rim of `akita_black_bowl_1` (radius `0.047m`, height `+0.030m`), lift to `z = 1.28`.
  - Stage 3 (Place Bowl): Transport over `wooden_cabinet_1_top_region` (offset `+0.015m` toward open front, compensating for grasped rim offset), lower into drawer, release, and lift away.
- **Evaluation (`results/v1_smoke.json`)**: **0 / 13 (0.00%)**
- **Root-Cause Diagnosis**:
  1. Top drawer opened cleanly (`drawer_qpos = -0.156..-0.160`) on 10/13 tasks.
  2. Setting `x_handle = [0, 0, +1]` produced `y_handle = [-1, 0, 0]`, opposite to Panda's home `y_eef = [+1, 0, 0]`. Rotating 180° around the wrist triggered OSC_POSE joint-limit singularities during `HOME -> R_handle` or `R_handle -> R_bowl`.

### v2 — Singularity-Free Pitch + Adaptive Rim Grasp (`versions/solver_v2.py`)
- **Changes from v1**:
  1. Flipped `x_handle = [0, 0, -1]` so `y_handle = [+1, 0, 0]` aligns with `R_home` and `R_down` (clean ±65° pitch, zero wrist flip).
  2. Adaptive `-X` rim grasp when `bowl_x > 0.16` (reducing horizontal reach by `4.7 cm`) + automatic drawer/bowl retry loops.
- **Evaluation (`results/v2_smoke.json`)**: **1 / 13 (7.69%)** — first full end-to-end pass (`moved_level3_sample3` in 365 steps); 13/13 opened the top drawer.
- **Root-Cause Diagnosis**:
  1. Open drawer collision (`y_handle = +0.024`) when grasping the default-position bowl (`[-0.080, +0.014]`).
  2. Straight-down vertical reach limit stops near `x ≈ 0.16m`, whereas `moved_level1..5` place bowls up to `x = 0.346m`.

### v3 — Obstacle-Aware Rim Selection + Forward-Pitched Extended Reach (`versions/solver_v3.py`)
- **Changes from v2**:
  1. 8-direction obstacle-aware rim grasp selection maximizing clearance from open drawer and clutter (`add_*`).
  2. Forward-pitched extended reach (up to 58° radial pitch) for bowls with `r > 0.77m` from robot base (`[-0.66, 0.0]`), gaining ~15 cm extra horizontal reach.
- **Evaluation (`results/v3_smoke.json`)**: **0 / 13 (0.00%)**
- **Root-Cause Diagnosis**:
  1. Successfully grasped and lifted far-right bowls (`moved_level1_sample1`, `moved_level3_sample3`, `moved_level5_sample1`), but `PRE_BOWL` at `z=1.12m` pushed the open drawer shut (`-0.160 -> 0.002`).
  2. MuJoCo contact inspection showed `gripper0_hand_collision` (`20.8 cm` wide along `x_eef`) clipping the open drawer front panel on vertical descents.

### v4 — Exact 3D Hand Swept-Volume Clearance + High-Clearance Approach (`versions/solver_v4.py`)
- **Changes from v3**:
  1. Swept-volume collision check over 16 rim angles × 3 lean angles (`0°, 22°, 36°`) along the full descent path.
  2. Raised `PRE_BOWL` to `z >= 1.24–1.32m` (above open drawer `z=1.122m`) and smoothed handle pull (`kp_pos=6.5`).
- **Evaluation (`results/v4_smoke.json`)**: **0 / 13 (0.00%)** (`add_10` passed at step 480 just past the 450-step budget).
- **Root-Cause Diagnosis**:
  1. Hardcoded obstacle height `0.16m` underestimated `wine_bottle_1` (`0.24m`, top at `z=1.14m`).
  2. Reaching across an open drawer to far-right bowls caused `robot0_link6_collision <-> wooden_cabinet_1_g18` (handle).

### v5 — MuJoCo Obstacle AABBs + Link6 Clearance + Smart Staging (`versions/solver_v5.py`)
- **Changes from v4**:
  1. Queried MuJoCo geom AABBs for non-bowl obstacles + swept-volume check including `robot0_link6`.
  2. Added stage-bowl-first order for far-right bowls (`bowl_x > 0.14`): pick bowl while drawer is closed -> stage at clear table spot -> open drawer -> pick & drop staged bowl into drawer.
- **Evaluation (`results/v5_smoke.json`)**: **3 / 13 (23.08%)**
- **Root-Cause Diagnosis**: `max(geom_size)` inflated thin bottles/plates into 21cm cubes, missed `fixtures_dict` (`flat_stove_1`, `wine_rack_1`), and rim descent stopped slightly shallow on pitched grasps.

### v6 — Exact Mesh-Vertex AABBs + Automatic Staging Trigger (`versions/solver_v6.py`)
- **Changes from v5**:
  1. Exact per-geom MuJoCo AABBs computed from actual `mesh_vert` and cylinder extents across both `objects_dict` and `fixtures_dict`.
  2. Automatic staging whenever `bowl_x > 0.14` OR no collision-free grasp (`clearance > 0.012m`) exists with the drawer open + dense 2D staging spot selector.
  3. Deeper bowl rim descent (`BOWL_RIM_Z_OFFSET = 0.024m`).
- **Evaluation (`results/v6_smoke.json`)**: **2 / 13 (15.38%)**
- **Root-Cause Diagnosis**: Staged trajectories worked cleanly but took ~470–510 steps (timing out at 450 steps), and `z_off=0.024m` was too low for 60° pitched far grasps (lower finger scraped tabletop).

### v7 — Pitch-Compensated Rim Height + Trajectory Speedup (`versions/solver_v7.py`)
- **Changes from v6**:
  1. Pitch-compensated rim height `z_off = 0.024 + 0.011 * sin(alpha)` (deep clamp at `0°`, tabletop-clear at `60°`).
  2. Higher PD gains (`kp_pos=13.0, kp_ori=5.0`), lower closed-drawer staging transit (`stage_z=1.13m`), faster drawer pull (`pull_lead=0.12m, max_pos_cmd=0.85`), and crisp gripper settle durations — cutting ~180 steps per episode.
- **Evaluation (`results/v7_smoke.json`)**: **10 / 13 (76.92%)** — major breakthrough!
- **Root-Cause Diagnosis**: `add_10` and `add_20` barely passed the `0.012m` staging threshold (`~0.013m`) and grazed `wine_bottle_1` during leaned descent.

### v8 — Tighter Staging Clearance Margin (`0.035m`) + Extended Far Pitch (`versions/solver_v8.py`)
- **Changes from v7**:
  1. Raised automatic staging clearance threshold from `0.012m` to `0.035m` (ensuring safe staging whenever the bowl is tucked near cabinet/bottles).
  2. Extended max forward pitch to `68°` for bowls near Panda's reach sphere (`bowl_r > 0.96m`) and 12-step rim clamp.
- **Evaluation**:
  - `results/v8_smoke.json`: **12 / 13 (92.31%)**
  - `results/v8_layout_and_init.json`: **73 / 90 (81.11%)** (Objects Layout 33/45, Robot Initial States 40/45 under `--skip_set_init_for_robot_init`).
- **Root-Cause Diagnosis**: On far-right `moved_level1..5`, vertical `x_eef` at `alpha=55°` drove the `20.8 cm` wide `gripper0_hand_collision` bar 7.4cm below `grip_site` into the tabletop / `plate_1`. On perturbed initial states (`initstate_434`), the robot spawned in contact with `wine_rack_1`.

### v9 — Phase A Champion: Rolled-Wrist Far Grasp + `ESCAPE_INIT` (`versions/solver_v9.py`)
- **Changes from v8**:
  1. **Rolled-wrist far-right rim grasp** (`phi = 55°` toward horizontal `u_lat`): keeps `gripper0_hand_collision` flat above the tabletop while fingers straddle the near rim wall, gaining `+5 cm` clean reach on `moved_level1..5`.
  2. **`ESCAPE_INIT` startup state**: if the robot spawns within 5cm of a fixture (`wine_rack_1`), lift straight up to `z = 1.32m` before starting manipulation.
  3. Hold `R_grasp` during `LIFT_BOWL` before smoothly un-pitching to `R_place` during transit.
- **Evaluation**:
  - `results/v9_layout_and_init.json` (`--skip_set_init_for_robot_init`): **80 / 90 (88.89%)** (Objects Layout 37/45, Robot Initial States 43/45).
  - `results/v9_init_official.json` (official `set_init_state` protocol): **45 / 45 (100.00%)**.
  - **`results/v9_full324.json` (Full Official 324-Task Benchmark, 450 steps)**: **316 / 324 (97.53%)**
    - Background Textures: **45/45 (100.00%)**
    - Camera Viewpoints: **48/48 (100.00%)**
    - Language Instructions: **50/50 (100.00%)**
    - Light Conditions: **50/50 (100.00%)**
    - Robot Initial States: **45/45 (100.00%)**
    - Sensor Noise: **41/41 (100.00%)**
    - Objects Layout: **37/45 (82.22%)** (`27/27 add_*`, `10/18 moved_level1..5`).
    - All 8 misses are extreme `moved_level2..5` layouts (`moved_level2_sample1`, `moved_level3_sample2/4`, `moved_level4_sample2/3/4`, `moved_level5_sample2/4`) near Panda's physical reach limit.

### v10 & v11 — Frozen Descent Target Ablations (`versions/solver_v10.py`, `versions/solver_v11.py`)
- **Changes**: Tested freezing `descend_rim_pos` on `DESCEND_BOWL` entry (`v10` with premature touch-exit; `v11` without touch-exit + tighter `ESCAPE_INIT`).
- **Evaluation**:
  - `results/v10_layout_and_init.json`: **76 / 90 (84.44%)** (slight regression from premature close before full rim engagement).
  - `results/v11_layout_and_init.json`: **78 / 90 (86.67%)** (close to `v9` but 2 tasks behind on `moved_*` where live bowl tracking corrected minor rim nudges).
- **Decision**: Retained **`versions/solver_v9.py` (316 / 324 = 97.53%)** as the **Phase A Champion**.

---

## Phase B — Non-Privileged Pure-Observation Solver (`versions/nopriv_v1.py` .. `nopriv_v8.py`)

### Core Pure-Observation Architecture (Zero Privileged State, Zero Learned Weights)
- **Strict Enforcement**: `eval_runner.py --no_privileged` passes ONLY `safe_obs` (`agentview_image`, `robot0_eye_in_hand_image`, `robot0_eef_pos`, `robot0_eef_quat`, `robot0_gripper_qpos`, `robot0_gripper_qvel`, `robot0_joint_pos`, `robot0_joint_vel`) to `solver.get_action(safe_obs)`.
- **Fixed Panda Hardware Kinematics** (robot-intrinsic constants only):
  - `R_OBS_TO_GRIP = [[0,1,0],[-1,0,0],[0,0,1]]`
  - `R_OBS_TO_CAM = [[0,1,0],[1,0,0],[0,0,-1]]`, `T_CAM_IN_OBS = [0.05, 0.0, -0.097]`
  - `ROBOT_BASE_XY = [-0.66, 0.0]`, `CAM_FOVY_DEG = 75.0`
- **Why Pure Wrist-Camera CV Achieves 100% Invariance on 6/7 Dimensions**:
  - Only `robot0_eye_in_hand_image` + proprioception are used -> inherently **100% invariant** to `Camera Viewpoints` (48/48), `Sensor Noise` (41/41, which perturbs `agentview`), and `Language Instructions` (50/50).
  - `wb_normalize_p99` (channel-wise 99th-percentile white balance cached globally from `SCAN_BOWL_1`) removes color tint & exposure shifts across all **50/50 Light Conditions**.
  - Chromaticity-based detectors (grey speckled bowl interior + gold rim; warm espresso-wood cabinet top `R - B > 3.0` + silver metallic handle bar) generalize across all **45/45 Background Textures** (from white marble to pitch-black charcoal tables!).
  - Proprioceptive feedback (`grip_w = qpos[0] - qpos[1]` for grasp/drop verification: empty-closed `0.001–0.0024m`, bowl rim `0.0033–0.011m`, handle bar `0.013–0.022m`; `eef_y - pull_start_y >= 0.145m` for drawer-open verification; `top_region_est = open_handle_pos + [0.0, -0.112, +0.002]` for placement).

### nopriv_v1 — Baseline Pure-CV + Proprioception FSM (`versions/nopriv_v1.py`)
- **Design**: Overhead scanning (`SCAN_BOWL_1`, `SCAN_BOWL_2`, `SCAN_CABINET`) -> classical template-matched bowl & cabinet/handle detectors -> close-up `REFINE_BOWL` visual re-centering -> proprioceptive grasp/pull checks -> open-drawer placement.
- **Evaluation (`results/nopriv_v1_smoke.json`, `--no_privileged --img_size 128 --max_steps 500`)**: **8 / 13 (61.54%)** — first non-privileged end-to-end successes across all 7 categories!
- **Root-Cause Diagnosis**: `light_1` hit 180° wrist flip; `moved_level3/5` hit Panda elbow lock (`joint_4 = -0.07 rad`) during high scan `SCAN_BOWL_2`; `add_*` occasionally clipped `wine_bottle_1`.

### nopriv_v2 — Hemisphere-Aligned Grasp + Elbow Guard (`versions/nopriv_v2.py`)
- **Changes from nopriv_v1**:
  1. Flipped 180°-symmetric `x_grasp` into the `+Y` hemisphere (`x_grasp[1] >= -0.15`), eliminating wrist flips (`light_1`).
  2. Added proprioceptive elbow-guard (`joint_pos[3] > -0.35`) and disabled staging on default layout (`abs(dx) < 0.115`).
- **Evaluation (`results/nopriv_v2_smoke.json`)**: **0 / 13 (0.00%)**
- **Root-Cause Diagnosis**: Disabling staging on default layout caused an unresolvable sandwich collision between the open top drawer and `wine_bottle_1` when grasping the bowl directly.

### nopriv_v3 — Elbow-Safe Scan Waypoints + Stage-Bowl-First Policy (`versions/nopriv_v3.py`)
- **Changes from nopriv_v2**:
  1. Moved `SCAN_BOWL_2` from `[+0.13, 0.03, 1.29]` to `[+0.05, 0.03, 1.24]` (camera still sees `x ∈ [-0.20, +0.41]` while keeping `joint_4 <= -1.25 rad`!).
  2. Restored stage-bowl-first policy whenever `bowl_est[1] < handle_est[1] + 0.25` or `bowl_est[0] > 0.08` or `bowl_r > 0.77`, eliminating open-drawer / `wine_bottle_1` collisions without needing privileged obstacle AABBs.
  3. Widened `REFINE_BOWL` search radius to `0.12m`.
- **Evaluation (`results/nopriv_v3_smoke.json`)**: **10 / 13 (76.92%)**

### nopriv_v4 — Two-Stage Cabinet Crop + Sub-5mm Silver Handle Refinement (`versions/nopriv_v4.py`)
- **Changes from nopriv_v3**:
  1. Two-stage cabinet detector: 18cm × 11cm cabinet-top crop + exact front-edge `cab_y_front` + connected-component silver handle-bar median (sub-5mm localization).
  2. Deeper handle seating (`y_adj = -0.004`), cutting default-layout runtime by ~60 steps (to ~428 steps).
  3. Low inward `LIFT_BOWL` retraction for far bowls.
- **Evaluation (`results/nopriv_v4_smoke.json`)**: **9 / 13 (69.23%)**
- **Root-Cause Diagnosis**: Exposed two crisp bugs:
  1. `grip_w < 0.0040` falsely triggered bowl drop on `table_1` (`gw = 0.0037` while cleanly holding rim!).
  2. `ROBOT_BASE_XY` was accidentally hardcoded to `[-0.56, 0.0]` instead of Panda's true mount `[-0.66, 0.0]`, under-pitching far-right grasps by ~25° and causing `joint_4 = -0.07` lock on `moved_level1/5`.

### nopriv_v5 — True Panda Base Calibration + Accurate Rim-Drop Threshold (`versions/nopriv_v5.py`)
- **Changes from nopriv_v4**:
  1. Fixed `ROBOT_BASE_XY` hardware mount from `[-0.56, 0.0]` to `[-0.66, 0.0]` -> `joint_4` stays `<= -1.14 rad` on far-right bowls!
  2. Lowered proprioceptive bowl-drop threshold from `0.0040m` to `0.0028m` (clean separation between empty `<= 0.0024m` and tight rim `>= 0.0033m`).
- **Evaluation**:
  - `results/nopriv_v5_smoke.json`: **12 / 13 (92.31%)** (matching privileged `solver_v9`!).
  - `results/nopriv_v5_stratified.json` (70 tasks, 10 per category): **65 / 70 (92.86%)** — **10/10 on 6 of 7 categories**, 5/10 on `Background Textures`.
- **Root-Cause Diagnosis**: All 5 `Background Textures` misses (`table_12/13/14/15/18`) staged the bowl out at `y=+0.26, x=-0.01`, then failed to descend below `z=0.953` under `alpha=15°` backward lean + outward rim selection.

### nopriv_v6 — Sweet-Spot Staging + Vertical Staged Grasp + Global WB Cache (`versions/nopriv_v6.py`)
- **Changes from nopriv_v5**:
  1. Constrained visual staging to Panda's high-manipulability sweet spot `cx ∈ [-0.20, -0.06], cy ∈ [+0.13, +0.22]`.
  2. Used pure vertical straight-down grasp (`alpha = 0°`) for staged bowls (`bowl_y > handle_y + 0.22`) and inward radial closeness rim preference (`-0.60 * r_reach`).
  3. Cached global `wb_scale` from `SCAN_BOWL_1` and reused it in close-up `REFINE_BOWL` so dark/tinted tables never blow out bowl interior luminance.
- **Evaluation**:
  - `results/nopriv_v6_stratified.json`: **69 / 70 (98.57%)** (**10/10 on 6/7 dims**, including `10/10 Background Textures`; only miss was `initstate_4` succeeding 19 steps past 500 after 1 staged-rim slip).
  - `results/nopriv_v6_layout45.json`: **38 / 45 (84.44%)** on Objects Layout (`27/27 add_*`, `11/18 moved_*`).

### nopriv_v7 — Deeper Vertical Rim Grasp + First Full 324-Task Run (`versions/nopriv_v7.py`)
- **Changes from nopriv_v6**:
  1. Seated non-far vertical bowl rim grasp 3mm deeper (`z_off = 0.021 + 0.008 * sin(alpha)`, `z = 0.923m`) to eliminate staged-rim slip (fixing `initstate_4` cleanly in ~405 steps).
  2. Tightened state convergence tolerances (`DESCEND_BOWL` 10mm, `GRASP_BOWL` 10 steps, `MOVE_TO_DRAWER` 24mm).
- **Evaluation (`results/nopriv_v7_full324.json`)**: **307 / 324 (94.75%)**
  - **100.00%** on Camera Viewpoints (48/48), Language Instructions (50/50), Light Conditions (50/50), Robot Initial States (45/45), Sensor Noise (41/41); Objects Layout **38/45 (84.44%)**; Background Textures **35/45 (77.78%)**.
- **Root-Cause Diagnosis**: Every single one of the 10 `Background Textures` misses (`table_3/4/9/25/28`, `tb_18..22`) was a **pitch-black / dark-charcoal table** (`R ≈ G ≈ B`, `V = 20..55`), which matched `detect_handle_overhead`'s raw darkness threshold (`V < 74`) and shifted the cabinet template 45–67mm off!

### nopriv_v8 — Phase B Champion: Espresso-Wood Chromaticity Cabinet Detector (`versions/nopriv_v8.py`)
- **Changes from nopriv_v7**:
  1. Upgraded `detect_handle_overhead` to use **warm dark espresso-wood chromaticity** (`V ∈ [24, 78]`, `R - B > 3.0`, `R >= G`, smooth interior) instead of raw darkness alone.
  2. Cleanly separates the warm dark-brown wooden cabinet top from white, grey, textured, AND pitch-black charcoal tables (`|dy| <= 3.1mm`, `|dx| <= 18mm` across all 10 previously failing black tables) while preserving 100% accuracy across all 50 Light Conditions!
- **Evaluation (`results/nopriv_v8_full324.json`, Full Official 324-Task Benchmark, `--no_privileged --img_size 128 --max_steps 500`)**:
  - **Total: 315 / 324 (97.22%)** (completed in 398.7s on 8 workers)
  - Background Textures: **45 / 45 (100.00%)** *(+10 tasks over v7!)*
  - Camera Viewpoints: **48 / 48 (100.00%)**
  - Language Instructions: **50 / 50 (100.00%)**
  - Light Conditions: **50 / 50 (100.00%)**
  - Robot Initial States: **45 / 45 (100.00%)**
  - Sensor Noise: **41 / 41 (100.00%)**
  - Objects Layout: **36 / 45 (80.00%)** (`27/27 add_*` = 100%, `9/18 moved_level1..5`)
  - Remaining 9 misses are extreme displaced `moved_level2..5` layouts (`moved_level2_sample1`, `moved_level3_sample1/2/4`, `moved_level4_sample1/3/4`, `moved_level5_sample2/4`) at Panda's kinematic reach boundary (virtually identical to privileged `solver_v9`'s 8 misses).

---

## Representative Demo Videos (`videos/`, 256×256 Side-by-Side `agentview | eye-in-hand`)

| Video File | Phase / Solver | Perturbation Dimension | Variant |
| :--- | :--- | :--- | :--- |
| `videos/phaseA_v9_layout_add_10.mp4` | Phase A (`solver_v9.py`, Privileged) | Objects Layout (Clutter) | `add_10` |
| `videos/phaseA_v9_layout_moved_level5_sample1.mp4` | Phase A (`solver_v9.py`, Privileged) | Objects Layout (Far Displaced) | `moved_level5_sample1` |
| `videos/phaseB_nopriv_v8_bg_table_25.mp4` | Phase B (`nopriv_v8.py`, Non-Privileged) | Background Textures (Black Table) | `table_25` |
| `videos/phaseB_nopriv_v8_light_40.mp4` | Phase B (`nopriv_v8.py`, Non-Privileged) | Light Conditions | `light_40` |
| `videos/phaseB_nopriv_v8_view_0_0_131.mp4` | Phase B (`nopriv_v8.py`, Non-Privileged) | Camera Viewpoints | `view_0_0_131_0_0_initstate_0` |
| `videos/phaseB_nopriv_v8_lang_1.mp4` | Phase B (`nopriv_v8.py`, Non-Privileged) | Language Instructions | `language_1_view_0_0_100_0_0_initstate_0` |
| `videos/phaseB_nopriv_v8_noise_1.mp4` | Phase B (`nopriv_v8.py`, Non-Privileged) | Sensor Noise | `view_0_0_100_0_0_initstate_0_noise_1` |
| `videos/phaseB_nopriv_v8_init_494.mp4` | Phase B (`nopriv_v8.py`, Non-Privileged) | Robot Initial States | `view_0_0_100_0_0_initstate_494` |
| `videos/phaseB_nopriv_v8_layout_add_10.mp4` | Phase B (`nopriv_v8.py`, Non-Privileged) | Objects Layout (Clutter) | `add_10` |
| `videos/phaseB_nopriv_v8_layout_moved_level5_sample1.mp4` | Phase B (`nopriv_v8.py`, Non-Privileged) | Objects Layout (Far Displaced) | `moved_level5_sample1` |

## 动作奖励实验（2026-12-31）

范围沿用上层抽屉放碗任务。策略从 v8 的腕部图像和本体观测生成阶段目标，评分器使用该目标与当前末端姿态、待评动作。任务身份、环境句柄、物体真值和下一帧均不参与决策。每局重建策略。本轮目标为先保成功，再减少执行动作数；局部动作分数不充当成功标签。

- 固定协议：正式 eval_runner，种子 0，第一个官方初态，128 像素，稳定 10 步后最多 500 个策略步。历史 v8 为 315/324。本机无 EGL 设备，改用 OSMesa，同后端重跑成对基线。开发任务 30、1931、1961 涵盖普通场景、杂物及历史失败的布局。
- R1（reward_v1）：假设朝阶段目标加快平移可省步。每次比较原动作与 1.5 倍平移（遵守原阶段限幅），用控制器标称位移和旋转预测目标误差减少量，以毫米计；旋转按 5 厘米力臂折算。其余阶段逻辑继承 v8。局部反例：目标位姿已到达时，闭爪与松爪均为 0 分，携碗中松手也不会被识别。
- R2（reward_v2）：先消除上述平分，再检验自由空间加速是否足以省步。与阶段要求不符的夹爪方向扣 300 分，超过两个合法指令间几何分差上界（约 260）；这是显式优先级。候选仍保持原夹爪指令，因此本轮闭环与 R1 的差异仅来自候选范围收窄：只在空手扫描、接近和撤回等列明阶段允许加速。接触、持物搬运、释放沿用 v8 动作。
- 筛选口径：开发集不得丢失基线成功；首先比较成功数，其次在共同成功任务比较总步数。冻结候选后与 v8 配对检查另外七个变体，每类一个（46、784、1203、2403、1972、403、1618）。复选发生回退就保留 v8 为部署基线。七个变体的历史表现已公开，这次是按任务隔离的小规模复选。
- R3（reward_v3）消融：R1 在 30 和 1931 保住成功且分别省 29、27 步。据此把 R2 的夹爪约束与 R1 的全阶段候选组合。两候选的夹爪指令均与阶段匹配，R3 在这一候选集合上与 R1 每步必然同选；对外部候选动作则能识别提前松爪。单独复跑开发集验证该预期。
- 最终布局留出检查：在冻结 R3 后，用 random.Random(733).sample 从剩余布局的排序 ID 中抽 8 个（1939、1940、1941、1958、1960、1967、1973、1974），抽样只读类别和 ID。预算 16 局，v8 与 R3 同条件配对，任一丢失原有成功均不替换正式基线。完成后结束本轮搜索。

开发集实测（单元格为策略步，超时计 500）：

| 变体 ID | v8 | R1 | R2 | R3 |
| --- | ---: | ---: | ---: | ---: |
| 30 背景 | 408 | 379 | 397 | 379 |
| 1931 杂物 | 400 | 373 | 394 | 373 |
| 1961 位移 | 超时 | 超时 | 超时 | 超时 |

四者均 2/3。共同成功任务总步数依次为 808、752、791、752。R1 的松爪反例被 R3 修复，R2 缩小加速范围后丢失了部分步数收益。R3 进入复选。基线任务 30 历史为 406 步，本机为 408；表中全部使用本机配对重跑。失败任务 1961 上，R3 最终抽屉位移约 −0.160 米，碗距目标仍有 0.367 米；即使已拉开抽屉，整局仍记失败。

**评分核对。** 在任务 30 重放完全相同的前五个动作，分别执行 R3 选中指令、保持、反向三种动作。执行前打分依次为 57.43、0、−64.33；执行后一帧测得接近目标的等效距离分别为 11.83、7.00、4.44 毫米。排序一致，绝对值和符号会受惯性、跟踪滞后影响。R2 的独立开发轨迹 397 步上，预测与实测的 Spearman 相关系数 0.790，5 步预测为正但实测退后。分数用于同一状态下的动作排序，不宜累加为任务成功率。5 厘米旋转力臂是设计取值，夹爪规则基于当前策略的阶段判断，视觉定位错误时可能仍给错误目标高分。

**复现。** 在项目根目录使用 README 的 OSMesa 命令，将 solver 换成 nopriv_v8、reward_v1、reward_v2 或 reward_v3，开发集使用 `--task_ids 30 1931 1961`；基线省略 `--trace_scores`。复选和留出 ID 见上文。前缀分支对照使用同一环境执行 `python tools/audit_action_ranking.py --task_id 30 --prefix_steps 5`。原始记录在 results/reward_*.json，包含逐任务步数、环境成功标签、阶段历史及耗时；早期报告的 mode 字段可能显示 smoke，以实际 task_id 清单为准。

冻结 R3 在七类复选的 2,629 个执行动作上，预测与实测等效进展的 Spearman 相关系数为 0.726。预测中位数 47.52，实测中位数 11.67 毫米，有 39 步预测为正而实测为负。相邻帧共享轨迹，样本数不能当作独立试验次数。此检查只覆盖实际选中动作；同一观测下不同动作的直接比较见前缀分支对照。

**冻结后的配对结果**

| 集合 | v8 成功 | R3 成功 | 共同成功 | 新增 | 退化 | 共同超时 | 共同成功平均步数 v8 → R3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 七类复选 | 7/7 | 7/7 | 7 | 0 | 0 | 0 | 409.7 → 375.6 |
| 随机布局留出 | 6/8 | 5/8 | 5 | 0 | 1 | 2 | 408.2 → 384.4 |

七类复选里每个任务均节省步数，合计减少 8.33%。布局 1974 的阶段历史首次分歧出现在 LIFT_BOWL 之后：v8 直接去暂存碗，R3 返回 PRE_BOWL，重复抓取两次才进入暂存，最后在 DESCEND_BOWL 用尽预算。日志可以定位重试，无法从阶段名确定首次抓取失效的物理原因。按预定门槛淘汰 R3 加速策略，保留其动作评分函数，交付 nopriv_v8_scored。该版本每步只执行 v8 的原指令，外部仍可以对同一步的其他候选单独打分。完整 324 变体属于历史 v8 测试，本次新实验覆盖 18 个不同变体。

保留版回归：任务 1974，成功=True，425 步，逐步打分共 425 条。另对 64 组固定随机末端姿态与目标验证动作与 v8 逐元素一致，reset 后清除上一步评分上下文。
