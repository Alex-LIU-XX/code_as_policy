# code_as_policy

100% **Rule-Based (Code-as-Policy)** solvers for the **LIBERO-plus** `libero_goal` benchmark task `open_the_top_drawer_and_put_the_bowl_inside` across **all 7 perturbation dimensions (324 variants)** — featuring **zero RL, zero neural networks, and zero learned weights**.

Both a **Privileged Oracle Rule-Based Solver (Phase A)** and a **Strictly Non-Privileged Pure-Observation Classical CV + Proprioception Solver (Phase B)** are included, along with all 19 versioned iterations, official 324-task JSON reports, detailed technical documentation, and 256×256 demo videos.

---

## Benchmark Results (Full 324 LIBERO-plus Variants)

| LIBERO-plus Perturbation Dimension | Tasks | Phase A: Privileged (`versions/solver_v9.py`, 450 steps) | Phase B: **Non-Privileged** (`versions/nopriv_v8.py`, 500 steps) |
| :--- | :---: | :---: | :---: |
| **Background Textures** | 45 | **45 / 45 (100.00%)** | **45 / 45 (100.00%)** |
| **Camera Viewpoints** | 48 | **48 / 48 (100.00%)** | **48 / 48 (100.00%)** |
| **Language Instructions** | 50 | **50 / 50 (100.00%)** | **50 / 50 (100.00%)** |
| **Light Conditions** | 50 | **50 / 50 (100.00%)** | **50 / 50 (100.00%)** |
| **Robot Initial States** | 45 | **45 / 45 (100.00%)** | **45 / 45 (100.00%)** |
| **Sensor Noise** | 41 | **41 / 41 (100.00%)** | **41 / 41 (100.00%)** |
| **Objects Layout** (`27 add_*` + `18 moved_*`) | 45 | **37 / 45 (82.22%)** | **36 / 45 (80.00%)** |
| **TOTAL (All 7 Dimensions)** | **324** | **316 / 324 (97.53%)** | **315 / 324 (97.22%)** |

> **Key Highlight**: Under strict non-privileged isolation (`eval_runner.py --no_privileged` — zero MuJoCo state access, using only `robot0_eye_in_hand_image` + proprioception), `nopriv_v8.py` achieves **100.00% on 6 of 7 dimensions (279 / 279)** and **315 / 324 (97.22%)** overall — within 1 task of the privileged simulator-oracle solver!

---

## How the Non-Privileged Solver Works (Summary)

For a full mathematical & code-level deep dive, read **[non_privileged_rule_based_solver_report.md](docs/non_privileged_rule_based_solver_report.md)**.

1. **Active Eye-in-Hand Perception**: Only uses `robot0_eye_in_hand_image` (completely ignoring `agentview_image`), making the policy inherently 100% invariant to `Camera Viewpoints` (48/48) and `Sensor Noise` (41/41).
2. **Monocular 3D Reconstruction via Fixed Hardware Kinematics**: Back-projects eye-in-hand pixels onto known physical task planes (`z = 0.905m` table, `0.925m` bowl rim, `1.089m` drawer handle, `1.128m` cabinet top) using Panda's fixed camera extrinsics and `fovy = 75°` pinhole geometry — no depth sensor or privileged poses needed.
3. **Global P99 White Balance Caching**: Anchors each RGB channel's 99th percentile on the wide overhead scan (`SCAN_BOWL_1`) and reuses the cached gain during close-up `REFINE_BOWL`, neutralizing all 50 `Light Conditions`.
4. **Classical Chromaticity & Multi-Ring Template Detectors**:
   - **Bowl (`detect_bowl_overhead`)**: Depth-scaled concentric matched filters combining achromatic textured interior + dark wall ring + gold lip + radial luminance drop, refined to `< 2mm` in `REFINE_BOWL`.
   - **Cabinet & Handle (`detect_handle_overhead`)**: World-coordinate 5mm integral-image matching with warm espresso-wood chromaticity (`V ∈ [24, 78]`, `R - B > 3.0`, `R >= G`) — cleanly separating dark wood cabinets from pitch-black tables (`table_25` etc., lifting `Background Textures` to 45/45) — followed by silver metallic handle-bar connected-component localization.
5. **Model-Free Collision Avoidance & Extended Reach**:
   - Stage-bowl-first decoupling + visual free-space staging selector (`pick_visual_stage_xy`) + 8-sector rim-clearance scoring (`select_visual_rim_dir`).
   - 55° rolled-wrist forward-pitched grasping (`_build_far_rolled_grasp`) for far-right `moved_level1..5` bowls (`r > 0.77m`) and hemisphere-aligned wrist symmetry to eliminate 180° singularities.
6. **Proprioceptive Closed-Loop Verification**: Uses gripper finger width `grip_w = qpos[0] - qpos[1]` for handle/bowl grasp & slip detection and `eef_y - pull_start_y >= 0.158m` for drawer-open verification, estimating the open drawer drop target via rigid-body offset `top_region_est = open_handle_pos + [0.0, -0.112, +0.002]`.

---

## Repository Structure

Start with the [代码库导览](docs/codebase-overview.md) for a repository tour. The [hl-experiment](../agent-skills/hl-experiment/SKILL.md) skill includes the experiment template. Its original archive is in `archives/`.

```text
code_as_policy/
├── README.md                                  # Overview & reproduction guide
├── docs/non_privileged_rule_based_solver_report.md # Detailed technical report (Chinese)
├── docs/iterations_log.md                          # Complete 19-version changelog (Phase A v1-v11 & Phase B nopriv_v1-v8)
├── eval_runner.py                             # Standardized LIBERO-plus evaluator (with --no_privileged)
├── record_demos.py                            # 256x256 side-by-side MP4 video recorder
├── configs/libero_config/config.yaml                  # Non-invasive LIBERO-plus path config
├── versions/                                  # All 19 immutable versioned solvers
│   ├── solver_v1.py .. solver_v11.py          # Phase A (Privileged; champion: solver_v9.py)
│   └── nopriv_v1.py .. nopriv_v8.py           # Phase B (Non-Privileged; champion: nopriv_v8.py)
├── results/                                   # 24 JSON evaluation reports
│   ├── v9_full324.json                        # Phase A official 324-task report (316/324)
│   └── nopriv_v8_full324.json                 # Phase B official 324-task report (315/324)
└── videos/                                    # 10 passing 256x256 dual-view MP4 demos across all 7 dimensions
```

---

## Demo Videos (`videos/`, 256×256 `agentview | eye-in-hand`)

| Video | Phase / Solver | Perturbation Dimension | Variant |
| :--- | :--- | :--- | :--- |
| [phaseA_v9_layout_add_10.mp4](videos/phaseA_v9_layout_add_10.mp4) | Phase A (`solver_v9.py`) | Objects Layout (Clutter) | `add_10` |
| [phaseA_v9_layout_moved_level5_sample1.mp4](videos/phaseA_v9_layout_moved_level5_sample1.mp4) | Phase A (`solver_v9.py`) | Objects Layout (Far Displaced) | `moved_level5_sample1` |
| [phaseB_nopriv_v8_bg_table_25.mp4](videos/phaseB_nopriv_v8_bg_table_25.mp4) | Phase B (`nopriv_v8.py`) | Background Textures (Black Table) | `table_25` |
| [phaseB_nopriv_v8_light_40.mp4](videos/phaseB_nopriv_v8_light_40.mp4) | Phase B (`nopriv_v8.py`) | Light Conditions | `light_40` |
| [phaseB_nopriv_v8_view_0_0_131.mp4](videos/phaseB_nopriv_v8_view_0_0_131.mp4) | Phase B (`nopriv_v8.py`) | Camera Viewpoints | `view_0_0_131` |
| [phaseB_nopriv_v8_lang_1.mp4](videos/phaseB_nopriv_v8_lang_1.mp4) | Phase B (`nopriv_v8.py`) | Language Instructions | `language_1` |
| [phaseB_nopriv_v8_noise_1.mp4](videos/phaseB_nopriv_v8_noise_1.mp4) | Phase B (`nopriv_v8.py`) | Sensor Noise | `noise_1` |
| [phaseB_nopriv_v8_init_494.mp4](videos/phaseB_nopriv_v8_init_494.mp4) | Phase B (`nopriv_v8.py`) | Robot Initial States | `initstate_494` |
| [phaseB_nopriv_v8_layout_add_10.mp4](videos/phaseB_nopriv_v8_layout_add_10.mp4) | Phase B (`nopriv_v8.py`) | Objects Layout (Clutter) | `add_10` |
| [phaseB_nopriv_v8_layout_moved_level5_sample1.mp4](videos/phaseB_nopriv_v8_layout_moved_level5_sample1.mp4) | Phase B (`nopriv_v8.py`) | Objects Layout (Far Displaced) | `moved_level5_sample1` |

---

## Reproduction

Requires a working [LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) Python environment (`robosuite`, `mujoco`, `opencv-python`, `scipy`, `imageio`). Update `configs/libero_config/config.yaml` to point to your local LIBERO-plus paths if needed.

```bash
# Phase B — Strictly Non-Privileged Pure-Observation Evaluation (Full 324 Tasks)
python eval_runner.py \
  --solver versions/nopriv_v8.py \
  --no_privileged --mode full --img_size 128 --max_steps 500 --workers 8 \
  --out_json results/nopriv_v8_full324.json

# Phase A — Privileged Rule-Based Evaluation (Full 324 Tasks)
python eval_runner.py \
  --solver versions/solver_v9.py \
  --mode full --img_size 64 --max_steps 450 --workers 8 \
  --out_json results/v9_full324.json

# Record 256x256 Dual-View Demo Videos
python record_demos.py
```

## Score a candidate action before execution

The scored solvers in `versions/reward_v*.py` reuse the observation-only drawer-and-bowl policy. Call the policy once per control tick, then reuse its current waypoint to score any seven-component OSC_POSE command for that tick.

```python
from versions.nopriv_v8_scored import ScoredSolver

solver = ScoredSolver()
solver.reset()                       # once per episode
action = solver.get_action(safe_obs)  # current observation from eval_runner
score = solver.score_action(action)
# solver.score_action(other_action) uses the same observation and waypoint.
```

Scores rank predicted local progress. The next observation is used only for optional auditing. Run a scored rollout from the repository root:

```bash
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1 \
  ../LIBERO-plus/.venv/bin/python eval_runner.py --solver versions/nopriv_v8_scored.py \
  --no_privileged --task_ids 30 --img_size 128 --max_steps 500 --workers 1 \
  --trace_scores --out_json results/scored_rollout.json
```

Each trace row stores the selected action, its pre-execution score and measured one-step waypoint progress. For the selection criteria, paired results and limitations, see the [iteration log](docs/iterations_log.md).

The default scored policy keeps v8's actions. The accelerated R3 candidate reduced mean steps from 409.7 to 375.6 across seven paired successes, then lost one baseline success in eight additional layout trials. The [per-action audit](results/reward_check_v3.json) and [same-state branch comparison](results/reward_branch_audit.json) show how predicted scores compare with measured progress.
