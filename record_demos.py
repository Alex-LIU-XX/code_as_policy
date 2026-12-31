"""Record representative 256x256 side-by-side MP4 demo videos for Phase A (v9) and Phase B (nopriv_v8)."""

import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

SOLVER_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SOLVER_ROOT)
os.environ["LIBERO_CONFIG_PATH"] = os.path.join(SOLVER_ROOT, "configs", "libero_config")
os.environ["MUJOCO_GL"] = "egl"

from eval_runner import evaluate_single_task, get_target_tasks


SPECS = [
    # Phase A (Privileged Rule-Based Champion: solver_v9.py)
    ("versions/solver_v9.py", False, 450, 1931, "phaseA_v9_layout_add_10.mp4"),
    ("versions/solver_v9.py", False, 450, 1972, "phaseA_v9_layout_moved_level5_sample1.mp4"),
    # Phase B (Non-Privileged Pure-Observation Champion: nopriv_v8.py, all 7 LIBERO-plus dimensions)
    ("versions/nopriv_v8.py", True, 500, 46, "phaseB_nopriv_v8_bg_table_25.mp4"),
    ("versions/nopriv_v8.py", True, 500, 2388, "phaseB_nopriv_v8_light_40.mp4"),
    ("versions/nopriv_v8.py", True, 500, 783, "phaseB_nopriv_v8_view_0_0_131.mp4"),
    ("versions/nopriv_v8.py", True, 500, 1202, "phaseB_nopriv_v8_lang_1.mp4"),
    ("versions/nopriv_v8.py", True, 500, 1617, "phaseB_nopriv_v8_noise_1.mp4"),
    ("versions/nopriv_v8.py", True, 500, 446, "phaseB_nopriv_v8_init_494.mp4"),
    ("versions/nopriv_v8.py", True, 500, 1931, "phaseB_nopriv_v8_layout_add_10.mp4"),
    ("versions/nopriv_v8.py", True, 500, 1972, "phaseB_nopriv_v8_layout_moved_level5_sample1.mp4"),
]


def main():
    suite, all_tasks = get_target_tasks()
    by_id = {t["task_id"]: t for t in all_tasks}
    video_dir = os.path.join(SOLVER_ROOT, "videos")
    os.makedirs(video_dir, exist_ok=True)

    jobs = []
    for solver_rel, no_priv, max_steps, tid, fname in SPECS:
        t = by_id[tid]
        bddl = suite.get_task_bddl_file_path(tid)
        init_state = suite.get_task_init_states(tid)[0]
        vpath = os.path.join(video_dir, fname)
        jobs.append((
            fname,
            (t, bddl, init_state, os.path.join(SOLVER_ROOT, solver_rel), max_steps, 256, vpath, False, no_priv),
        ))

    t0 = time.time()
    ctx = mp.get_context("spawn")
    passed = 0
    with ProcessPoolExecutor(max_workers=5, mp_context=ctx) as ex:
        fut_map = {ex.submit(evaluate_single_task, j): fn for fn, j in jobs}
        for fut in as_completed(fut_map):
            fn = fut_map[fut]
            r = fut.result()
            status = "PASS" if r["success"] else "FAIL"
            if r["success"]:
                passed += 1
            size_kb = os.path.getsize(os.path.join(video_dir, fn)) / 1024.0
            print(
                f"[{status}] {fn:50s} | {r['category']:21s} | steps={r['steps']:3d} | "
                f"state={r['final_state']:14s} | {size_kb:6.1f} KB",
                flush=True,
            )
    print(f"\nRecorded {passed}/{len(SPECS)} passing videos in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
