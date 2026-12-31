"""
Standardized evaluation harness for LIBERO-plus libero_goal rule-based solvers.
Follows official LIBERO / LIBERO-plus evaluation convention:
  - OffScreenRenderEnv
  - env.seed(0) -> env.reset() -> env.set_init_state(init_states[0])
  - 10 dummy stabilization steps ([0,0,0,0,0,0,-1])
  - Up to max_steps policy steps, checking env.check_success()
Supports:
  - Stratified sample evaluation (fast iteration across all 7 perturbation categories)
  - Full 324-variant evaluation with multiprocessing
  - MP4 video recording (agentview + eye-in-hand side-by-side)
"""

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import imageio
import numpy as np

# Ensure local LIBERO config is used before importing libero
SOLVER_ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(SOLVER_ROOT, "configs", "libero_config"))
os.environ.setdefault("MUJOCO_GL", "egl")

TASK_PREFIX = "open_the_top_drawer_and_put_the_bowl_inside"
CLASSIFICATION_JSON = "/root/workspace/LIBERO-plus/libero/libero/benchmark/task_classification.json"


def load_solver_class(solver_path: str):
    spec = importlib.util.spec_from_file_location("solver_mod", solver_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Find solver class
    for name in dir(mod):
        obj = getattr(mod, name)
        if isinstance(obj, type) and hasattr(obj, "get_action") and hasattr(obj, "reset"):
            return obj
    raise RuntimeError(f"No solver class found in {solver_path}")


def get_target_tasks():
    from libero.libero import benchmark

    with open(CLASSIFICATION_JSON) as f:
        cls_by_name = {x["name"]: x for x in json.load(f)["libero_goal"]}

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    tasks = []
    for tid in range(suite.get_num_tasks()):
        t = suite.get_task(tid)
        if t.name.startswith(TASK_PREFIX + "_"):
            info = cls_by_name.get(t.name, {})
            tasks.append({
                "task_id": tid,
                "name": t.name,
                "short_name": t.name[len(TASK_PREFIX) + 1:],
                "category": info.get("category", "Unknown"),
                "difficulty_level": info.get("difficulty_level", -1),
            })
    return suite, tasks


def evaluate_single_task(args):
    (
        task_info,
        bddl_file,
        init_state,
        solver_path,
        max_steps,
        img_size,
        record_video_path,
        skip_set_init_for_robot_init,
        no_privileged,
        *options,
    ) = args
    trace_scores = bool(options and options[0])
    score_trace = []

    os.environ["LIBERO_CONFIG_PATH"] = os.path.join(SOLVER_ROOT, "configs", "libero_config")
    os.environ.setdefault("MUJOCO_GL", "egl")

    from libero.libero.envs import OffScreenRenderEnv

    tid = task_info["task_id"]

    solver_cls = load_solver_class(solver_path)
    solver = solver_cls()
    if trace_scores and not hasattr(solver, "score_action"):
        raise ValueError("--trace_scores requires a solver with per-step scoring support")

    t0 = time.time()
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=img_size,
        camera_widths=img_size,
    )
    env.seed(0)
    obs = env.reset()
    if not (skip_set_init_for_robot_init and task_info["category"] == "Robot Initial States"):
        obs = env.set_init_state(init_state)

    frames = []

    def capture(o):
        if record_video_path:
            ag = o["agentview_image"][::-1]
            wr = o["robot0_eye_in_hand_image"][::-1]
            frames.append(np.concatenate([ag, wr], axis=1))

    # 10 dummy stabilization steps (standard LIBERO evaluation protocol)
    for _ in range(10):
        obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        capture(obs)

    NON_PRIVILEGED_OBS_KEYS = (
        "agentview_image",
        "robot0_eye_in_hand_image",
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
        "robot0_gripper_qvel",
        "robot0_joint_pos",
        "robot0_joint_vel",
    )

    success = False
    steps_taken = 0
    for step in range(max_steps):
        if no_privileged:
            safe_obs = {k: obs[k] for k in NON_PRIVILEGED_OBS_KEYS if k in obs}
            action = solver.get_action(safe_obs)
        else:
            action = solver.get_action(env, obs)
        if trace_scores:
            pose_before = np.array(obs["robot0_eef_pos"])
            quat_before = np.array(obs["robot0_eef_quat"])
        obs, reward, done, info = env.step(action)
        if trace_scores:
            from scipy.spatial.transform import Rotation
            # Post-step observations go only to this independent audit.
            actual_delta = (Rotation.from_quat(obs["robot0_eef_quat"])
                            * Rotation.from_quat(quat_before).inv())
            scorer = solver.score_action
            measured_pos = np.asarray(obs["robot0_eef_pos"]) - pose_before
            pos_gain = np.linalg.norm(scorer.position_error) - np.linalg.norm(
                scorer.position_error - measured_pos)
            rot_gain = scorer.rotation_error.magnitude() - (
                scorer.rotation_error * actual_delta.inv()).magnitude()
            score_trace.append({"step": step + 1, "action": action.tolist(),
                                "score": solver.last_score,
                                "observed_progress_mm": float(1000 * (pos_gain + 0.05 * rot_gain))})
        steps_taken = step + 1
        capture(obs)
        if env.check_success():
            success = True
            # Capture a few extra frames to show resting state in video
            if record_video_path:
                for _ in range(15):
                    obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                    capture(obs)
            break

    sim = env.env.sim
    drawer_qpos = float(sim.data.get_joint_qpos("wooden_cabinet_1_top_level"))
    bowl_pos = sim.data.body_xpos[sim.model.body_name2id("akita_black_bowl_1_main")].copy()
    top_reg_pos = sim.data.site_xpos[sim.model.site_name2id("wooden_cabinet_1_top_region")].copy()
    bowl_to_reg = np.linalg.norm(bowl_pos - top_reg_pos)

    if record_video_path and frames:
        os.makedirs(os.path.dirname(record_video_path), exist_ok=True)
        imageio.mimsave(record_video_path, frames, fps=20)

    env.close()
    elapsed = time.time() - t0

    return {
        "task_id": tid,
        "name": task_info["name"],
        "short_name": task_info["short_name"],
        "category": task_info["category"],
        "difficulty_level": task_info["difficulty_level"],
        "success": success,
        "steps": steps_taken,
        "final_state": solver.state,
        "state_history": solver.state_history,
        "drawer_qpos": round(drawer_qpos, 4),
        "bowl_pos": [round(float(x), 4) for x in bowl_pos],
        "top_reg_pos": [round(float(x), 4) for x in top_reg_pos],
        "bowl_to_reg_dist": round(float(bowl_to_reg), 4),
        "elapsed_s": round(elapsed, 2),
        **({"score_trace": score_trace} if trace_scores else {}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", required=True, help="Path to solver python file")
    parser.add_argument(
        "--mode",
        choices=["smoke", "layout_and_init", "layout_only", "init_only", "hard", "stratified", "full"],
        default="smoke",
    )
    parser.add_argument("--max_steps", type=int, default=450)
    parser.add_argument("--img_size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out_json", default=None)
    parser.add_argument("--video_dir", default=None)
    parser.add_argument("--skip_set_init_for_robot_init", action="store_true")
    parser.add_argument("--no_privileged", action="store_true", help="Pass ONLY sanitized visual+proprio obs (no env/sim)")
    parser.add_argument("--task_ids", type=int, nargs="+", help="Evaluate these task IDs in place of the mode selection")
    parser.add_argument("--trace_scores", action="store_true",
                        help="Record pre-action scores and realized waypoint progress for scored solvers")
    args = parser.parse_args()
    if args.trace_scores and (not args.no_privileged or not args.out_json):
        parser.error("--trace_scores requires --no_privileged and --out_json")

    suite, all_tasks = get_target_tasks()
    by_cat = defaultdict(list)
    for t in all_tasks:
        by_cat[t["category"]].append(t)

    if args.task_ids:
        requested = set(args.task_ids)
        selected = [t for t in all_tasks if t["task_id"] in requested]
        if len(selected) != len(requested):
            parser.error("task_ids includes a task outside this benchmark task family")
    elif args.mode == "smoke":
        # 1 from each non-layout cat + 6 layout (add + moved_level1..5) + 2 robot init
        selected = []
        for cat in sorted(by_cat.keys()):
            items = by_cat[cat]
            if cat == "Objects Layout":
                selected.extend([items[0], items[10], items[27], items[35], items[41], items[-1]])
            elif cat == "Robot Initial States":
                selected.extend([items[0], items[-1]])
            else:
                selected.append(items[0])
    elif args.mode == "layout_and_init":
        selected = by_cat["Objects Layout"] + by_cat["Robot Initial States"]
    elif args.mode == "layout_only":
        selected = by_cat["Objects Layout"]
    elif args.mode == "init_only":
        selected = by_cat["Robot Initial States"]
    elif args.mode == "hard":
        # All 45 Objects Layout + All 45 Robot Initial States + 2 from each visual/language cat = 100 tasks
        selected = []
        for cat in sorted(by_cat.keys()):
            items = by_cat[cat]
            if cat in ("Objects Layout", "Robot Initial States"):
                selected.extend(items)
            else:
                selected.extend(items[:2])
    elif args.mode == "stratified":
        selected = []
        for cat in sorted(by_cat.keys()):
            items = by_cat[cat]
            selected.extend(items[:10])
    else:  # full
        selected = all_tasks

    mode = "task_ids" if args.task_ids else args.mode
    print(f"Evaluating {args.solver} on {len(selected)} tasks (mode={mode}, workers={args.workers})...")
    t_start = time.time()

    job_args = []
    for t in selected:
        vpath = None
        if args.video_dir:
            vpath = os.path.join(args.video_dir, f"{t['category'].replace(' ', '_')}_{t['short_name']}.mp4")
        bddl_file = suite.get_task_bddl_file_path(t["task_id"])
        init_state = suite.get_task_init_states(t["task_id"])[0]
        job_args.append((
            t,
            bddl_file,
            init_state,
            args.solver,
            args.max_steps,
            args.img_size,
            vpath,
            args.skip_set_init_for_robot_init,
            args.no_privileged,
            args.trace_scores,
        ))

    results = []
    if args.workers <= 1:
        for ja in job_args:
            r = evaluate_single_task(ja)
            results.append(r)
            status = "PASS" if r["success"] else "FAIL"
            print(
                f"  [{status}] {r['category']:22s} | {r['short_name']:42s} | "
                f"steps={r['steps']:3d} | state={r['final_state']:18s} | "
                f"drawer={r['drawer_qpos']:6.3f} | d_bowl={r['bowl_to_reg_dist']:.3f}",
                flush=True,
            )
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futs = [ex.submit(evaluate_single_task, ja) for ja in job_args]
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                status = "PASS" if r["success"] else "FAIL"
                print(
                    f"  [{status}] {r['category']:22s} | {r['short_name']:42s} | "
                    f"steps={r['steps']:3d} | state={r['final_state']:18s} | "
                    f"drawer={r['drawer_qpos']:6.3f} | d_bowl={r['bowl_to_reg_dist']:.3f}",
                    flush=True,
                )

    results.sort(key=lambda x: x["task_id"])
    total = len(results)
    passed = sum(1 for r in results if r["success"])
    elapsed_total = time.time() - t_start

    print("\n" + "=" * 80)
    print(f"SUMMARY: {passed}/{total} ({100.0 * passed / max(total, 1):.2f}%) in {elapsed_total:.1f}s")
    print("=" * 80)
    cat_stats = defaultdict(lambda: [0, 0])
    for r in results:
        cat_stats[r["category"]][1] += 1
        if r["success"]:
            cat_stats[r["category"]][0] += 1
    for cat in sorted(cat_stats.keys()):
        p, n = cat_stats[cat]
        print(f"  {cat:25s}: {p:3d}/{n:3d} ({100.0 * p / n:6.2f}%)")

    fails = [r for r in results if not r["success"]]
    if fails:
        print(f"\nFailed tasks ({len(fails)}):")
        for r in fails[:25]:
            print(
                f"  - {r['category']} | {r['short_name']} | final_state={r['final_state']} | "
                f"drawer={r['drawer_qpos']} | bowl={r['bowl_pos']} | reg={r['top_reg_pos']} | "
                f"hist={'->'.join(r['state_history'][-5:])}"
            )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        payload = {
            "solver": args.solver,
            "mode": mode,
            "passed": passed,
            "total": total,
            "success_rate": round(passed / max(total, 1), 6),
            "elapsed_s": round(elapsed_total, 2),
            "by_category": {k: {"passed": v[0], "total": v[1], "rate": round(v[0] / v[1], 4)} for k, v in cat_stats.items()},
            "results": results,
        }
        with open(args.out_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
