"""Replay a short prefix from the official initial state for each one-step alternative."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from eval_runner import get_target_tasks
from versions.reward_v3 import ScoredSolver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task_id", type=int, default=30)
    parser.add_argument("--prefix_steps", type=int, default=5)
    args = parser.parse_args()
    if args.prefix_steps < 0:
        parser.error("prefix_steps must be nonnegative")
    from libero.libero.envs import OffScreenRenderEnv

    suite, tasks = get_target_tasks()
    if args.task_id not in {t["task_id"] for t in tasks}:
        parser.error("Task ID outside drawer-and-bowl family")
    init = suite.get_task_init_states(args.task_id)[0]
    rows = []
    for name in ("selected", "hold", "reverse"):
        env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(args.task_id),
                                 camera_heights=128, camera_widths=128)
        try:
            env.seed(0)
            env.reset()
            obs = env.set_init_state(init)
            for _ in range(10):
                obs, *_ = env.step([0.] * 6 + [-1.])
            solver = ScoredSolver()
            for i in range(args.prefix_steps + 1):
                safe = {k: obs[k] for k in ("robot0_eef_pos", "robot0_eef_quat",
                                            "robot0_gripper_qpos", "robot0_eye_in_hand_image")}
                action = solver.get_action(safe)
                if i < args.prefix_steps:
                    obs, *_ = env.step(action)
            if name == "hold":
                action[:6] = 0
            elif name == "reverse":
                action[:6] *= -1
            pose = np.r_[obs["robot0_eef_pos"], obs["robot0_eef_quat"]]
            if rows and not np.allclose(pose, rows[0]["pose"], atol=1e-7, rtol=0):
                raise RuntimeError("Prefix mismatch")
            score = solver.score_action(action)
            after, *_ = env.step(action)
            delta = after["robot0_eef_pos"] - pose[:3]
            dr = Rotation.from_quat(after["robot0_eef_quat"]) * Rotation.from_quat(pose[3:]).inv()
            context = solver.score_action
            measured = (np.linalg.norm(context.position_error)
                        - np.linalg.norm(context.position_error - delta)
                        + 0.05 * (context.rotation_error.magnitude()
                                  - (context.rotation_error * dr.inv()).magnitude()))
            rows.append(dict(candidate=name, pose=pose.tolist(), action=action.tolist(),
                             predicted=score, measured_mm=1000 * measured))
        finally:
            env.close()
    print(json.dumps(dict(task_id=args.task_id, prefix_steps=args.prefix_steps, rows=rows)))


if __name__ == "__main__":
    main()
