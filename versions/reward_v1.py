"""One-step geometric progress for a candidate OSC_POSE command, before execution."""
import numpy as np
from scipy.spatial.transform import Rotation
from versions import nopriv_v8


class ActionScore:
    """A snapshot of the observation-derived waypoint used to generate one action."""

    def __init__(self, position_error, rotation_error, gripper):
        self.position_error = np.asarray(position_error).copy()
        self.rotation_error = Rotation.from_matrix(rotation_error)
        self.gripper = gripper

    def __call__(self, action):
        """Millimetres of predicted equivalent progress. Higher ranks first."""
        a = np.asarray(action, dtype=float)
        if a.shape != (7,) or not np.isfinite(a).all() or (abs(a) > 1).any():
            raise ValueError("Expected seven finite controller commands in [-1, 1]")
        # OSC_POSE maps unit commands to 5 cm and 0.5 radians in world coordinates.
        pos_gain = np.linalg.norm(self.position_error) - np.linalg.norm(self.position_error - 0.05 * a[:3])
        delta = Rotation.from_rotvec(0.5 * a[3:6])
        rot_gain = self.rotation_error.magnitude() - (self.rotation_error * delta.inv()).magnitude()
        # Express rotation as arc length at a nominal 5 cm grasp radius.
        return float(1000 * (pos_gain + 0.05 * rot_gain))


class ScoredSolver(nopriv_v8.NoPrivTopDrawerBowlSolverV8):
    def reset(self):
        super().reset()
        self.score_action = None
        self.last_score = None

    def allow_acceleration(self):
        return True

    def _compute_action(self, eef_pos, eef_mat, target_pos, target_mat, gripper,
                        kp_pos=13.0, kp_ori=5.0, max_pos_cmd=1.0, max_ori_cmd=1.0):
        base = super()._compute_action(eef_pos, eef_mat, target_pos, target_mat, gripper,
                                       kp_pos, kp_ori, max_pos_cmd, max_ori_cmd)
        self.score_action = self.make_score(target_pos - eef_pos, target_mat @ eef_mat.T, gripper)
        options = [base]
        if self.allow_acceleration():
            fast = base.copy()
            fast[:3] = np.clip(1.5 * base[:3], -max_pos_cmd, max_pos_cmd)
            options.append(fast)
        selected = max(options, key=self.score_action)
        self.last_score = self.score_action(selected)
        return selected

    make_score = ActionScore
