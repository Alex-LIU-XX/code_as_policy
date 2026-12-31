"""Contact-conservative candidate search and phase-compatible gripper scoring."""
import numpy as np
from versions import reward_v1


class ActionScore(reward_v1.ActionScore):
    def __call__(self, action):
        progress_mm = super().__call__(action)
        # The Panda gripper uses sign commands. Separate incompatible commands
        # by more than the full range of one-step geometric progress.
        wrong_gripper = np.sign(action[6]) != np.sign(self.gripper)
        return progress_mm - 300.0 * wrong_gripper


class ScoredSolver(reward_v1.ScoredSolver):
    make_score = ActionScore

    def allow_acceleration(self):
        return self.state in {"SCAN_BOWL_1", "SCAN_BOWL_2", "SCAN_CABINET", "PRE_BOWL",
                              "PRE_HANDLE", "REFINE_BOWL", "RETRACT_HANDLE", "ESCAPE_INIT"}
