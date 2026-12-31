"""Use gripper-aware scoring with the full R1 candidate set."""
from versions import reward_v1, reward_v2


class ScoredSolver(reward_v1.ScoredSolver):
    make_score = reward_v2.ActionScore
