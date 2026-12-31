"""Score candidate actions before execution while preserving the v8 rollout."""
from versions import reward_v3


class ScoredSolver(reward_v3.ScoredSolver):
    def allow_acceleration(self):
        return False
