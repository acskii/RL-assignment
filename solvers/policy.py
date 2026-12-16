from .base import BaseRLSolver, Policy, ValueFunction
from typing import Optional, Tuple
import random
from gridworld import GridWorld

class PolicyIterationSolver(BaseRLSolver):
    def __init__(self, env: GridWorld, seed: Optional[int] = 42) -> None:
        super().__init__(env)
        self.rng = random.Random(seed)

    def solve(self, theta: float = 1e-8, max_policy_iters: int = 200) -> Tuple[ValueFunction, ValueFunction, Policy, int]:
        pass