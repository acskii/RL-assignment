from .base import BaseRLSolver, Policy, ValueFunction
from typing import Tuple

class ValueIterationSolver(BaseRLSolver):
    def solve(self, theta: float = 1e-8, max_iterations: int = 2000) -> Tuple[ValueFunction, ValueFunction, Policy, int]:
        # Not implemented yet
        pass