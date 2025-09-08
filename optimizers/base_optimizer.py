import abc

import numpy as np


class BaseOptimizer(abc.ABC):
    def __init__(self, config=None):
        self.config = config
    
    @abc.abstractmethod
    def solve(self, G, labeled_indices, labeled_values):
        """Solve the optimization problem"""
        pass
    
    def _validate_input(self, G, labeled_indices, labeled_values):
        """Validate input parameters"""
        n = len(G)
        if len(labeled_indices) != len(labeled_values):
            raise ValueError("labeled_indices and labeled_values must have same length")
        if max(labeled_indices) >= n:
            raise ValueError("labeled_indices contains invalid node indices")
    
    def _get_initial_solution(self, n, labeled_indices, labeled_values):
        """Get initial solution with labeled values set"""
        solution = np.zeros(n)
        solution[labeled_indices] = labeled_values
        return solution
