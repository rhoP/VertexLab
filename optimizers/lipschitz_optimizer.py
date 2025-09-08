import cvxpy as cp
import numpy as np

from .base_optimizer import BaseOptimizer


class LipschitzOptimizer(BaseOptimizer):
    def __init__(self, config=None):
        super().__init__(config)
    
    def solve(self, G, labeled_indices, labeled_values):
        """Solve the Lipschitz regularization problem"""
        self._validate_input(G, labeled_indices, labeled_values)
        n = len(G)
        
        # CVXPY implementation
        S = cp.Variable(n)
        
        # Build constraints: S[labeled_indices] = labeled_values
        constraints = [S[labeled_indices] == labeled_values]
        
        # Build objective: min max_{(x,y) in E} (1/l(x,y)) * |S(x) - S(y)|
        t = cp.Variable()
        objective = cp.Minimize(t)
        
        for u, v in G.edges():
            weight = G[u][v]['weight']
            constraints.append(cp.abs(S[u] - S[v]) / weight <= t)
        
        prob = cp.Problem(objective, constraints)
        result = prob.solve(verbose=False)
        
        return {
            'solution': S.value,
            'objective_value': prob.value,
            'status': prob.status,
            'additional_info': {
                'constraints': len(constraints),
                'variables': n + 1
            }
        }
