import cvxpy as cp
import numpy as np

from .base_optimizer import BaseOptimizer


class LocalVariationOptimizer(BaseOptimizer):
    def __init__(self, config=None):
        super().__init__(config)
    
    def solve(self, G, labeled_indices, labeled_values):
        """Solve the local variation minimization problem"""
        self._validate_input(G, labeled_indices, labeled_values)
        n = len(G)
        
        # CVXPY implementation
        S = cp.Variable(n)
        
        # Build constraints
        constraints = [S[labeled_indices] == labeled_values]
        
        # Build objective: min max_{v in V} sum_{(x,v) in E} (1/l(x,v)) * |S(x) - S(v)|
        t = cp.Variable()
        objective = cp.Minimize(t)
        
        for node in G.nodes():
            local_var = 0
            for neighbor in G.neighbors(node):
                weight = G[node][neighbor]['weight']
                local_var += cp.abs(S[node] - S[neighbor]) / weight
            constraints.append(local_var <= t)
        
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
