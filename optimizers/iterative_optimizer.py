import numpy as np

from .base_optimizer import BaseOptimizer


class IterativeOptimizer(BaseOptimizer):
    def __init__(self, config=None):
        super().__init__(config)
    
    def solve(self, G, labeled_indices, labeled_values, max_iter=None, tol=None):
        """Solve using iterative relaxation"""
        max_iter = max_iter or getattr(self.config, 'max_iter', 1000)
        tol = tol or getattr(self.config, 'tol', 1e-6)
        
        self._validate_input(G, labeled_indices, labeled_values)
        n = len(G)
        S = self._get_initial_solution(n, labeled_indices, labeled_values)
        
        # Create adjacency matrix with weights
        adj_matrix = np.zeros((n, n))
        for u, v in G.edges():
            weight = G[u][v]['weight']
            adj_matrix[u, v] = 1/weight
            adj_matrix[v, u] = 1/weight
        
        # Degree matrix
        degree = adj_matrix.sum(axis=1)
        
        history = []
        for iteration in range(max_iter):
            S_new = S.copy()
            
            for i in range(n):
                if i not in labeled_indices:
                    # Weighted average of neighbors
                    weighted_sum = np.dot(adj_matrix[i], S)
                    S_new[i] = weighted_sum / degree[i] if degree[i] > 0 else 0
            
            change = np.max(np.abs(S_new - S))
            history.append(change)
            
            if change < tol:
                break
                
            S = S_new
        
        return {
            'solution': S,
            'objective_value': None,
            'status': 'converged' if change < tol else 'max_iter_reached',
            'additional_info': {
                'iterations': iteration + 1,
                'final_change': change,
                'convergence_history': history
            }
        }
