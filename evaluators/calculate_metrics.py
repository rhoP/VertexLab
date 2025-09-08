import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

class MetricsCalculator:
    def __init__(self):
        pass
    
    def calculate_all_metrics(self, ground_truth, solutions):
        """Calculate multiple metrics for all solutions"""
        metrics = {}
        
        for name, prediction in solutions.items():
            metrics[name] = self._calculate_single_metrics(ground_truth, prediction)
        
        return metrics
    
    def _calculate_single_metrics(self, ground_truth, prediction):
        """Calculate metrics for a single solution"""
        return {
            'mse': mean_squared_error(ground_truth, prediction),
            'mae': mean_absolute_error(ground_truth, prediction),
            'rmse': np.sqrt(mean_squared_error(ground_truth, prediction)),
            'correlation': np.corrcoef(ground_truth, prediction)[0, 1],
            'max_error': np.max(np.abs(ground_truth - prediction))
        }
