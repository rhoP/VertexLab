import numpy as np

class ResultsEvaluator:
    def __init__(self):
        pass
    
    def create_summary_statistics(self, results):
        """Create summary statistics across all trials"""
        summary = {}
        
        for graph_type, trials in results.items():
            summary[graph_type] = {}
            
            # Get all metric names from first trial
            metric_names = list(trials[0]['metrics'][list(trials[0]['metrics'].keys())[0]].keys())
            
            for metric in metric_names:
                summary[graph_type][metric] = {}
                
                method_names = list(trials[0]['metrics'].keys())
                for method in method_names:
                    values = [trial['metrics'][method][metric] for trial in trials]
                    summary[graph_type][metric][method] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'min': np.min(values),
                        'max': np.max(values),
                        'n_trials': len(values)
                    }
        
        return summary
    
    def print_summary(self, summary):
        """Print summary statistics in readable format"""
        print("Summary Statistics:")
        print("=" * 70)
        
        for graph_type, metrics in summary.items():
            print(f"\n{graph_type.upper()} GRAPHS:")
            print("-" * 40)
            
            for metric, methods in metrics.items():
                print(f"{metric.upper()}:")
                for method, stats in methods.items():
                    print(f"  {method:15}: {stats['mean']:.4f} ± {stats['std']:.4f} "
                          f"(range: {stats['min']:.4f}-{stats['max']:.4f})")
                print()
