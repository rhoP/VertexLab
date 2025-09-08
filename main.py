from evaluators import MetricsCalculator, ResultsEvaluator
from graph import GraphGenerator
from optimizers import LipschitzOptimizer, LocalVariationOptimizer, IterativeOptimizer
from utils.config import Config
from visualizers import ResultsVisualizer


class VertexLabelingComparison:
    def __init__(self, config=None):
        self.config = config or Config()
        self.results = {}

    def run_comparison(self, graph_types=None, n_trials=None):
        """Run comprehensive comparison across different graph types"""
        graph_types = graph_types or self.config.graph_types
        n_trials = n_trials or self.config.n_trials

        all_results = {}
        graph_generator = GraphGenerator(self.config)

        for graph_type in graph_types:
            print(f"Testing {graph_type} graphs...")
            graph_results = []

            for trial in range(n_trials):
                # Generate graph and labels
                G, ground_truth, labeled_indices, labeled_values = graph_generator.generate_graph_and_labels(
                    graph_type, trial_seed=self.config.seed + trial)

                # Solve with different methods
                optimizers = {
                    'Lipschitz': LipschitzOptimizer(self.config),
                    'LocalVariation': LocalVariationOptimizer(self.config),
                    'Iterative': IterativeOptimizer(self.config)
                }

                solutions = {}
                objectives = {}
                additional_info = {}

                for name, optimizer in optimizers.items():
                    print(f"  Solving {name}...")
                    result = optimizer.solve(G, labeled_indices, labeled_values)
                    solutions[name] = result['solution']
                    objectives[name] = result.get('objective_value', None)
                    if 'additional_info' in result:
                        additional_info[name] = result['additional_info']

                # Evaluate
                metrics_calc = MetricsCalculator()
                metrics = metrics_calc.calculate_all_metrics(ground_truth, solutions)

                graph_results.append({
                    'graph': G,
                    'ground_truth': ground_truth,
                    'labeled_indices': labeled_indices,
                    'solutions': solutions,
                    'objectives': objectives,
                    'metrics': metrics,
                    'additional_info': additional_info
                })

            all_results[graph_type] = graph_results

        self.results = all_results
        return all_results

    def visualize_results(self):
        """Create comprehensive visualizations"""
        if not self.results:
            print("No results to visualize. Run comparison first.")
            return

        visualizer = ResultsVisualizer(self.config)
        visualizer.visualize_all(self.results)

    def create_summary(self):
        """Create summary statistics"""
        if not self.results:
            print("No results to summarize.")
            return

        evaluator = ResultsEvaluator()
        summary = evaluator.create_summary_statistics(self.results)
        evaluator.print_summary(summary)
        return summary


if __name__ == "__main__":
    # Example usage with custom configuration
    config = Config(
        n_nodes=20,
        n_labeled=5,
        n_trials=2,
        graph_types=['random', 'small_world']
    )

    comparator = VertexLabelingComparison(config)
    results = comparator.run_comparison()
    comparator.visualize_results()
    summary = comparator.create_summary()
