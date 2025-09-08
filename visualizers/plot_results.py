import matplotlib.pyplot as plt
import numpy as np
from .plot_graph import GraphVisualizer


class ResultsVisualizer:
    def __init__(self, config=None):
        self.config = config
        self.graph_visualizer = GraphVisualizer(config)

    def visualize_all(self, results):
        """Create comprehensive visualizations for all results"""
        for graph_type, trials in results.items():
            for i, trial in enumerate(trials):
                self._visualize_single_trial(trial, f"{graph_type} - Trial {i + 1}")

    def _visualize_single_trial(self, trial, title):
        """Visualize results for a single trial"""
        G = trial['graph']
        ground_truth = trial['ground_truth']
        solutions = trial['solutions']
        labeled_indices = trial['labeled_indices']

        # Create a comprehensive figure
        fig = plt.figure(figsize=(20, 12))
        fig.suptitle(title, fontsize=16)

        # Create subplot grid
        gs = fig.add_gridspec(3, 4)

        # Plot 1: Graph structure with ground truth
        ax1 = fig.add_subplot(gs[0, 0])
        self.graph_visualizer.draw_graph(G, ground_truth, "Ground Truth", ax1)

        # Plot 2-4: Different solutions
        methods = list(solutions.keys())
        for j, method in enumerate(methods):
            ax = fig.add_subplot(gs[0, j + 1])
            self.graph_visualizer.draw_graph(G, solutions[method], f"{method} Solution", ax)

        # Plot 5: Labeled nodes
        ax5 = fig.add_subplot(gs[1, 0])
        self.graph_visualizer.draw_labeled_nodes(G, labeled_indices, ax5, "Labeled Nodes")

        # Plot 6: Edge weights
        ax6 = fig.add_subplot(gs[1, 1])
        self.graph_visualizer.draw_edge_weights(G, ax6, "Edge Weights")

        # Plot 7: Comparison scatter plots
        ax7 = fig.add_subplot(gs[1, 2:])
        colors = plt.cm.Set3(np.linspace(0, 1, len(methods)))
        for j, method in enumerate(methods):
            ax7.scatter(ground_truth, solutions[method],
                        alpha=0.6, color=colors[j], label=method, s=30)
        ax7.plot([-3, 3], [-3, 3], 'k--', alpha=0.3)
        ax7.set_xlabel('Ground Truth')
        ax7.set_ylabel('Predicted')
        ax7.legend()
        ax7.set_title('Prediction vs Ground Truth')
        ax7.grid(True, alpha=0.3)

        # Plot 8: Error distribution
        ax8 = fig.add_subplot(gs[2, 0:2])
        errors = []
        for method in methods:
            error = np.abs(solutions[method] - ground_truth)
            errors.append(error)

        ax8.boxplot(errors, labels=methods)
        ax8.set_title('Absolute Error Distribution')
        ax8.tick_params(axis='x', rotation=45)
        ax8.grid(True, alpha=0.3)

        # Plot 9: Additional info (e.g., convergence)
        ax9 = fig.add_subplot(gs[2, 2])
        if 'Iterative' in trial['additional_info'] and 'convergence_history' in trial['additional_info']['Iterative']:
            history = trial['additional_info']['Iterative']['convergence_history']
            ax9.plot(history)
            ax9.set_yscale('log')
            ax9.set_title('Iterative Method Convergence')
            ax9.set_xlabel('Iteration')
            ax9.set_ylabel('Max Change')
            ax9.grid(True, alpha=0.3)
        else:
            ax9.text(0.5, 0.5, 'No convergence data',
                     ha='center', va='center', transform=ax9.transAxes)
            ax9.set_title('Convergence Data')

        # Plot 10: Residual plot
        ax10 = fig.add_subplot(gs[2, 3])
        for j, method in enumerate(methods):
            residuals = solutions[method] - ground_truth
            ax10.scatter(ground_truth, residuals, alpha=0.6, color=colors[j], label=method, s=30)
        ax10.axhline(y=0, color='k', linestyle='--', alpha=0.3)
        ax10.set_xlabel('Ground Truth')
        ax10.set_ylabel('Residuals')
        ax10.set_title('Residual Plot')
        ax10.legend()
        ax10.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        # Also create graph properties visualization
        self.graph_visualizer.draw_graph_properties(G, f"{title} - Graph Properties")
        plt.show()

        # Print metrics for this trial
        print(f"\n{title} Metrics:")
        for method, metric in trial['metrics'].items():
            print(f"  {method}: MSE={metric['mse']:.4f}, MAE={metric['mae']:.4f}, "
                  f"Corr={metric['correlation']:.4f}, MaxError={metric['max_error']:.4f}")