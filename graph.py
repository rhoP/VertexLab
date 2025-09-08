import networkx as nx
import numpy as np

from utils.config import Config


class GraphGenerator:
    def __init__(self, config=None):
        self.config = config or Config()
    
    def generate_graph(self, graph_type, n_nodes=None, seed=None):
        """Generate different types of graphs"""
        n_nodes = n_nodes or self.config.n_nodes
        seed = seed or self.config.seed
        
        np.random.seed(seed)
        
        if graph_type == 'random':
            G = nx.erdos_renyi_graph(n_nodes, 0.3, seed=seed)
        elif graph_type == 'small_world':
            G = nx.watts_strogatz_graph(n_nodes, 4, 0.3, seed=seed)
        elif graph_type == 'scale_free':
            G = nx.barabasi_albert_graph(n_nodes, 2, seed=seed)
        elif graph_type == 'grid':
            size = int(np.sqrt(n_nodes))
            G = nx.grid_2d_graph(size, size)
            G = nx.convert_node_labels_to_integers(G)
        else:
            raise ValueError(f"Unknown graph type: {graph_type}")
        
        # Add random edge weights
        for u, v in G.edges():
            G[u][v]['weight'] = np.random.uniform(0.1, 2.0)
            
        return G
    
    def generate_labels(self, G, n_labeled=None, seed=None):
        """Generate ground truth labels and observed subset"""
        n_labeled = n_labeled or self.config.n_labeled
        seed = seed or self.config.seed
        
        np.random.seed(seed)
        n = len(G)
        
        # Create smooth ground truth labels using graph structure
        ground_truth = np.random.normal(0, 1, n)
        
        # # Smooth using random walks (simulate diffusion)
        # for _ in range(100):
        #     new_truth = ground_truth.copy()
        #     for node in G.nodes():
        #         neighbors = list(G.neighbors(node))
        #         if neighbors:
        #             weights = [G[node][nbr]['weight'] for nbr in neighbors]
        #             weights = np.array(weights) / sum(weights)
        #             new_truth[node] = 0.8 * ground_truth[node] + 0.2 * np.dot(weights, ground_truth[neighbors])
        #     ground_truth = new_truth
        #
        # Normalize
        ground_truth = (ground_truth - ground_truth.mean()) / ground_truth.std()
        
        # Select labeled vertices
        labeled_indices = np.random.choice(n, n_labeled, replace=False)
        labeled_values = ground_truth[labeled_indices]
        
        return ground_truth, labeled_indices, labeled_values
    
    def generate_graph_and_labels(self, graph_type, n_nodes=None, n_labeled=None, trial_seed=None):
        """Convenience method to generate both graph and labels"""
        n_nodes = n_nodes or self.config.n_nodes
        n_labeled = n_labeled or self.config.n_labeled
        trial_seed = trial_seed or self.config.seed
        
        G = self.generate_graph(graph_type, n_nodes, trial_seed)
        ground_truth, labeled_indices, labeled_values = self.generate_labels(G, n_labeled, trial_seed)

        print(f"Number of labeled indices is: {n_labeled}")
        return G, ground_truth, labeled_indices, labeled_values
