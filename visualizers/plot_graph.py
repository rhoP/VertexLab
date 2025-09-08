import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize


class GraphVisualizer:
    def __init__(self, config=None):
        self.config = config
    
    def draw_graph(self, G, node_values=None, title="Graph", ax=None, 
                  node_size=100, cmap='viridis', show_colorbar=True):
        """
        Draw a graph with optional node coloring based on values
        
        Parameters:
        -----------
        G : networkx.Graph
            The graph to visualize
        node_values : array-like, optional
            Values for node coloring
        title : str
            Plot title
        ax : matplotlib.axes.Axes, optional
            Axes to plot on
        node_size : int
            Size of nodes
        cmap : str
            Colormap for node values
        show_colorbar : bool
            Whether to show colorbar
        
        Returns:
        --------
        ax : matplotlib.axes.Axes
            The axes with the plot
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        
        # Choose layout based on graph type
        if len(G) <= 100:  # Use spring layout for smaller graphs
            pos = nx.spring_layout(G, seed=42)
        else:  # Use spectral layout for larger graphs
            pos = nx.spectral_layout(G)
        
        # Draw edges
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3, width=1.0)
        
        # Draw nodes with or without coloring
        if node_values is not None:
            if len(node_values) != len(G):
                raise ValueError("node_values must have same length as number of nodes")
            
            # Normalize values for coloring
            norm = Normalize(vmin=min(node_values), vmax=max(node_values))
            node_colors = [norm(val) for val in node_values]
            
            nodes = nx.draw_networkx_nodes(
                G, pos, 
                node_color=node_colors, 
                node_size=node_size,
                cmap=cmap,
                ax=ax
            )
            
            # Add colorbar if requested
            if show_colorbar:
                sm = ScalarMappable(norm=norm, cmap=cmap)
                sm.set_array([])
                plt.colorbar(sm, ax=ax, shrink=0.8)
        
        else:
            nx.draw_networkx_nodes(G, pos, node_size=node_size, 
                                 node_color='lightblue', ax=ax)
        
        # Add labels for a subset of nodes if graph isn't too large
        if len(G) <= 50:
            nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)
        
        ax.set_title(title)
        ax.axis('off')
        
        return ax
    
    def draw_graph_comparison(self, G, ground_truth, solutions, title="Graph Comparison"):
        """
        Draw multiple graphs side by side for comparison
        
        Parameters:
        -----------
        G : networkx.Graph
            The graph
        ground_truth : array-like
            Ground truth node values
        solutions : dict
            Dictionary of solution arrays
        title : str
            Overall title
        """
        n_methods = len(solutions)
        fig, axes = plt.subplots(1, n_methods + 1, figsize=(5 * (n_methods + 1), 5))
        fig.suptitle(title, fontsize=16)
        
        # Plot ground truth
        self.draw_graph(G, ground_truth, "Ground Truth", axes[0])
        
        # Plot each solution
        methods = list(solutions.keys())
        for i, method in enumerate(methods, 1):
            self.draw_graph(G, solutions[method], f"{method} Solution", axes[i])
        
        plt.tight_layout()
        return fig, axes
    
    def draw_edge_weights(self, G, ax=None, title="Edge Weights"):
        """
        Visualize edge weights with varying line widths
        
        Parameters:
        -----------
        G : networkx.Graph
            The graph
        ax : matplotlib.axes.Axes, optional
            Axes to plot on
        title : str
            Plot title
        
        Returns:
        --------
        ax : matplotlib.axes.Axes
            The axes with the plot
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        
        pos = nx.spring_layout(G, seed=42)
        
        # Get edge weights
        edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
        
        # Normalize weights for line width (min width=1, max width=5)
        min_w, max_w = min(edge_weights), max(edge_weights)
        line_widths = [1 + 4 * (w - min_w) / (max_w - min_w) for w in edge_weights]
        
        # Draw graph
        nx.draw_networkx_nodes(G, pos, node_size=100, node_color='lightblue', ax=ax)
        nx.draw_networkx_edges(G, pos, width=line_widths, alpha=0.7, ax=ax)
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)
        
        ax.set_title(title)
        ax.axis('off')
        
        return ax
    
    def draw_labeled_nodes(self, G, labeled_indices, ax=None, title="Labeled Nodes"):
        """
        Highlight labeled nodes in the graph
        
        Parameters:
        -----------
        G : networkx.Graph
            The graph
        labeled_indices : list
            Indices of labeled nodes
        ax : matplotlib.axes.Axes, optional
            Axes to plot on
        title : str
            Plot title
        
        Returns:
        --------
        ax : matplotlib.axes.Axes
            The axes with the plot
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        
        pos = nx.spring_layout(G, seed=42)
        
        # Create node colors: red for labeled, blue for unlabeled
        node_colors = ['red' if i in labeled_indices else 'lightblue' for i in range(len(G))]
        
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=100, ax=ax)
        nx.draw_networkx_edges(G, pos, alpha=0.3, ax=ax)
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)
        
        ax.set_title(title)
        ax.axis('off')
        
        return ax
    
    def draw_graph_properties(self, G, title="Graph Properties"):
        """
        Create a comprehensive visualization of graph properties
        
        Parameters:
        -----------
        G : networkx.Graph
            The graph
        title : str
            Overall title
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(title, fontsize=16)
        
        # Degree distribution
        degrees = [deg for _, deg in G.degree()]
        axes[0, 0].hist(degrees, bins=20, alpha=0.7, edgecolor='black')
        axes[0, 0].set_xlabel('Degree')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Degree Distribution')
        
        # Edge weight distribution
        edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
        axes[0, 1].hist(edge_weights, bins=20, alpha=0.7, edgecolor='black', color='orange')
        axes[0, 1].set_xlabel('Edge Weight')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Edge Weight Distribution')
        
        # Graph visualization
        self.draw_graph(G, ax=axes[1, 0], title="Graph Structure", show_colorbar=False)
        
        # Centrality measures
        try:
            centrality = nx.degree_centrality(G)
            centrality_values = list(centrality.values())
            axes[1, 1].hist(centrality_values, bins=20, alpha=0.7, edgecolor='black', color='green')
            axes[1, 1].set_xlabel('Degree Centrality')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].set_title('Centrality Distribution')
        except:
            axes[1, 1].text(0.5, 0.5, 'Centrality calculation\nnot available', 
                           ha='center', va='center', transform=axes[1, 1].transAxes)
        
        plt.tight_layout()
        return fig, axes
