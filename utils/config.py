class Config:
    def __init__(self, **kwargs):
        # Default configuration
        self.n_nodes = 50
        self.n_labeled = 10
        self.n_trials = 3
        self.seed = 42
        self.graph_types = ['random', 'small_world', 'scale_free']
        self.max_iter = 1000
        self.tol = 1e-6
        
        # Update with any provided kwargs
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
    
    def __repr__(self):
        return f"Config({', '.join(f'{k}={v}' for k, v in self.__dict__.items())})"
