import torch
import torch.nn as nn
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def build_sklearn_mlp(hidden_layers=(256,256,128), max_iter=180, seed=42):
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=tuple(hidden_layers), max_iter=max_iter,
                     early_stopping=True, validation_fraction=0.1,
                     n_iter_no_change=15, batch_size=128,
                     random_state=seed, verbose=False)
    )

class TorchMLP(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size,256), nn.ReLU(),
            nn.Linear(256,256), nn.ReLU(),
            nn.Linear(256,128), nn.ReLU(),
            nn.Linear(128,output_size)
        )
    def forward(self,x): return self.net(x)

class TorchCNN(nn.Module):
    """1-D CNN over ordered pilot observations; outputs full channel response."""
    def __init__(self, n_pilots, output_size):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2,32,kernel_size=3,padding=1), nn.ReLU(),
            nn.Conv1d(32,64,kernel_size=3,padding=1), nn.ReLU(),
            nn.Conv1d(64,64,kernel_size=3,padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten()
        )
        self.head = nn.Sequential(
            nn.Linear(64*8,256), nn.ReLU(),
            nn.Linear(256,output_size)
        )
    def forward(self,x):
        # x layout: [batch, 2*n_pilots], first real then imaginary
        n = x.shape[1]//2
        x = torch.stack([x[:,:n], x[:,n:]], dim=1)
        return self.head(self.features(x))
