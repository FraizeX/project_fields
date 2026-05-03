"""
PyTorch undercomplete autoencoder for log windows.

EDUCATIONAL NOTE
----------------
Architecture:    input(d) -> 64 -> 16 (bottleneck) -> 64 -> output(d)
Activations:     ReLU between linear layers; no activation on the output
                 (output values should match the TF-IDF input range).
Loss:            Mean-squared error between input and reconstruction.

Why "undercomplete"?
  The bottleneck (16) is much smaller than the input (often hundreds).
  The network cannot copy the input verbatim; it must keep only the patterns
  that occur repeatedly in the baseline. Anything weird in the target
  reconstructs poorly -> high error -> anomaly.
"""
import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, bottleneck_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))
