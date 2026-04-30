"""
profile_mlp.py -- Consumer psychology profile encoder.

Input  : (B, 19)  profile feature vector
Output : (B, d_prof=16)
"""

import torch.nn as nn


class ProfileMLP(nn.Module):
    def __init__(self, in_dim: int = 19, d_prof: int = 16, dropout: float = 0.4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, d_prof),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)
