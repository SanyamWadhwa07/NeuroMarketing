"""
eeg_encoder.py -- EEG branch: CNN + Depthwise Spatial + Transformer.

Input  : (B, 19, 300)  z-scored, bandpass-filtered EEG (1s @ 300 Hz)
Output : (B, d_eeg=64)  CLS-token embedding
"""

import math
import torch
import torch.nn as nn


class SinusoidalPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10_000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1), :]


class EEGEncoder(nn.Module):
    """
    Architecture
    ------------
    Temporal CNN  : Conv1d(19→40, k=15) → BN → GELU → AvgPool(2)  [300→150]
    Spatial conv  : Depthwise(40→40) → Pointwise(40→d_model) → BN → GELU
    CLS + SinPE   : prepend CLS token → (B, 151, d_model)
    Transformer   : 2 × Pre-LN TransformerEncoderLayer
    Output        : CLS token → h_eeg (B, d_eeg)
    """

    def __init__(
        self,
        n_ch:    int = 19,
        n_times: int = 300,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers:int = 2,
        d_ff:    int = 128,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        seq_len = n_times // 2   # 150 after AvgPool(2)

        self.temporal = nn.Sequential(
            nn.Conv1d(n_ch, 40, kernel_size=15, padding=7, bias=False),
            nn.BatchNorm1d(40),
            nn.GELU(),
            nn.AvgPool1d(kernel_size=2, stride=2),
        )
        self.spatial = nn.Sequential(
            nn.Conv1d(40, 40, kernel_size=1, groups=40, bias=False),
            nn.Conv1d(40, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_enc = SinusoidalPE(d_model, max_len=seq_len + 1)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation='gelu',
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        x = self.temporal(x)
        x = self.spatial(x)
        x = x.permute(0, 2, 1)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)
        x   = self.pos_enc(x)
        x   = self.transformer(x)
        return self.norm(x)[:, 0, :]   # CLS token
