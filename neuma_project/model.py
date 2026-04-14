"""
model.py -- BuyIntentModel: lightweight CNN + Transformer for NeuMa EEG.

Design rationale
----------------
Each subject has only ~115 training trials.  A large model (e.g. d_model=256,
6 Transformer layers) would memorise the training set within a few epochs.
This architecture is deliberately constrained:

  * Temporal CNN compresses 600 time-steps -> 150 (stride-4 pooling), reducing
    sequence length before the Transformer attends to it.
  * d_model=64, 2 Transformer layers, d_ff=128 give ~80 k total parameters --
    small enough to regularise with dropout=0.5 on only 115 samples.
  * Pre-LayerNorm (norm_first=True) stabilises gradient flow without needing
    a warm-up schedule.
  * CLS-token classification avoids mean-pooling over the sequence, which
    would wash out the temporal dynamics the Transformer is learning.

Input:  (B, 19, 600)   -- batch of raw z-scored EEG epochs
Output: (B, 2)         -- raw logits  [NoBuy, Buy]
"""

import math
import torch
import torch.nn as nn

from config import CONFIG


# -- Sinusoidal Positional Encoding --------------------------------------------

class SinusoidalPE(nn.Module):
    """Fixed sinusoidal encoding added to the Transformer input sequence."""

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
        # Register as buffer so it moves to the correct device automatically
        self.register_buffer('pe', pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, T, d_model)"""
        return x + self.pe[:, :x.size(1), :]


# -- Main model ----------------------------------------------------------------

class BuyIntentModel(nn.Module):
    """
    Architecture summary
    --------------------
    Block 1 -- Temporal CNN
        Conv1d(19->40, k=25, pad=12)  temporal filter over 83 ms window
        BatchNorm1d + GELU
        AvgPool1d(4)                 600 -> 150 time steps

    Block 2 -- Depthwise Spatial Conv  (channel mixing)
        Conv1d(40->40, k=1, groups=40) per-channel transform
        Conv1d(40->d_model, k=1)       channel projection
        BatchNorm1d + GELU + Dropout

    Block 3 -- Positional Encoding
        Prepend learnable CLS token   (B, 150, d_model) -> (B, 151, d_model)
        Add sinusoidal PE

    Block 4 -- Transformer Encoder
        2 x TransformerEncoderLayer(
            d_model=64, nhead=4, d_ff=128,
            dropout=0.5, norm_first=True   # Pre-LN
        )

    Block 5 -- Classification Head
        CLS token  ->  LayerNorm  ->  Dropout  ->  Linear(64, 2)
    """

    def __init__(self) -> None:
        super().__init__()
        n_ch    = CONFIG['n_ch']        # 19
        d_model = CONFIG['d_model']     # 64
        n_heads = CONFIG['n_heads']     # 4
        n_layers= CONFIG['n_layers']    # 2
        d_ff    = CONFIG['d_ff']        # 128
        dropout = CONFIG['dropout']     # 0.5
        n_times = CONFIG['n_times']     # 600

        # -- Block 1: Temporal CNN ---------------------------------------------
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(n_ch, 40, kernel_size=25, padding=12, bias=False),
            nn.BatchNorm1d(40),
            nn.GELU(),
            nn.AvgPool1d(kernel_size=4, stride=4),   # 600 -> 150
        )

        # -- Block 2: Spatial / channel-mixing conv ----------------------------
        self.spatial_conv = nn.Sequential(
            # Depthwise: each of the 40 channels independently
            nn.Conv1d(40, 40, kernel_size=1, groups=40, bias=False),
            # Pointwise: mix channels -> d_model
            nn.Conv1d(40, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # -- Block 3: CLS token + positional encoding --------------------------
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # After pooling: 150 time steps + 1 CLS -> max_len = 151
        seq_len_after_pool = n_times // 4   # 150
        self.pos_enc = SinusoidalPE(d_model, max_len=seq_len_after_pool + 1)

        # -- Block 4: Transformer Encoder --------------------------------------
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,      # Pre-LayerNorm for training stability
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.norm_out = nn.LayerNorm(d_model)

        # -- Block 5: Classification head --------------------------------------
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d) and m.groups == 1:
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (B, 19, 600)  raw z-scored EEG batch

        Returns
        -------
        logits : (B, 2)
        """
        B = x.size(0)

        # Block 1+2: CNN  ->  (B, d_model, 150)
        x = self.temporal_conv(x)
        x = self.spatial_conv(x)

        # Reshape for Transformer: (B, 150, d_model)
        x = x.permute(0, 2, 1)

        # Prepend CLS token: (B, 151, d_model)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)

        # Positional encoding
        x = self.pos_enc(x)

        # Transformer
        x = self.transformer(x)    # (B, 151, d_model)
        x = self.norm_out(x)

        # Classification via CLS token
        cls_out = x[:, 0, :]       # (B, d_model)
        return self.head(cls_out)  # (B, 2)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
