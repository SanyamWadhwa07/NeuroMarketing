"""
model.py -- NeuroGaze: Multimodal Domain-Adversarial EEG+ET Transformer

Three-branch architecture
-------------------------
EEG Branch   (19 ch, 300 samples @ 300 Hz)
  Temporal CNN   : Conv1d(19->40, k=15) -> BN -> GELU -> AvgPool(2) [300->150]
  Spatial Conv   : Depthwise(40->40) -> Pointwise(40->d_eeg) -> BN -> GELU
  CLS + SinPE    : prepend CLS token -> (B, 151, d_eeg)
  Transformer    : 2 x Pre-LN TransformerEncoderLayer
  Output         : CLS token  -> h_eeg (B, d_eeg=64)

ET Branch    (6 ch, 120 samples @ 120 Hz)
  Temporal CNN   : Conv1d(6->16, k=7) -> BN -> GELU -> AvgPool(2)  [120->60]
  Projection     : Conv1d(16->d_et, k=1) -> BN -> GELU
  CLS + SinPE    : prepend CLS token -> (B, 61, d_et)
  Transformer    : 1 x Pre-LN TransformerEncoderLayer
  Output         : CLS token  -> h_et  (B, d_et=32)

Profile Branch (19 numeric features)
  MLP            : Linear(19->32) -> GELU -> Linear(32->d_prof=16)
  Output         : h_prof (B, d_prof=16)

Fusion           : Concat(h_eeg, h_et, h_prof) -> (B, 112)
                   -> Linear(112->d_fuse=64) -> GELU -> Dropout
                   -> shared_repr (B, d_fuse)

Task Head        : Linear(d_fuse, 2)  [Buy / NoBuy logits]
Domain Head      : GRL(lam) -> Linear(d_fuse, 32) -> GELU -> Linear(32, n_subj)

Training loss    : L_task  -  lam * L_domain
The GRL reverses gradients from the domain head, forcing the encoder
to produce subject-invariant representations (standard DANN).
"""

import math
import torch
import torch.nn as nn
from torch.autograd import Function

from config import CONFIG


# ---------------------------------------------------------------------------
# Gradient Reversal Layer
# ---------------------------------------------------------------------------

class _GRL(Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x, lam=1.0):
    return _GRL.apply(x, lam)


# ---------------------------------------------------------------------------
# Sinusoidal Positional Encoding
# ---------------------------------------------------------------------------

class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=512):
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

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


# ---------------------------------------------------------------------------
# EEG Branch
# ---------------------------------------------------------------------------

class EEGBranch(nn.Module):
    def __init__(self, n_ch, n_times, d_model, n_heads, n_layers, d_ff, dropout):
        super().__init__()
        seq_len = n_times // 2    # after AvgPool(2)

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

    def forward(self, x):
        B = x.size(0)
        x = self.temporal(x)
        x = self.spatial(x)
        x = x.permute(0, 2, 1)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)
        x   = self.pos_enc(x)
        x   = self.transformer(x)
        x   = self.norm(x)
        return x[:, 0, :]


# ---------------------------------------------------------------------------
# ET Branch
# ---------------------------------------------------------------------------

class ETBranch(nn.Module):
    def __init__(self, n_ch, n_times, d_model, n_heads, n_layers, d_ff, dropout):
        super().__init__()
        seq_len = n_times // 2

        self.temporal = nn.Sequential(
            nn.Conv1d(n_ch, 16, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.AvgPool1d(kernel_size=2, stride=2),
        )
        self.project = nn.Sequential(
            nn.Conv1d(16, d_model, kernel_size=1, bias=False),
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

    def forward(self, x):
        B = x.size(0)
        x = self.temporal(x)
        x = self.project(x)
        x = x.permute(0, 2, 1)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)
        x   = self.pos_enc(x)
        x   = self.transformer(x)
        x   = self.norm(x)
        return x[:, 0, :]


# ---------------------------------------------------------------------------
# Profile MLP
# ---------------------------------------------------------------------------

class ProfileMLP(nn.Module):
    def __init__(self, in_dim, d_prof, dropout):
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


# ---------------------------------------------------------------------------
# Full NeuroGaze Model
# ---------------------------------------------------------------------------

class NeuroGazeModel(nn.Module):
    """
    Multimodal Domain-Adversarial model.

    forward(eeg, et, profile, lam) ->
        task_logits   (B, 2)
        domain_logits (B, n_subjects)
    """

    def __init__(self):
        super().__init__()
        cfg = CONFIG
        dropout = cfg['dropout']

        self.eeg_branch = EEGBranch(
            n_ch=cfg['eeg_n_ch'], n_times=cfg['eeg_n_times'],
            d_model=cfg['d_eeg'], n_heads=cfg['eeg_heads'],
            n_layers=cfg['eeg_layers'], d_ff=cfg['eeg_d_ff'],
            dropout=dropout,
        )
        self.et_branch = ETBranch(
            n_ch=cfg['et_n_ch'], n_times=cfg['et_n_times'],
            d_model=cfg['d_et'], n_heads=cfg['et_heads'],
            n_layers=cfg['et_layers'], d_ff=cfg['et_d_ff'],
            dropout=dropout,
        )
        self.profile_branch = ProfileMLP(
            in_dim=cfg['profile_dim'], d_prof=cfg['d_prof'],
            dropout=dropout,
        )

        fuse_in = cfg['d_eeg'] + cfg['d_et'] + cfg['d_prof']   # 64+32+16=112
        self.fusion = nn.Sequential(
            nn.Linear(fuse_in, cfg['d_fuse']),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.task_head = nn.Sequential(
            nn.LayerNorm(cfg['d_fuse']),
            nn.Dropout(dropout),
            nn.Linear(cfg['d_fuse'], 2),
        )

        self.domain_head = nn.Sequential(
            nn.Linear(cfg['d_fuse'], 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, cfg['n_subjects']),
        )

        self._init_weights()

    def _init_weights(self):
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

    def forward(self, eeg, et, profile, lam=0.0):
        h_eeg  = self.eeg_branch(eeg)
        h_et   = self.et_branch(et)
        h_prof = self.profile_branch(profile)

        fused       = torch.cat([h_eeg, h_et, h_prof], dim=1)
        shared_repr = self.fusion(fused)

        task_logits   = self.task_head(shared_repr)
        domain_logits = self.domain_head(grad_reverse(shared_repr, lam))

        return task_logits, domain_logits

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
