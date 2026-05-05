"""
v3/model.py -- NeuroMktNetV3 (EEGNet + feature-centric, compact).

Key improvements over first v3 (CNN+Transformer):
  - EEGNet encoder: designed for small EEG datasets (~2K samples)
  - ET statistics (mean/std/max/min per channel, 24 features) replace
    the ETConvEncoder transformer — statistical summaries outperform
    raw time-series encoders when N < 2000
  - BatchNorm on combined feature input: critical for multisubject EEG where
    per-subject amplitude differences corrupt the loss landscape
  - 3-layer BandFeatMLP with 48-dim output for richer feature learning
  - Total: ~30K params (15 params/sample)

Architecture
------------
EEGNetEncoder(n_ch, 300)  ──────────────────────► h_eeg  (B, 64)

band_feats (B, 272)  ─┐
et_stats   (B, 36)   ─┼─ concat (B, 308) ─► BandFeatMLP ─► h_feat (B, 48)
                      ─┘
ProfileMLP(19)        ──────────────────────────► h_prof (B, 16)

Fusion: concat → FC(128→64, BN, GELU) → shared (B, 64)
Task head : Linear(64→2)   buy intent
Fam  head : Linear(64→5)   familiarity auxiliary
"""

import torch
import torch.nn as nn
import sys
import os

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, '..'))

from models.profile_mlp import ProfileMLP

_ET_STATS_DIM = 36   # 6 stats (mean, std, max, min, range, rms) × 6 ET channels


class EEGNetEncoder(nn.Module):
    """
    EEGNet (Lawhern et al. 2018).
    Block 1: temporal filter → depthwise spatial filter.
    Block 2: separable convolution.
    For T=300, any n_ch: flat_dim = 16 × 9 = 144 → proj to d_out.
    """

    def __init__(
        self,
        n_ch:    int   = 19,
        n_times: int   = 300,
        F1:      int   = 8,
        D:       int   = 2,
        F2:      int   = 16,
        dropout: float = 0.4,
        d_out:   int   = 64,
    ) -> None:
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.depthwise = nn.Sequential(
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8),
                      groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )

        t1 = n_times + 2 * 32 - 64 + 1   # T+1 (= 301 for T=300)
        t2 = t1 // 4                       # 75
        t3 = t2 + 2 * 8 - 16 + 1          # 76
        t4 = t3 // 8                       # 9
        flat_dim = F2 * t4                 # 144

        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, d_out),
            nn.BatchNorm1d(d_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.depthwise(x)
        x = self.separable(x)
        return self.proj(x)


class _BandFeatMLP(nn.Module):
    """
    3-layer MLP for combined handcrafted features.
    Input: EEG band powers + Hjorth + log-var + ET statistics.
    First layer is BatchNorm1d(in_dim) — normalises features across the batch,
    correcting for inter-subject amplitude differences without requiring an
    external scaler fitted per fold.
    """

    def __init__(self, in_dim: int, d_out: int = 48, dropout: float = 0.4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(in_dim),           # KEY: input normalisation
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, d_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NeuroMktNetV3(nn.Module):

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        dropout   = cfg.get('dropout', 0.4)
        d_eeg     = cfg.get('d_eeg',   64)
        d_prof    = cfg.get('d_prof',  16)
        d_feat    = 48
        band_in   = cfg['band_feat_dim']           # EEG features only (139 or 41)
        feat_in   = band_in + _ET_STATS_DIM        # + 24 ET stats = 163 or 65

        self.eeg_encoder = EEGNetEncoder(
            n_ch    = cfg.get('eeg_n_ch',    19),
            n_times = cfg.get('eeg_n_times', 300),
            F1=8, D=2, F2=16,
            dropout = dropout,
            d_out   = d_eeg,
        )
        self.profile_bn  = nn.BatchNorm1d(cfg.get('profile_dim', 19))
        self.profile_enc = ProfileMLP(
            in_dim  = cfg.get('profile_dim', 19),
            d_prof  = d_prof,
            dropout = dropout,
        )
        self.feat_mlp = _BandFeatMLP(feat_in, d_out=d_feat, dropout=dropout)

        fuse_in = d_eeg + d_feat + d_prof     # 64 + 48 + 16 = 128
        self.fusion = nn.Sequential(
            nn.Linear(fuse_in, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.task_head = nn.Sequential(
            nn.LayerNorm(64),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )
        self.fam_head = nn.Sequential(
            nn.LayerNorm(64),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 5),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        eeg:        torch.Tensor,   # (B, n_ch, 300)
        et:         torch.Tensor,   # (B, 6, 120)
        profile:    torch.Tensor,   # (B, 19)
        band_feats: torch.Tensor,   # (B, band_feat_dim)
    ) -> dict:
        # EEG temporal/spatial representation
        h_eeg = self.eeg_encoder(eeg)                          # (B, 64)

        # ET statistical summary — 6 stats × 6 channels = 36 features
        et_mean = et.mean(dim=-1)                                        # (B, 6)
        et_std  = et.std(dim=-1)                                         # (B, 6)
        et_max  = et.max(dim=-1).values                                  # (B, 6)
        et_min  = et.min(dim=-1).values                                  # (B, 6)
        et_rng  = et_max - et_min                                        # (B, 6) range
        et_rms  = torch.sqrt((et ** 2).mean(dim=-1) + 1e-8)             # (B, 6) RMS
        et_stat = torch.cat(
            [et_mean, et_std, et_max, et_min, et_rng, et_rms], dim=-1   # (B, 36)
        )

        # Combined handcrafted features (EEG + ET) with input normalisation
        h_feat = self.feat_mlp(
            torch.cat([band_feats, et_stat], dim=-1)           # (B, band_in+24)
        )                                                       # (B, 48)

        # Profile with BN before MLP
        h_prof = self.profile_enc(self.profile_bn(profile))    # (B, 16)

        fused  = torch.cat([h_eeg, h_feat, h_prof], dim=1)    # (B, 128)
        shared = self.fusion(fused)                             # (B, 64)

        return {
            'buy_logits': self.task_head(shared),
            'fam_logits': self.fam_head(shared),
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
