"""
v3 buy_intent_net.py -- NeuroMktNet variant that accepts band features.

This file mirrors the original architecture but adds a small MLP to embed
handcrafted band-power features and concatenates that embedding at fusion.
"""
import torch
import torch.nn as nn

from neuromark.models.eeg_encoder      import EEGEncoder
from neuromark.models.et_encoder       import ETEncoder
from neuromark.models.cross_modal_attn import CrossModalAttention
from neuromark.models.profile_mlp      import ProfileMLP
from neuromark.models.grl              import grad_reverse
from neuromark.v3.config               import CONFIG


class BandFeatMLP(nn.Module):
    def __init__(self, in_dim: int = 86, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NeuroMktNet(nn.Module):

    def __init__(self, cfg: dict = None) -> None:
        super().__init__()
        cfg = cfg or CONFIG

        dropout   = cfg['dropout']
        n_subj    = cfg['n_subjects']
        d_eeg     = cfg['d_eeg']
        d_et      = cfg['d_et']
        d_prof    = cfg['d_prof']
        d_fuse    = cfg['d_fuse']
        d_cross   = cfg['d_cross']

        self.eeg_encoder = EEGEncoder(
            n_ch=cfg['eeg_n_ch'], n_times=cfg['eeg_n_times'],
            d_model=d_eeg,
            n_heads=cfg['eeg_heads'], n_layers=cfg['eeg_layers'],
            d_ff=cfg['eeg_d_ff'], dropout=dropout,
        )
        self.et_encoder = ETEncoder(
            n_ch=cfg['et_n_ch'], n_times=cfg['et_n_times'],
            d_model=d_et,
            n_heads=cfg['et_heads'], n_layers=cfg['et_layers'],
            d_ff=cfg['et_d_ff'], dropout=dropout,
        )
        self.cross_attn = CrossModalAttention(
            d_eeg=d_eeg, d_et=d_et,
            d_cross=d_cross,
            n_heads=cfg['cross_attn_heads'],
            dropout=dropout * 0.25,
        )
        self.profile_encoder = ProfileMLP(
            in_dim=cfg['profile_dim'], d_prof=d_prof, dropout=dropout,
        )

        # Band feature MLP
        self.band_mlp = BandFeatMLP(in_dim=cfg.get('band_feat_dim', 86), dropout=dropout)

        fuse_in = d_eeg + d_et + d_prof + 16   # 16 from band_mlp
        self.fusion = nn.Sequential(
            nn.Linear(fuse_in, d_fuse),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.task_head = nn.Sequential(
            nn.LayerNorm(d_fuse),
            nn.Dropout(dropout),
            nn.Linear(d_fuse, 2),
        )
        self.fam_head = nn.Sequential(
            nn.LayerNorm(d_fuse),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_fuse, 5),
        )
        self.domain_head = nn.Sequential(
            nn.Linear(d_fuse, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, n_subj),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d) and m.groups == 1:
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        eeg:     torch.Tensor,   # (B, n_ch, n_times)
        et:      torch.Tensor,   # (B, 6, 120)
        profile: torch.Tensor,   # (B, 19)
        band_feats: torch.Tensor = None,  # (B, 86)
        lam:     float = 0.0,
    ) -> dict:

        h_eeg  = self.eeg_encoder(eeg)
        h_et   = self.et_encoder(et)

        h_eeg, h_et = self.cross_attn(h_eeg, h_et)

        h_prof = self.profile_encoder(profile)

        if band_feats is None:
            band_emb = torch.zeros((eeg.shape[0], 16), device=eeg.device, dtype=eeg.dtype)
        else:
            band_emb = self.band_mlp(band_feats)

        fused = torch.cat([h_eeg, h_et, h_prof, band_emb], dim=1)
        shared_repr = self.fusion(fused)

        buy_logits    = self.task_head(shared_repr)
        fam_logits    = self.fam_head(shared_repr)
        domain_logits = self.domain_head(grad_reverse(shared_repr, lam))

        return {
            'buy_logits':    buy_logits,
            'fam_logits':    fam_logits,
            'domain_logits': domain_logits,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
