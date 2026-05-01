"""
buy_intent_net.py -- NeuroMktNet: full multimodal buy-intent prediction model.

Architecture
------------
EEGEncoder(19,300) ──────────────────────────────────────► h_eeg (B, 64)
                         ↕  CrossModalAttention (novel)
ETEncoder(6,120)  ───────────────────────────────────────► h_et  (B, 32)

ProfileMLP(19)    ───────────────────────────────────────► h_prof (B, 16)

Fusion: concat(h_eeg, h_et, h_prof) → FC(112→64, GELU) → shared_repr (B, 64)

Task head  : Linear(64→2)              buy intent logits
Fam head   : Linear(64→5)             product familiarity logits (aux task)
Domain head: GRL(shared_repr, lam) → Linear(64→32) → Linear(32→n_subj)
             subject-identity logits for domain-adversarial training

Loss = FocalLoss(task) + lam·CE(domain) + w_fam·CE(familiarity)
"""

import torch
import torch.nn as nn

from models.eeg_encoder      import EEGEncoder
from models.et_encoder       import ETEncoder
from models.cross_modal_attn import CrossModalAttention
from models.profile_mlp      import ProfileMLP
from models.grl              import grad_reverse
from config                  import CONFIG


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
            dropout=dropout * 0.25,   # lighter dropout in attention
        )
        self.profile_encoder = ProfileMLP(
            in_dim=cfg['profile_dim'], d_prof=d_prof, dropout=dropout,
        )

        fuse_in = d_eeg + d_et + d_prof   # 64 + 32 + 16 = 112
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
            nn.Linear(d_fuse, 5),   # familiarity: 0–4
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
        eeg:     torch.Tensor,   # (B, 19, 300)
        et:      torch.Tensor,   # (B, 6, 120)
        profile: torch.Tensor,   # (B, 19)
        lam:     float = 0.0,
    ) -> dict:
        """
        Returns dict with keys:
            buy_logits    : (B, 2)
            fam_logits    : (B, 5)
            domain_logits : (B, n_subjects)
        """
        h_eeg  = self.eeg_encoder(eeg)          # (B, 64)
        h_et   = self.et_encoder(et)             # (B, 32)

        # Cross-modal attention fusion (novel step)
        h_eeg, h_et = self.cross_attn(h_eeg, h_et)

        h_prof = self.profile_encoder(profile)   # (B, 16)

        fused       = torch.cat([h_eeg, h_et, h_prof], dim=1)   # (B, 112)
        shared_repr = self.fusion(fused)                         # (B, 64)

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
