"""
cross_modal_attn.py -- Bidirectional cross-modal attention between EEG and ET.

Novel contribution: replaces the naive concatenation fusion of prior work with
a learned cross-attention mechanism where each modality can selectively attend
to the other's representation before fusion.

EEG (64D) ──queries──► attend over ET keys/values  ──► h_eeg_ctx (64D)
ET  (32D) ──queries──► attend over EEG keys/values ──► h_et_ctx  (64D)

A residual gate then mixes the original embedding with the cross-attended
context, preventing degenerate solutions where attention collapses to identity.

h_eeg_fused = σ(gate) * h_eeg + (1 - σ(gate)) * h_eeg_ctx
h_et_fused  = [projected back to 32D]
"""

import torch
import torch.nn as nn


class CrossModalAttention(nn.Module):
    """
    Bidirectional cross-attention between EEG and ET embeddings.

    Parameters
    ----------
    d_eeg   : dimension of EEG embedding (default 64)
    d_et    : dimension of ET embedding  (default 32)
    d_cross : common projection dimension for attention (default 64)
    n_heads : number of attention heads (default 4)
    dropout : attention dropout (default 0.1)
    """

    def __init__(
        self,
        d_eeg:   int = 64,
        d_et:    int = 32,
        d_cross: int = 64,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert d_cross % n_heads == 0, "d_cross must be divisible by n_heads"

        self.d_cross = d_cross

        # Projections for EEG-attends-to-ET
        self.q_eeg = nn.Linear(d_eeg, d_cross, bias=False)
        self.k_et  = nn.Linear(d_et,  d_cross, bias=False)
        self.v_et  = nn.Linear(d_et,  d_cross, bias=False)

        # Projections for ET-attends-to-EEG
        self.q_et   = nn.Linear(d_et,  d_cross, bias=False)
        self.k_eeg  = nn.Linear(d_eeg, d_cross, bias=False)
        self.v_eeg  = nn.Linear(d_eeg, d_cross, bias=False)

        # Multi-head attention modules (single query token → single key/value token)
        # We use batch_first=True; query seq_len=1, key/value seq_len=1
        self.attn_eeg_from_et = nn.MultiheadAttention(
            embed_dim=d_cross, num_heads=n_heads,
            dropout=dropout, batch_first=True,
        )
        self.attn_et_from_eeg = nn.MultiheadAttention(
            embed_dim=d_cross, num_heads=n_heads,
            dropout=dropout, batch_first=True,
        )

        # Residual gating: gate = sigmoid(Linear(cat(original, context)))
        self.gate_eeg = nn.Linear(d_eeg + d_cross, 1)
        self.gate_et  = nn.Linear(d_et  + d_cross, 1)

        # Project cross outputs back to original dims
        self.proj_eeg = nn.Linear(d_cross, d_eeg)
        self.proj_et  = nn.Linear(d_cross, d_et)

        self.norm_eeg = nn.LayerNorm(d_eeg)
        self.norm_et  = nn.LayerNorm(d_et)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        h_eeg: torch.Tensor,   # (B, d_eeg)
        h_et:  torch.Tensor,   # (B, d_et)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        h_eeg_fused : (B, d_eeg)
        h_et_fused  : (B, d_et)
        """
        # Expand to sequence dim for MultiheadAttention: (B, 1, d)
        eeg_seq = h_eeg.unsqueeze(1)   # (B, 1, d_eeg)
        et_seq  = h_et.unsqueeze(1)    # (B, 1, d_et)

        # ── EEG attends to ET ───────────────────────────────────────────────
        q = self.q_eeg(eeg_seq)   # (B, 1, d_cross)
        k = self.k_et(et_seq)     # (B, 1, d_cross)
        v = self.v_et(et_seq)     # (B, 1, d_cross)
        eeg_ctx, _ = self.attn_eeg_from_et(q, k, v)   # (B, 1, d_cross)
        eeg_ctx    = eeg_ctx.squeeze(1)                 # (B, d_cross)

        # ── ET attends to EEG ───────────────────────────────────────────────
        q = self.q_et(et_seq)     # (B, 1, d_cross)
        k = self.k_eeg(eeg_seq)   # (B, 1, d_cross)
        v = self.v_eeg(eeg_seq)   # (B, 1, d_cross)
        et_ctx, _ = self.attn_et_from_eeg(q, k, v)    # (B, 1, d_cross)
        et_ctx    = et_ctx.squeeze(1)                   # (B, d_cross)

        # ── Residual gating ─────────────────────────────────────────────────
        gate_eeg = torch.sigmoid(self.gate_eeg(torch.cat([h_eeg, eeg_ctx], dim=-1)))
        gate_et  = torch.sigmoid(self.gate_et( torch.cat([h_et,  et_ctx],  dim=-1)))

        eeg_cross = self.proj_eeg(eeg_ctx)   # (B, d_eeg)
        et_cross  = self.proj_et(et_ctx)     # (B, d_et)

        h_eeg_fused = self.norm_eeg(gate_eeg * h_eeg + (1 - gate_eeg) * eeg_cross)
        h_et_fused  = self.norm_et( gate_et  * h_et  + (1 - gate_et)  * et_cross)

        return h_eeg_fused, h_et_fused
