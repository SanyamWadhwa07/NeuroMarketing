"""
visualize.py -- Attention weight visualisation and embedding plots.

1. Cross-modal attention maps: show which ET timesteps EEG attends to
   and vice versa (hook-based, no model surgery).
2. UMAP / t-SNE of shared representations coloured by subject and label.
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config                import CONFIG
from models.buy_intent_net import NeuroMktNet


# ---------------------------------------------------------------------------
# Attention weight extraction via forward hooks
# ---------------------------------------------------------------------------

class AttentionHook:
    """Captures the attention weights from a CrossModalAttention module."""

    def __init__(self) -> None:
        self.eeg_to_et_weights = None
        self.et_to_eeg_weights = None
        self._handles = []

    def register(self, cross_attn_module) -> None:
        """Register hooks on the two MultiheadAttention submodules."""
        def _hook_eeg(module, input, output):
            # output is (attn_output, attn_weights) when need_weights=True
            if isinstance(output, tuple) and len(output) == 2:
                self.eeg_to_et_weights = output[1].detach().cpu()

        def _hook_et(module, input, output):
            if isinstance(output, tuple) and len(output) == 2:
                self.et_to_eeg_weights = output[1].detach().cpu()

        h1 = cross_attn_module.attn_eeg_from_et.register_forward_hook(_hook_eeg)
        h2 = cross_attn_module.attn_et_from_eeg.register_forward_hook(_hook_et)
        self._handles = [h1, h2]

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def plot_attention_sample(
    model:       NeuroMktNet,
    eeg:         torch.Tensor,   # (1, 19, 300)
    et:          torch.Tensor,   # (1, 6, 120)
    profile:     torch.Tensor,   # (1, 19)
    save_path:   str,
    device:      torch.device = None,
) -> None:
    """
    Run one sample through the model, capture cross-modal attention weights,
    and save a visualisation.
    """
    device = device or torch.device('cpu')
    model.eval()

    hook = AttentionHook()
    hook.register(model.cross_attn)

    with torch.no_grad():
        model(eeg.to(device), et.to(device), profile.to(device), lam=0.0)

    hook.remove()

    fig, axes = plt.subplots(1, 2, figsize=(10, 3))

    for ax, weights, title in [
        (axes[0], hook.eeg_to_et_weights, 'EEG → ET attention'),
        (axes[1], hook.et_to_eeg_weights, 'ET → EEG attention'),
    ]:
        if weights is not None:
            # weights: (B, n_heads, 1, 1) for single-token cross-attention
            w = weights[0].mean(dim=0).squeeze().numpy()   # scalar or (1,1)
            ax.bar(['weight'], [float(w) if w.ndim == 0 else float(w.mean())])
            ax.set_title(title)
            ax.set_ylim(0, 1)
        else:
            ax.set_title(f'{title} (unavailable)')

    plt.suptitle('Cross-Modal Attention Weights')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"  Attention plot → {save_path}")


# ---------------------------------------------------------------------------
# Embedding visualisation
# ---------------------------------------------------------------------------

def plot_embeddings(
    embeddings:  np.ndarray,   # (N, D)
    labels:      np.ndarray,   # (N,)  buy/no-buy
    subject_ids: np.ndarray,   # (N,)  integer subject indices
    results_dir: str,
    method:      str = 'tsne',
) -> None:
    """
    Reduce embeddings to 2D with t-SNE or UMAP and plot coloured by
    label and subject.
    """
    if method == 'umap':
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42)
            emb2d   = reducer.fit_transform(embeddings)
            tag     = 'UMAP'
        except ImportError:
            print("  umap-learn not installed, falling back to t-SNE")
            method = 'tsne'

    if method == 'tsne':
        from sklearn.manifold import TSNE
        emb2d = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(embeddings)
        tag   = 't-SNE'

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Colour by buy label
    scatter = ax1.scatter(emb2d[:, 0], emb2d[:, 1], c=labels,
                          cmap='RdYlGn', s=8, alpha=0.7)
    plt.colorbar(scatter, ax=ax1, label='Buy label')
    ax1.set_title(f'{tag}: coloured by buy/no-buy')

    # Colour by subject
    scatter2 = ax2.scatter(emb2d[:, 0], emb2d[:, 1], c=subject_ids,
                           cmap='tab20', s=8, alpha=0.7)
    plt.colorbar(scatter2, ax=ax2, label='Subject ID')
    ax2.set_title(f'{tag}: coloured by subject (domain)')

    plt.suptitle('NeuroMktNet shared representation space')
    plt.tight_layout()
    path = os.path.join(results_dir, f'embeddings_{method}.png')
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  Embedding plot → {path}")
