"""
losses.py -- Loss functions for NeuroMktNet.

Total loss:
    L = L_focal(buy) + lam * L_domain(subject) + w_fam * L_fam(familiarity)

FocalLoss : addresses the ~88% negative class imbalance
DomainLoss: standard cross-entropy for subject-identity adversarial head
FamLoss   : cross-entropy for auxiliary familiarity prediction (5 classes)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CONFIG


class FocalLoss(nn.Module):
    """
    Focal Loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Combines class weighting (alpha) with easy-negative down-weighting (gamma)
    to handle the ~12% buy-rate imbalance from two complementary directions.
    """

    def __init__(
        self,
        gamma:         float        = 2.0,
        class_weights: torch.Tensor = None,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        if class_weights is None:
            self.register_buffer('alpha', torch.ones(2))
        else:
            self.register_buffer('alpha', class_weights.float())

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        alpha  = self.alpha.to(logits.device)
        ce     = F.cross_entropy(logits, targets, weight=alpha, reduction='none')
        probs  = torch.softmax(logits, dim=1)
        pt     = probs[torch.arange(len(targets)), targets]
        loss   = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


class TotalLoss(nn.Module):
    """
    Combines task, domain-adversarial, and familiarity auxiliary losses.

    During eval / inference, set lam=0 to disable the domain head gradient.
    Familiarity labels of -1 (unknown) are masked out of the auxiliary loss.
    """

    def __init__(self, class_weights: torch.Tensor = None, cfg: dict = None) -> None:
        super().__init__()
        cfg = cfg or CONFIG
        self.focal      = FocalLoss(cfg['focal_gamma'], class_weights)
        self.domain_ce  = nn.CrossEntropyLoss()
        self.fam_ce     = nn.CrossEntropyLoss(ignore_index=-1)
        self.w_fam      = cfg['familiarity_weight']

    def forward(
        self,
        buy_logits:    torch.Tensor,   # (B, 2)
        domain_logits: torch.Tensor,   # (B, n_subjects)
        fam_logits:    torch.Tensor,   # (B, 5)
        buy_labels:    torch.Tensor,   # (B,)
        domain_labels: torch.Tensor,   # (B,)  subject indices
        fam_labels:    torch.Tensor,   # (B,)  0–4 or -1 for unknown
        lam:           float = 0.0,
    ) -> dict:
        l_task   = self.focal(buy_logits, buy_labels)
        l_domain = self.domain_ce(domain_logits, domain_labels)
        l_fam    = self.fam_ce(fam_logits, fam_labels.long())

        total = l_task + lam * l_domain + self.w_fam * l_fam

        return {
            'total':    total,
            'task':     l_task.item(),
            'domain':   l_domain.item(),
            'fam':      l_fam.item(),
        }


def compute_class_weights(labels: torch.Tensor) -> torch.Tensor:
    """Inverse-frequency class weights for the buy/no-buy binary labels."""
    n_total = len(labels)
    n_buy   = labels.sum().item()
    n_nobuy = n_total - n_buy
    w_buy   = n_total / (2.0 * max(n_buy,   1))
    w_nobuy = n_total / (2.0 * max(n_nobuy, 1))
    return torch.tensor([w_nobuy, w_buy], dtype=torch.float32)
