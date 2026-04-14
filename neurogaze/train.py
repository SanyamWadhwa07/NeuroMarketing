"""
train.py -- DANN training loop for NeuroGaze multimodal model.

Loss = FocalLoss(task) - lambda * CrossEntropy(domain)
The domain adversary is trained to predict subject identity;
the encoder is trained to FOOL it (via GRL), producing
subject-invariant representations.
"""

import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from config import CONFIG
from model  import NeuroGazeModel


# ---------------------------------------------------------------------------
# Focal Loss
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    def __init__(self, gamma, class_weights):
        super().__init__()
        self.gamma = gamma
        self.register_buffer('alpha', class_weights)

    def forward(self, logits, targets):
        ce   = F.cross_entropy(logits, targets, weight=self.alpha, reduction='none')
        probs = torch.softmax(logits, dim=1)
        pt    = probs[torch.arange(len(targets)), targets]
        loss  = ((1 - pt) ** self.gamma) * ce
        return loss.mean()


# ---------------------------------------------------------------------------
# Lambda schedule
# ---------------------------------------------------------------------------

def _get_lambda(epoch, n_epochs, max_lam, warmup):
    """Ramp lambda from 0 to max_lam over warmup epochs, then keep constant."""
    if epoch < warmup:
        return max_lam * (epoch / warmup)
    return max_lam


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_subject(fold_idx, held_out_sid, train_loader, test_loader,
                  class_weights, device, config):

    model = NeuroGazeModel().to(device)
    print(f"  Model parameters: {model.count_parameters():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay'],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config['n_epochs'], eta_min=1e-6
    )

    focal_loss   = FocalLoss(config['focal_gamma'], class_weights.to(device))
    domain_loss  = nn.CrossEntropyLoss()

    best_auc   = 0.0
    patience   = 0
    best_state = None
    ckpt_dir   = config['checkpoint_dir']
    os.makedirs(ckpt_dir, exist_ok=True)

    n_epochs   = config['n_epochs']
    max_lam    = config['dann_lambda']
    warmup     = config['lambda_warmup']

    for epoch in range(n_epochs):
        model.train()
        lam = _get_lambda(epoch, n_epochs, max_lam, warmup)

        task_losses, dom_losses = [], []
        for eeg, et, prof, lbl, subj in train_loader:
            eeg  = eeg.to(device)
            et   = et.to(device)
            prof = prof.to(device)
            lbl  = lbl.to(device)
            subj = subj.to(device)

            task_logits, domain_logits = model(eeg, et, prof, lam=lam)

            t_loss = focal_loss(task_logits, lbl)
            d_loss = domain_loss(domain_logits, subj)
            loss   = t_loss - lam * d_loss   # adversarial: minimise task, maximise domain confusion

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            task_losses.append(t_loss.item())
            dom_losses.append(d_loss.item())

        scheduler.step()

        # Validation AUC on held-out subject
        val_auc = _evaluate_auc(model, test_loader, device)

        if val_auc > best_auc:
            best_auc   = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience   = 0
            torch.save(best_state, os.path.join(ckpt_dir, f"best_{held_out_sid}.pt"))
        else:
            patience += 1

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:3d}/{n_epochs} | "
                  f"TaskLoss={np.mean(task_losses):.4f} | "
                  f"DomLoss={np.mean(dom_losses):.4f} | "
                  f"lam={lam:.3f} | ValAUC={val_auc:.4f} | Best={best_auc:.4f}")

        if patience >= config['patience']:
            print(f"    Early stop at epoch {epoch+1} (patience={config['patience']})")
            break

    print(f"  [{held_out_sid}] Best validation AUC: {best_auc:.4f}")
    return best_auc


def _evaluate_auc(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for eeg, et, prof, lbl, _ in loader:
            logits, _ = model(eeg.to(device), et.to(device),
                              prof.to(device), lam=0.0)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(lbl.numpy())

    if len(set(all_labels)) < 2:
        return 0.5
    return roc_auc_score(all_labels, all_probs)


# ---------------------------------------------------------------------------
# Checkpoint loader
# ---------------------------------------------------------------------------

def load_best_checkpoint(held_out_sid, device, checkpoint_dir=None):
    checkpoint_dir = checkpoint_dir or CONFIG['checkpoint_dir']
    path = os.path.join(checkpoint_dir, f"best_{held_out_sid}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    model = NeuroGazeModel().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
