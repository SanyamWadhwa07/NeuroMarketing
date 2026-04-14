"""
train.py -- Per-subject training loop for NeuMa buy-intent prediction.

Each subject is trained from scratch with its own model weights,
its own early-stopping counter, and its own checkpoint file.
"""

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score

from config import CONFIG
from model import BuyIntentModel


# -- Focal Loss ----------------------------------------------------------------

class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss with per-class alpha weights.

    FL(p_t) = -alpha_t * (1 ? p_t)^gamma * log(p_t)

    Combining Focal Loss (down-weight easy negatives) with class_weights
    (up-weight rare Buy class) handles the ~1:7 Buy:NoBuy imbalance from
    two complementary directions.
    """

    def __init__(
        self,
        gamma:         float        = 2.0,
        class_weights: torch.Tensor = None,
    ) -> None:
        super().__init__()
        self.gamma  = gamma
        # class_weights: (2,) tensor; None -> uniform
        if class_weights is None:
            self.register_buffer('alpha', torch.ones(2))
        else:
            self.register_buffer('alpha', class_weights.float())

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : (B, 2)  raw logits
        targets : (B,)    integer class labels
        """
        alpha = self.alpha.to(logits.device)

        log_p  = F.log_softmax(logits, dim=-1)          # (B, 2)
        p      = log_p.exp()                             # (B, 2)

        log_pt = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)   # (B,)
        pt     = p.gather(1,     targets.unsqueeze(1)).squeeze(1)   # (B,)
        alpha_t= alpha.gather(0, targets)                            # (B,)

        loss = -alpha_t * (1.0 - pt) ** self.gamma * log_pt
        return loss.mean()


# -- Quick eval helper (runs during training) ----------------------------------

@torch.no_grad()
def _quick_eval(
    model:    BuyIntentModel,
    loader,
    criterion: nn.Module,
    device:    torch.device,
) -> dict:
    """Compute loss, AUC, F1(Buy), BalAcc on one DataLoader pass."""
    model.eval()
    all_logits, all_labels = [], []
    total_loss, n_batches  = 0.0, 0

    for eeg, labels in loader:
        eeg    = eeg.to(device,    non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(eeg)
        loss   = criterion(logits, labels)
        total_loss += loss.item()
        n_batches  += 1
        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    logits_np = np.concatenate(all_logits)     # (N, 2)
    labels_np = np.concatenate(all_labels)     # (N,)
    probs_np  = F.softmax(
        torch.from_numpy(logits_np), dim=-1
    ).numpy()[:, 1]                            # Buy probability
    preds_np  = (probs_np >= 0.5).astype(int)

    # Guard against single-class batches (can happen with tiny test sets)
    try:
        auc = roc_auc_score(labels_np, probs_np)
    except ValueError:
        auc = 0.5

    f1  = f1_score(labels_np, preds_np, pos_label=1, zero_division=0)
    bac = balanced_accuracy_score(labels_np, preds_np)

    return {
        'loss':     total_loss / max(n_batches, 1),
        'auc':      auc,
        'f1_buy':   f1,
        'bal_acc':  bac,
    }


# -- Main training function ----------------------------------------------------

def train_subject(
    subject_id:   str,
    train_loader,
    test_loader,
    class_weights: torch.Tensor,
    device:        torch.device,
    config:        dict = None,
) -> dict:
    """
    Train one BuyIntentModel for a single subject.

    Parameters
    ----------
    subject_id    : e.g. 'S01' (used for checkpoint filename + logging)
    train_loader  : DataLoader with WeightedRandomSampler
    test_loader   : DataLoader (sequential, for early-stopping AUC)
    class_weights : FloatTensor (2,) inverse-frequency weights
    device        : torch.device
    config        : override CONFIG (optional)

    Returns
    -------
    best_metrics : dict with keys auc, f1_buy, bal_acc, epoch
    """
    config = config or CONFIG
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    ckpt_path = os.path.join(config['checkpoint_dir'], f"best_{subject_id}.pt")

    # -- Build model, optimiser, scheduler, loss -------------------------------
    model = BuyIntentModel().to(device)
    n_params = model.count_parameters()
    print(f"\n  [{subject_id}] BuyIntentModel  {n_params:,} parameters")

    criterion = FocalLoss(gamma=config['focal_gamma'],
                          class_weights=class_weights)
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay'],
    )
    n_epochs  = config['n_epochs']
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=n_epochs, eta_min=config['lr'] * 0.01
    )

    best_auc     = -1.0
    best_metrics = {}
    patience_ctr = 0
    patience     = config['patience']

    print(f"  [{subject_id}] Training for up to {n_epochs} epochs "
          f"(early-stop patience={patience} on test AUC)")

    for epoch in range(1, n_epochs + 1):
        # -- Train --------------------------------------------------------------
        model.train()
        epoch_loss = 0.0
        n_batches  = 0
        t0 = time.time()

        pbar = tqdm(train_loader,
                    desc=f"  {subject_id} E{epoch:03d}/{n_epochs}",
                    leave=False, ncols=80)
        for eeg, labels in pbar:
            eeg    = eeg.to(device,    non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimiser.zero_grad()
            logits = model(eeg)
            loss   = criterion(logits, labels)
            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()

            epoch_loss += loss.item()
            n_batches  += 1
            pbar.set_postfix(loss=f"{loss.item():.3f}")

        scheduler.step()

        train_loss = epoch_loss / max(n_batches, 1)
        val_m      = _quick_eval(model, test_loader, criterion, device)
        elapsed    = time.time() - t0

        print(
            f"  {subject_id} | E{epoch:03d} | "
            f"TrainL={train_loss:.4f} | "
            f"TestAUC={val_m['auc']:.4f} | "
            f"F1(Buy)={val_m['f1_buy']:.4f} | "
            f"BalAcc={val_m['bal_acc']:.4f} | "
            f"LR={scheduler.get_last_lr()[0]:.1e} | "
            f"{elapsed:.1f}s"
        )

        # -- Early stopping / checkpoint ---------------------------------------
        if val_m['auc'] > best_auc:
            best_auc     = val_m['auc']
            best_metrics = {**val_m, 'epoch': epoch}
            patience_ctr = 0
            torch.save({
                'epoch':       epoch,
                'model_state': model.state_dict(),
                'val_auc':     best_auc,
            }, ckpt_path)
            print(f"    [ok] Best model saved  AUC={best_auc:.4f} -> {ckpt_path}")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"\n  [{subject_id}] Early stopping at epoch {epoch} "
                      f"(best AUC={best_auc:.4f})")
                break

    print(f"  [{subject_id}] Training done.  "
          f"Best AUC={best_metrics.get('auc', 0):.4f} "
          f"at epoch {best_metrics.get('epoch', '?')}")
    return best_metrics


# -- Checkpoint loader ---------------------------------------------------------

def load_best_checkpoint(
    subject_id:     str,
    device:         torch.device,
    checkpoint_dir: str = None,
) -> BuyIntentModel:
    """Load the best saved checkpoint for *subject_id* and return the model."""
    checkpoint_dir = checkpoint_dir or CONFIG['checkpoint_dir']
    ckpt_path = os.path.join(checkpoint_dir, f"best_{subject_id}.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"No checkpoint found at {ckpt_path}")

    ckpt  = torch.load(ckpt_path, map_location=device)
    model = BuyIntentModel().to(device)
    model.load_state_dict(ckpt['model_state'])
    print(f"  [{subject_id}] Loaded checkpoint "
          f"(epoch={ckpt['epoch']}, AUC={ckpt['val_auc']:.4f})")
    return model
