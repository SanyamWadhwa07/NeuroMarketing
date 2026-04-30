"""
trainer.py -- LOSO training loop for NeuroMktNet.

For each fold:
  1. Build train/test DataLoaders (all subjects except held-out)
  2. Train NeuroMktNet with joint Focal + domain-adversarial + familiarity loss
  3. Validate on held-out subject, save best checkpoint (model + val threshold)
  4. Return per-fold metrics

Lambda schedule: DANN paper formula  λ = 2/(1+exp(-10p)) − 1  (p = training progress)
This is smoother than linear warmup and asymptotes at 1.0 so it scales with max_lam.
"""

import os
import glob
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, precision_recall_curve

from config                import CONFIG
from models.buy_intent_net import NeuroMktNet
from training.losses       import TotalLoss, compute_class_weights
from training.dataset      import make_loso_loaders, build_subject_map


def _get_lambda(epoch: int, n_epochs: int, max_lam: float) -> float:
    """DANN paper schedule: sigmoid ramp from 0 → max_lam over training."""
    p = epoch / max(n_epochs - 1, 1)
    return max_lam * (2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0)


@torch.no_grad()
def _eval_fold(model: NeuroMktNet, loader, device: torch.device):
    """Return (auc, optimal_threshold) for the given loader."""
    model.eval()
    all_probs, all_labels = [], []
    for eeg, et, prof, lbl, fam, subj in loader:
        out   = model(eeg.to(device), et.to(device), prof.to(device), lam=0.0)
        probs = torch.softmax(out['buy_logits'], dim=1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(lbl.numpy())

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)

    if len(set(y_true)) < 2:
        return 0.5, 0.5

    auc = roc_auc_score(y_true, y_prob)

    # Threshold from PR-curve on this fold (used as val-derived threshold)
    prec_c, rec_c, thresh_c = precision_recall_curve(y_true, y_prob)
    f1s      = np.where((prec_c + rec_c) > 0,
                        2 * prec_c * rec_c / (prec_c + rec_c + 1e-8), 0)
    best_idx  = int(f1s.argmax())
    threshold = float(thresh_c[best_idx]) if best_idx < len(thresh_c) else 0.5
    # Don't let the threshold go below 0.35 — prevents predicting buy for everything
    threshold = max(threshold, 0.35)

    return float(auc), threshold


def train_fold(
    held_out_sid: str,
    subject_map:  dict,
    cfg:          dict = None,
    device:       torch.device = None,
) -> dict:
    """
    Train one LOSO fold and return best validation metrics.

    Returns
    -------
    dict: subject, best_auc, best_epoch
    """
    cfg    = cfg or CONFIG
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n-- Fold: held-out = {held_out_sid} --")

    train_loader, test_loader = make_loso_loaders(
        processed_dir = cfg['processed_dir'],
        held_out_sid  = held_out_sid,
        subject_map   = subject_map,
        batch_size    = cfg['batch_size'],
    )

    all_train_labels = torch.tensor(train_loader.dataset.labels)
    class_weights    = compute_class_weights(all_train_labels).to(device)

    model     = NeuroMktNet(cfg).to(device)
    print(f"  Parameters: {model.count_parameters():,}")

    criterion = TotalLoss(class_weights, cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'],
    )
    # Cosine annealing with warm restarts — helps escape local minima
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=30, T_mult=1, eta_min=cfg['lr'] * 0.01,
    )

    best_auc       = 0.0
    best_threshold = 0.5
    patience_ctr   = 0
    best_epoch     = 0

    os.makedirs(cfg['checkpoint_dir'], exist_ok=True)
    ckpt_path = os.path.join(cfg['checkpoint_dir'], f"best_{held_out_sid}.pt")

    for epoch in range(cfg['n_epochs']):
        model.train()
        lam = _get_lambda(epoch, cfg['n_epochs'], cfg['dann_lambda'])

        batch_losses = []
        for eeg, et, prof, lbl, fam, subj in train_loader:
            eeg, et, prof = eeg.to(device), et.to(device), prof.to(device)
            lbl, fam, subj = lbl.to(device), fam.to(device), subj.to(device)

            out    = model(eeg, et, prof, lam=lam)
            losses = criterion(
                buy_logits    = out['buy_logits'],
                domain_logits = out['domain_logits'],
                fam_logits    = out['fam_logits'],
                buy_labels    = lbl,
                domain_labels = subj,
                fam_labels    = fam,
                lam           = lam,
            )

            optimizer.zero_grad()
            losses['total'].backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(losses['task'])

        scheduler.step()

        val_auc, val_threshold = _eval_fold(model, test_loader, device)

        if val_auc > best_auc:
            best_auc       = val_auc
            best_threshold = val_threshold
            best_epoch     = epoch + 1
            patience_ctr   = 0
            torch.save(
                {'model': model.state_dict(), 'threshold': best_threshold},
                ckpt_path,
            )
        else:
            patience_ctr += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"  E{epoch+1:3d}/{cfg['n_epochs']} | "
                f"TaskLoss={np.mean(batch_losses):.4f} | "
                f"lam={lam:.3f} | ValAUC={val_auc:.4f} | Best={best_auc:.4f}"
            )

        if patience_ctr >= cfg['patience']:
            print(f"  Early stop at epoch {epoch+1}")
            break

    print(f"  [{held_out_sid}] Best AUC={best_auc:.4f} at epoch {best_epoch} "
          f"(threshold={best_threshold:.3f})")
    return {'subject': held_out_sid, 'best_auc': best_auc, 'best_epoch': best_epoch}


def run_loso(cfg: dict = None) -> list[dict]:
    """Run all LOSO folds and return per-fold result dicts."""
    cfg    = cfg or CONFIG
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    subject_map = build_subject_map(cfg['processed_dir'])
    subjects    = sorted(subject_map.keys())

    print(f"Found {len(subjects)} subjects: {subjects}")

    results = []
    for sid in subjects:
        try:
            result = train_fold(sid, subject_map, cfg, device)
            results.append(result)
        except Exception as e:
            print(f"  [{sid}] ERROR: {e}")

    return results
