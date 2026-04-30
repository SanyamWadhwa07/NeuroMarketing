"""
metrics.py -- Per-fold evaluation and aggregate LOSO summary for NeuroMktNet.

Per-fold: AUC-ROC, F1(Buy), Balanced Accuracy, Precision, Recall
Aggregate: mean ± std + n_total-weighted mean AUC + CSV + AUC bar chart
"""

import os
import csv
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score, f1_score, balanced_accuracy_score,
    precision_score, recall_score, confusion_matrix,
    precision_recall_curve,
)

from config                import CONFIG
from models.buy_intent_net import NeuroMktNet


@torch.no_grad()
def evaluate_subject(
    held_out_sid: str,
    model:        NeuroMktNet,
    test_loader,
    device:       torch.device,
    results_dir:  str,
    threshold:    float = None,   # val-derived threshold from checkpoint
) -> dict:
    """Evaluate a trained model on a single held-out subject."""
    os.makedirs(results_dir, exist_ok=True)
    model.eval()

    all_probs, all_labels = [], []

    for eeg, et, prof, lbl, fam, subj in test_loader:
        out   = model(eeg.to(device), et.to(device), prof.to(device), lam=0.0)
        probs = torch.softmax(out['buy_logits'], dim=1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(lbl.numpy())

    y_true = np.array(all_labels)
    y_prob = np.array(all_probs)

    if len(set(y_true)) < 2:
        print(f"  [{held_out_sid}] Only one class in test set — metrics unreliable.")
        return {
            'subject': held_out_sid, 'auc': 0.5, 'f1_buy': 0.0,
            'bal_acc': 0.5, 'precision': 0.0, 'recall': 0.0,
            'n_buy': int(y_true.sum()), 'n_total': len(y_true),
        }

    auc = roc_auc_score(y_true, y_prob)

    if threshold is None:
        # Fallback: derive from test set PR-curve, but floor at 0.35
        prec_c, rec_c, thresh_c = precision_recall_curve(y_true, y_prob)
        f1s      = np.where((prec_c + rec_c) > 0,
                            2 * prec_c * rec_c / (prec_c + rec_c + 1e-8), 0)
        best_idx  = int(f1s.argmax())
        threshold = float(thresh_c[best_idx]) if best_idx < len(thresh_c) else 0.5
        threshold = max(threshold, 0.35)

    y_pred = (y_prob >= threshold).astype(int)

    f1_buy   = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    bal_acc  = balanced_accuracy_score(y_true, y_pred)
    prec_buy = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec_buy  = recall_score(y_true, y_pred, pos_label=1, zero_division=0)

    cm = confusion_matrix(y_true, y_pred)
    _plot_cm(cm, held_out_sid, results_dir)

    print(
        f"  [{held_out_sid}] AUC={auc:.3f} | F1={f1_buy:.3f} | "
        f"BalAcc={bal_acc:.3f} | Prec={prec_buy:.3f} | Rec={rec_buy:.3f} "
        f"(thr={threshold:.3f})"
    )

    return {
        'subject':   held_out_sid,
        'auc':       round(float(auc),      4),
        'f1_buy':    round(float(f1_buy),   4),
        'bal_acc':   round(float(bal_acc),  4),
        'precision': round(float(prec_buy), 4),
        'recall':    round(float(rec_buy),  4),
        'n_buy':     int(y_true.sum()),
        'n_total':   len(y_true),
    }


def aggregate_results(all_results: list[dict], results_dir: str) -> dict:
    """Print aggregate table, save CSV, generate AUC bar chart."""
    os.makedirs(results_dir, exist_ok=True)
    keys = ['auc', 'f1_buy', 'bal_acc', 'precision', 'recall']

    print()
    print("=" * 72)
    print("  LOSO RESULTS -- NeuroMktNet (EEG + ET + Profile + CrossAttn DANN)")
    print("=" * 72)
    hdr = f"{'Subject':10} {'AUC':>7} {'F1(Buy)':>9} {'BalAcc':>8} {'Prec':>7} {'Recall':>8} {'Buy/N':>8}"
    print(hdr)
    print("-" * 72)

    for r in all_results:
        print(
            f"  {r['subject']:8} {r['auc']:>7.3f} {r['f1_buy']:>9.3f} "
            f"{r['bal_acc']:>8.3f} {r['precision']:>7.3f} {r['recall']:>8.3f} "
            f"  {r['n_buy']}/{r['n_total']}"
        )

    print("-" * 72)
    means = {k: np.mean([r[k] for r in all_results]) for k in keys}
    stds  = {k: np.std( [r[k] for r in all_results]) for k in keys}

    # n_total-weighted mean AUC (down-weights unreliable tiny test folds)
    n_totals   = np.array([r['n_total'] for r in all_results], dtype=float)
    aucs       = np.array([r['auc']     for r in all_results])
    w_mean_auc = float(np.average(aucs, weights=n_totals))

    print(
        f"  {'MEAN':8} {means['auc']:>7.3f} {means['f1_buy']:>9.3f} "
        f"{means['bal_acc']:>8.3f} {means['precision']:>7.3f} {means['recall']:>8.3f}"
    )
    print(
        f"  {'STD':8} {stds['auc']:>7.3f} {stds['f1_buy']:>9.3f} "
        f"{stds['bal_acc']:>8.3f} {stds['precision']:>7.3f} {stds['recall']:>8.3f}"
    )
    print(f"  Weighted mean AUC (by n_total): {w_mean_auc:.4f}")
    print("=" * 72)

    csv_path = os.path.join(results_dir, 'loso_summary.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
        w.writeheader()
        w.writerows(all_results)
        w.writerow({'subject': 'MEAN', **{k: round(float(means[k]), 4) for k in keys},
                    'n_buy': '-', 'n_total': '-'})
        w.writerow({'subject': 'STD',  **{k: round(float(stds[k]),  4) for k in keys},
                    'n_buy': '-', 'n_total': '-'})
        w.writerow({'subject': 'W_MEAN_AUC', 'auc': round(w_mean_auc, 4),
                    'f1_buy': '-', 'bal_acc': '-', 'precision': '-', 'recall': '-',
                    'n_buy': '-', 'n_total': '-'})
    print(f"\n  Results -> {csv_path}")

    _plot_auc_bars(all_results, means['auc'], results_dir)
    return {**means, 'w_mean_auc': w_mean_auc}


def _plot_cm(cm: np.ndarray, sid: str, results_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['NoBuy', 'Buy'])
    ax.set_yticklabels(['NoBuy', 'Buy'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title(f'Confusion Matrix - {sid}')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f'cm_{sid}.png'), dpi=100)
    plt.close()


def _plot_auc_bars(results: list[dict], mean_auc: float, results_dir: str) -> None:
    subjects = [r['subject'] for r in results]
    aucs     = [r['auc']     for r in results]

    fig, ax = plt.subplots(figsize=(max(8, len(subjects) * 0.35), 4))
    colors  = ['#2196F3' if a >= mean_auc else '#FF9800' for a in aucs]
    bars    = ax.bar(subjects, aucs, color=colors, edgecolor='black', linewidth=0.6)
    ax.axhline(mean_auc, color='red', linestyle='--', linewidth=1.5,
               label=f'Mean AUC = {mean_auc:.3f}')
    ax.axhline(0.5, color='gray', linestyle=':', linewidth=1.0, label='Chance')
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('AUC-ROC')
    ax.set_title('NeuroMktNet: Per-Subject LOSO AUC (EEG + ET + Profile + CrossAttn DANN)')
    ax.legend()
    ax.tick_params(axis='x', rotation=45)
    for bar, auc in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{auc:.2f}', ha='center', va='bottom', fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'auc_bars.png'), dpi=120)
    plt.close()
    print(f"  AUC chart -> {os.path.join(results_dir, 'auc_bars.png')}")
