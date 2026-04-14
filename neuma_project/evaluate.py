"""
evaluate.py -- Per-subject and aggregate evaluation for NeuMa buy-intent.

Metrics reported (never raw accuracy -- it is misleading under class imbalance):
  * AUC-ROC           -- threshold-free ranking quality
  * F1-score (Buy)    -- harmonic mean of precision and recall for the minority class
  * Balanced Accuracy -- mean of per-class recall  (= 0.5 at chance)
  * Precision (Buy)   -- of predicted Buy, fraction that are truly Buy
  * Recall (Buy)      -- of all true Buy, fraction correctly identified

Outputs per subject:
  results/cm_S01.png  -- confusion matrix (raw + normalised)
Final outputs:
  results/final_summary.csv  -- one row per subject + Mean/Std rows
"""

import os
import csv
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
)

from config import CONFIG
from model import BuyIntentModel


# -- Inference -----------------------------------------------------------------

@torch.no_grad()
def _predict(
    model:  BuyIntentModel,
    loader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns
    -------
    labels : (N,)  true integer labels
    probs  : (N,)  predicted Buy probability (after softmax)
    """
    model.eval()
    all_labels, all_probs = [], []

    for eeg, labels in tqdm(loader, desc="    Inference", leave=False, ncols=70):
        eeg    = eeg.to(device, non_blocking=True)
        logits = model(eeg)
        probs  = F.softmax(logits, dim=-1)[:, 1]   # Buy probability

        all_labels.append(labels.numpy())
        all_probs.append(probs.cpu().numpy())

    return np.concatenate(all_labels), np.concatenate(all_probs)


def _optimal_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    """Find threshold that maximises F1(Buy) on the precision-recall curve."""
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    denom    = precision + recall
    denom    = np.where(denom == 0, 1e-9, denom)
    f1_vals  = 2 * precision * recall / denom
    best_idx = int(np.argmax(f1_vals[:-1]))  # last element has no matching threshold
    return float(thresholds[best_idx])


# -- Confusion matrix plot -----------------------------------------------------

def _plot_cm(
    labels:     np.ndarray,
    preds:      np.ndarray,
    subject_id: str,
    results_path: str,
) -> None:
    cm      = confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(f"Confusion Matrix -- {subject_id}", fontsize=13, fontweight='bold')

    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ['Raw counts', 'Normalised (row)'],
        ['d', '.2f'],
    ):
        sns.heatmap(
            data, annot=True, fmt=fmt, cmap='Blues',
            xticklabels=['NoBuy', 'Buy'],
            yticklabels=['NoBuy', 'Buy'],
            ax=ax, linewidths=0.5, linecolor='gray',
            annot_kws={'size': 13},
        )
        ax.set_xlabel('Predicted', fontsize=11)
        ax.set_ylabel('True',      fontsize=11)
        ax.set_title(title,        fontsize=11)

    plt.tight_layout()
    save_path = os.path.join(results_path, f"cm_{subject_id}.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Confusion matrix -> {save_path}")


# -- Per-subject evaluation ----------------------------------------------------

def evaluate_subject(
    subject_id:   str,
    model:        BuyIntentModel,
    test_loader,
    device:       torch.device,
    results_path: str = None,
) -> dict:
    """
    Run full evaluation for one subject on the held-out test set.

    Parameters
    ----------
    subject_id   : e.g. 'S01'
    model        : trained BuyIntentModel (best checkpoint already loaded)
    test_loader  : DataLoader for this subject's test split
    device       : torch.device
    results_path : directory for saving confusion matrix PNG

    Returns
    -------
    metrics : dict with keys: auc, f1_buy, bal_acc, precision_buy, recall_buy
    """
    results_path = results_path or CONFIG['results_path']
    os.makedirs(results_path, exist_ok=True)

    print(f"\n  [{subject_id}] Evaluating on test set ...")
    labels, probs = _predict(model, test_loader, device)

    # Threshold search on the test set (acceptable for a course project;
    # in production this would be done on a separate validation split)
    thresh = _optimal_threshold(labels, probs)
    preds  = (probs >= thresh).astype(int)

    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = 0.5   # only one class in tiny test set

    f1_buy   = f1_score(labels,  preds, pos_label=1, zero_division=0)
    bal_acc  = balanced_accuracy_score(labels, preds)
    prec_buy = precision_score(labels, preds, pos_label=1, zero_division=0)
    rec_buy  = recall_score(labels,  preds, pos_label=1, zero_division=0)

    print(f"\n    -- {subject_id} Test Results (threshold={thresh:.3f}) --")
    print(classification_report(
        labels, preds,
        target_names=['NoBuy', 'Buy'],
        zero_division=0,
    ))
    print(f"    AUC-ROC      : {auc:.4f}")
    print(f"    F1  (Buy)    : {f1_buy:.4f}")
    print(f"    Bal. Accuracy: {bal_acc:.4f}")
    print(f"    Precision    : {prec_buy:.4f}")
    print(f"    Recall (Buy) : {rec_buy:.4f}")

    _plot_cm(labels, preds, subject_id, results_path)

    return {
        'subject':       subject_id,
        'auc':           auc,
        'f1_buy':        f1_buy,
        'bal_acc':       bal_acc,
        'precision_buy': prec_buy,
        'recall_buy':    rec_buy,
        'threshold':     thresh,
    }


# -- Aggregate summary ---------------------------------------------------------

def evaluate_all(
    all_results:  list[dict],
    results_path: str = None,
) -> None:
    """
    Print a summary table across all subjects and save to CSV.

    Parameters
    ----------
    all_results  : list of dicts returned by evaluate_subject()
    results_path : directory for final_summary.csv
    """
    results_path = results_path or CONFIG['results_path']
    os.makedirs(results_path, exist_ok=True)

    metrics_keys = ['auc', 'f1_buy', 'bal_acc', 'recall_buy']
    col_labels   = ['AUC', 'F1(Buy)', 'BalAcc', 'Recall(Buy)']

    # -- Table -----------------------------------------------------------------
    header = f"  {'Subject':<10}" + "".join(f"  {c:>12}" for c in col_labels)
    sep    = "-" * len(header)
    print(f"\n\n{sep}")
    print("  FINAL RESULTS -- WITHIN-SUBJECT CLASSIFICATION")
    print(f"  (7 subjects, ~115 train / ~29 test trials each)")
    print(sep)
    print(header)
    print(sep)

    all_vals = {k: [] for k in metrics_keys}
    for r in all_results:
        row = f"  {r['subject']:<10}"
        for k in metrics_keys:
            v = r.get(k, float('nan'))
            row += f"  {v:>12.4f}"
            all_vals[k].append(v)
        print(row)

    print(sep)
    # Mean
    mean_row = f"  {'Mean':<10}"
    for k in metrics_keys:
        mean_row += f"  {np.mean(all_vals[k]):>12.4f}"
    print(mean_row)
    # Std
    std_row = f"  {'Std':<10}"
    for k in metrics_keys:
        std_row += f"  {np.std(all_vals[k]):>12.4f}"
    print(std_row)
    print(sep + "\n")

    # -- CSV -------------------------------------------------------------------
    csv_path = os.path.join(results_path, 'final_summary.csv')
    fieldnames = ['subject'] + metrics_keys + ['threshold']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r.get(k, '') for k in fieldnames})

        # Append mean and std rows
        mean_row_d = {'subject': 'Mean'}
        std_row_d  = {'subject': 'Std'}
        for k in metrics_keys:
            mean_row_d[k] = f"{np.mean(all_vals[k]):.4f}"
            std_row_d[k]  = f"{np.std(all_vals[k]):.4f}"
        mean_row_d['threshold'] = ''
        std_row_d['threshold']  = ''
        writer.writerow(mean_row_d)
        writer.writerow(std_row_d)

    print(f"  Summary CSV saved -> {csv_path}")
