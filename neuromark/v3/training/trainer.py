"""
v3 trainer utilities: training and evaluation helpers for k-fold experiments.
"""
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score


def train_epoch(model, loader, optimizer, device, cfg):
    model.train()
    total_loss = 0.0
    for batch in loader:
        eeg, et, profile, label, fam, subj, band = batch
        eeg = eeg.to(device)
        et = et.to(device)
        profile = profile.to(device)
        band = band.to(device)
        label = label.to(device)

        optimizer.zero_grad()
        out = model(eeg, et, profile, band, lam=0.0)
        logits = out['buy_logits']
        loss = F.cross_entropy(logits, label)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * eeg.size(0)

    return total_loss / len(loader.dataset)


def evaluate(model, loader, device):
    model.eval()
    ys, ys_pred = [], []
    with torch.no_grad():
        for batch in loader:
            eeg, et, profile, label, fam, subj, band = batch
            eeg = eeg.to(device)
            et = et.to(device)
            profile = profile.to(device)
            band = band.to(device)
            out = model(eeg, et, profile, band, lam=0.0)
            logits = out['buy_logits']
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            ys_pred.append(probs)
            ys.append(label.numpy())

    y_true = np.concatenate(ys, axis=0)
    y_score = np.concatenate(ys_pred, axis=0)

    try:
        auc = roc_auc_score(y_true, y_score)
    except Exception:
        auc = float('nan')

    y_pred = (y_score >= 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)

    return {'auc': auc, 'acc': acc}
