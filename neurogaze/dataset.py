"""
dataset.py -- Multimodal dataset + LOSO DataLoader factory.

Each sample: (eeg, et, profile, label, subject_idx)
  eeg         : FloatTensor (19, 300)
  et          : FloatTensor  (6, 120)
  profile     : FloatTensor  (19,)
  label       : LongTensor   scalar  0/1
  subject_idx : LongTensor   scalar  0..6
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from config import CONFIG


class MultimodalEEGDataset(Dataset):
    def __init__(self, eeg, et, profile, labels, subject_ids, augment=False):
        self.eeg         = torch.from_numpy(eeg.astype(np.float32))
        self.et          = torch.from_numpy(et.astype(np.float32))
        self.profile     = torch.from_numpy(profile.astype(np.float32))
        self.labels      = torch.from_numpy(labels.astype(np.int64))
        self.subject_ids = torch.from_numpy(subject_ids.astype(np.int64))
        self.augment     = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        eeg   = self.eeg[idx].clone()
        et    = self.et[idx].clone()
        prof  = self.profile[idx]
        lbl   = self.labels[idx]
        subj  = self.subject_ids[idx]

        if self.augment:
            # EEG augmentation
            eeg = eeg + CONFIG['aug_eeg_noise'] * torch.randn_like(eeg)
            shift = np.random.randint(-CONFIG['aug_time_shift'],
                                       CONFIG['aug_time_shift'] + 1)
            if shift != 0:
                eeg = torch.roll(eeg, shift, dims=1)
            if np.random.rand() < CONFIG['aug_channel_drop']:
                eeg[np.random.randint(eeg.shape[0])] = 0.0

            # ET augmentation (mild noise only)
            et = et + CONFIG['aug_et_noise'] * torch.randn_like(et)

        return eeg, et, prof, lbl, subj


def _load(sid, processed_path, subject_idx):
    path = os.path.join(processed_path, f"{sid}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Processed file not found: {path}\n"
            "Run: python main.py  (preprocessing runs automatically)"
        )
    d  = np.load(path)
    si = np.full(len(d['labels']), subject_idx, dtype=np.int64)
    return d['eeg'], d['et'], d['profile'], d['labels'], si


def make_loso_loaders(held_out_idx, processed_path=None):
    processed_path = processed_path or CONFIG['processed_path']
    subjects       = CONFIG['subjects']
    held_out_sid   = subjects[held_out_idx]

    tr_eeg, tr_et, tr_prof, tr_lbl, tr_subj = [], [], [], [], []
    for i, sid in enumerate(subjects):
        eeg, et, prof, lbl, si = _load(sid, processed_path, i)
        if i == held_out_idx:
            te_eeg, te_et, te_prof, te_lbl, te_subj = eeg, et, prof, lbl, si
        else:
            tr_eeg.append(eeg); tr_et.append(et); tr_prof.append(prof)
            tr_lbl.append(lbl); tr_subj.append(si)

    tr_eeg  = np.concatenate(tr_eeg,  axis=0)
    tr_et   = np.concatenate(tr_et,   axis=0)
    tr_prof = np.concatenate(tr_prof, axis=0)
    tr_lbl  = np.concatenate(tr_lbl,  axis=0)
    tr_subj = np.concatenate(tr_subj, axis=0)

    # Class weights
    n_total = len(tr_lbl)
    n_buy   = max(int((tr_lbl == 1).sum()), 1)
    n_nobuy = max(int((tr_lbl == 0).sum()), 1)
    w_nobuy = n_total / (2.0 * n_nobuy)
    w_buy   = n_total / (2.0 * n_buy)
    class_weights = torch.tensor([w_nobuy, w_buy], dtype=torch.float32)

    # Balanced sampler
    sample_w = np.where(tr_lbl == 1, w_buy, w_nobuy).astype(np.float32)
    sampler  = WeightedRandomSampler(
        torch.from_numpy(sample_w), num_samples=n_total, replacement=True
    )

    bs = CONFIG['batch_sz']
    train_loader = DataLoader(
        MultimodalEEGDataset(tr_eeg, tr_et, tr_prof, tr_lbl, tr_subj, augment=True),
        batch_size=bs, sampler=sampler, drop_last=False,
        num_workers=0, pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        MultimodalEEGDataset(te_eeg, te_et, te_prof, te_lbl, te_subj, augment=False),
        batch_size=bs, shuffle=False, drop_last=False,
        num_workers=0, pin_memory=torch.cuda.is_available(),
    )

    tr_buy = int((tr_lbl == 1).sum()); te_buy = int((te_lbl == 1).sum())
    print(f"  LOSO fold: test={held_out_sid} | "
          f"Train {n_total} (Buy={tr_buy} NoBuy={n_total-tr_buy}) | "
          f"Test {len(te_lbl)} (Buy={te_buy} NoBuy={len(te_lbl)-te_buy})")

    return train_loader, test_loader, class_weights, held_out_sid
