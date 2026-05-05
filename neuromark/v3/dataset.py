"""
v3/dataset.py -- Dataset and k-fold DataLoader factory for NeuroMktNet v3.

Key difference from v2:
  - Computes EEG band-power features at load time (no re-preprocessing)
  - Provides make_kfold_loaders() for within-subject pooled 10-fold CV
    (replicates Usman et al. 2024 evaluation protocol)
  - No DANN domain labels needed
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset
from sklearn.model_selection import StratifiedKFold

from v3.features import extract_band_powers, band_feat_dim as _band_feat_dim


# ── Base dataset (no augmentation, all data in memory) ───────────────────────

class NeuroMktDatasetV3(Dataset):
    """
    Loads all .npz files into memory and computes band-power features.

    Parameters
    ----------
    npz_paths   : list of paths to preprocessed subject .npz files
    ch_indices  : if set, slice EEG to these channel indices (for 5-ch mode)
    """

    def __init__(
        self,
        npz_paths:  list[str],
        ch_indices: list[int] | None = None,
    ) -> None:
        eegs, ets, profiles, labels, fam = [], [], [], [], []

        for path in npz_paths:
            data = np.load(path, allow_pickle=True)
            eegs.append(data['eeg'])
            ets.append(data['et'])
            profiles.append(data['profile'])
            labels.append(data['labels'])
            fam.append(data['familiarity'])

        self.eeg     = np.concatenate(eegs,     axis=0).astype(np.float32)
        self.et      = np.concatenate(ets,      axis=0).astype(np.float32)
        self.profile = np.concatenate(profiles, axis=0).astype(np.float32)
        self.labels  = np.concatenate(labels,   axis=0).astype(np.int64)
        self.fam     = np.concatenate(fam,      axis=0).astype(np.int64)

        self.ch_indices = ch_indices
        if ch_indices is not None:
            self.eeg = self.eeg[:, ch_indices, :]

        # Pre-compute band-power features (CPU-only, one-time cost at load)
        n = len(self.eeg)
        print(f"  [v3] Computing band features for {n} epochs ...", flush=True)
        self.band_feats = np.stack(
            [extract_band_powers(self.eeg[i], sfreq=300, ch_indices=ch_indices)
             for i in range(n)],
            axis=0,
        ).astype(np.float32)   # (N, d_band)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.eeg[idx].copy()),
            torch.from_numpy(self.et[idx].copy()),
            torch.from_numpy(self.profile[idx]),
            torch.from_numpy(self.band_feats[idx]),
            torch.tensor(self.labels[idx],  dtype=torch.long),
            torch.tensor(self.fam[idx],     dtype=torch.long),
        )


# ── Augmentation wrapper (avoids loading data twice) ─────────────────────────

class _AugSubset(Dataset):
    """Applies on-the-fly augmentation to a subset of NeuroMktDatasetV3."""

    def __init__(self, base: NeuroMktDatasetV3, indices: np.ndarray) -> None:
        self.base    = base
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        orig = int(self.indices[idx])
        eeg, et, profile, band_f, label, fam = self.base[orig]

        # EEG: Gaussian noise
        eeg = eeg + torch.randn_like(eeg) * 0.03
        # EEG: random channel dropout
        ch_mask = (torch.rand(eeg.shape[0], 1) > 0.10).float()
        eeg = eeg * ch_mask
        # EEG: circular time shift ±15 samples
        eeg = torch.roll(eeg, int(torch.randint(-15, 16, (1,))), dims=-1)

        # ET: circular time shift ±6 samples + noise
        et = torch.roll(et, int(torch.randint(-6, 7, (1,))), dims=-1)
        et = (et + torch.randn_like(et) * 0.02).clamp(0.0, 1.0)

        return eeg, et, profile, band_f, label, fam


# ── K-fold DataLoader factory ─────────────────────────────────────────────────

def make_kfold_loaders(
    processed_dir: str  | None = None,
    n_splits:      int = 10,
    fold_idx:      int = 0,
    batch_size:    int = 64,
    ch_indices:    list[int] | None = None,
    random_state:  int = 42,
    full_ds:       'NeuroMktDatasetV3 | None' = None,
) -> tuple[DataLoader, DataLoader]:
    """
    Pool all subjects, stratified k-fold split.

    Replicates the within-subject 10-fold stratified CV used by
    Usman et al. (Frontiers 2024) — subjects appear in both train and
    test folds, enabling the model to exploit person-specific patterns.

    Pass `full_ds` to reuse an already-loaded dataset across folds
    (avoids re-computing band features for every fold).

    Train loader: augmented + class-balanced (weighted sampler)
    Test  loader: clean, no augmentation
    """
    if full_ds is None:
        all_npz = sorted(glob.glob(os.path.join(processed_dir, 'S*.npz')))
        if not all_npz:
            raise FileNotFoundError(f"No S*.npz files in {processed_dir}")
        full_ds = NeuroMktDatasetV3(all_npz, ch_indices=ch_indices)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits      = list(skf.split(np.arange(len(full_ds)), full_ds.labels))
    train_idx, test_idx = splits[fold_idx]

    train_labels = full_ds.labels[train_idx]
    n_buy   = int(train_labels.sum())
    n_nobuy = len(train_labels) - n_buy
    w_buy   = len(train_labels) / (2.0 * max(n_buy,   1))
    w_nobuy = len(train_labels) / (2.0 * max(n_nobuy, 1))
    weights = np.where(train_labels == 1, w_buy, w_nobuy).astype(np.float32)
    sampler = WeightedRandomSampler(
        torch.from_numpy(weights), len(train_idx), replacement=True
    )

    train_loader = DataLoader(
        _AugSubset(full_ds, train_idx),
        batch_size=batch_size, sampler=sampler,
        num_workers=0, pin_memory=False,
    )
    test_loader = DataLoader(
        Subset(full_ds, test_idx),
        batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False,
    )

    return train_loader, test_loader


def get_band_feat_dim(n_ch: int, ch_indices: list[int] | None) -> int:
    """Return the band-feature vector length for a given channel selection."""
    return _band_feat_dim(n_ch, ch_indices)
