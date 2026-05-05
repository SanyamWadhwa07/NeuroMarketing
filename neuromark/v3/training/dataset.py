"""
v3 dataset.py -- Dataset utilities for v3 experiments.

Provides NeuroMktArrayDataset (array-backed) and pooled k-fold loader factory
that computes band features and optionally applies SMOTE to the train fold.
"""
import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset

from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors

try:
    from imblearn.over_sampling import SMOTE
    _HAS_SMOTE = True
except Exception:
    _HAS_SMOTE = False

from ..pipeline.extract_features import extract_band_powers
from neuromark.v3.config import CONFIG


class NeuroMktArrayDataset(Dataset):
    """Array-backed dataset that returns band features too.

    Arrays expected shapes:
      eeg: (N, n_ch, n_times)
      et:  (N, 6, 120)
      profile: (N, profile_dim)
      labels: (N,)
      fam: (N,)
      subj: (N,)
      band_feats: (N, band_dim)
    """

    def __init__(self, eeg, et, profile, labels, fam, subj, band_feats=None, augment=False):
        self.eeg = eeg.astype(np.float32)
        self.et = et.astype(np.float32)
        self.profile = profile.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.fam = fam.astype(np.int64)
        self.subj = subj.astype(np.int64)
        self.band_feats = band_feats.astype(np.float32) if band_feats is not None else None
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        eeg = torch.from_numpy(self.eeg[idx].copy())
        et = torch.from_numpy(self.et[idx].copy())
        profile = torch.from_numpy(self.profile[idx].copy())
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        fam = torch.tensor(self.fam[idx], dtype=torch.long)
        subj = torch.tensor(self.subj[idx], dtype=torch.long)

        if self.band_feats is not None:
            band = torch.from_numpy(self.band_feats[idx].copy())
        else:
            band = torch.zeros((CONFIG.get('band_feat_dim', 86),), dtype=torch.float32)

        if self.augment:
            eeg = eeg + torch.randn_like(eeg) * 0.03

        return eeg, et, profile, label, fam, subj, band


def _load_all_npz(processed_dir, ch_indices=None):
    all_npz = sorted(glob.glob(os.path.join(processed_dir, 'S*.npz')))
    eegs, ets, profiles, labels, fam, subj_ids = [], [], [], [], [], []
    for path in all_npz:
        data = np.load(path, allow_pickle=True)
        sid = os.path.splitext(os.path.basename(path))[0]
        N = len(data['labels'])
        eeg = data['eeg']  # (N, 19, 300)
        if ch_indices is not None:
            eeg = eeg[:, ch_indices, :]
        eegs.append(eeg)
        ets.append(data['et'])
        profiles.append(data['profile'])
        labels.append(data['labels'])
        fam.append(data['familiarity'])
        subj_ids.append(np.full(N, sid, dtype=object))

    eeg = np.concatenate(eegs, axis=0)
    et = np.concatenate(ets, axis=0)
    profile = np.concatenate(profiles, axis=0)
    labels = np.concatenate(labels, axis=0).astype(np.int64)
    fam = np.concatenate(fam, axis=0).astype(np.int64)
    subj = np.concatenate(subj_ids, axis=0)
    # map subject string IDs (e.g., 'S01') to integer indices
    unique_sids = sorted(np.unique(subj))
    sid_map = {s: i for i, s in enumerate(unique_sids)}
    subj_idx = np.array([sid_map[s] for s in subj], dtype=np.int64)
    return eeg, et, profile, labels, fam, subj_idx


def make_pooled_kfold_loaders(processed_dir: str, n_splits: int = 10, fold_idx: int = 0,
                              batch_size: int = 64, ch_indices: list = None, use_smote: bool = True):
    """Pool all subjects, stratified k-fold split, optional SMOTE on train set.

    Returns train_loader, test_loader for the requested fold index.
    """
    eeg, et, profile, labels, fam, subj = _load_all_npz(processed_dir, ch_indices=ch_indices)

    # compute band features for all epochs
    N = len(labels)
    band_feats = np.stack([extract_band_powers(eeg[i]) for i in range(N)], axis=0)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(N), labels))
    train_idx, test_idx = splits[fold_idx]

    X_train_b = band_feats[train_idx]
    y_train = labels[train_idx]

    # Optionally apply SMOTE to band features and then duplicate nearest neighbours
    if use_smote and _HAS_SMOTE:
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X_train_b, y_train)
        # identify synthetic samples (rows in X_res not present in X_train_b)
        if len(X_res) > len(X_train_b):
            nbrs = NearestNeighbors(n_neighbors=1).fit(X_train_b)
            synth = X_res[len(X_train_b):]
            dists, idxs = nbrs.kneighbors(synth)
            # build augmented arrays by appending nearest-neighbour raw arrays
            aug_eeg = np.concatenate([eeg[train_idx], eeg[train_idx][idxs.flatten()]], axis=0)
            aug_et = np.concatenate([et[train_idx], et[train_idx][idxs.flatten()]], axis=0)
            aug_profile = np.concatenate([profile[train_idx], profile[train_idx][idxs.flatten()]], axis=0)
            aug_labels = np.concatenate([y_train, y_res[len(X_train_b):]], axis=0)
            aug_fam = np.concatenate([fam[train_idx], fam[train_idx][idxs.flatten()]], axis=0)
            aug_subj = np.concatenate([subj[train_idx], subj[train_idx][idxs.flatten()]], axis=0)
            aug_band = np.concatenate([X_train_b, synth], axis=0)
        else:
            aug_eeg = eeg[train_idx]
            aug_et = et[train_idx]
            aug_profile = profile[train_idx]
            aug_labels = y_train
            aug_fam = fam[train_idx]
            aug_subj = subj[train_idx]
            aug_band = X_train_b
    else:
        # fallback: no SMOTE, use original train indices
        aug_eeg = eeg[train_idx]
        aug_et = et[train_idx]
        aug_profile = profile[train_idx]
        aug_labels = y_train
        aug_fam = fam[train_idx]
        aug_subj = subj[train_idx]
        aug_band = X_train_b

    train_ds = NeuroMktArrayDataset(aug_eeg, aug_et, aug_profile, aug_labels, aug_fam, aug_subj, band_feats=aug_band, augment=True)
    test_ds = NeuroMktArrayDataset(eeg[test_idx], et[test_idx], profile[test_idx], labels[test_idx], fam[test_idx], subj[test_idx], band_feats=band_feats[test_idx], augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    test_loader = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    return train_loader, test_loader
