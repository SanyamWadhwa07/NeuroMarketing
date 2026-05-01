"""
dataset.py -- PyTorch Dataset and LOSO DataLoader factory for NeuroMktNet.

Each .npz file in the processed directory corresponds to one subject.
LOSO (Leave-One-Subject-Out) splits hold out one subject for testing and
train on all remaining subjects.
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


class NeuroMktDataset(Dataset):
    """
    Loads one or more preprocessed .npz files into a unified dataset.

    Parameters
    ----------
    npz_paths    : list of paths to .npz files to include
    subject_map  : dict mapping subject_id → integer index (for domain labels)
    augment      : if True, apply augmentation to EEG+ET at train time
    """

    def __init__(
        self,
        npz_paths:   list[str],
        subject_map: dict[str, int],
        augment:     bool = False,
    ) -> None:
        self.augment = augment

        eegs, ets, profiles, labels, fam, subj_ids = [], [], [], [], [], []

        for path in npz_paths:
            data = np.load(path, allow_pickle=True)
            sid  = os.path.splitext(os.path.basename(path))[0]

            N = len(data['labels'])
            eegs.append(data['eeg'])
            ets.append(data['et'])
            profiles.append(data['profile'])
            labels.append(data['labels'])
            fam.append(data['familiarity'])
            subj_ids.append(np.full(N, subject_map.get(sid, 0), dtype=np.int64))

        self.eeg     = np.concatenate(eegs,     axis=0).astype(np.float32)
        self.et      = np.concatenate(ets,      axis=0).astype(np.float32)
        self.profile = np.concatenate(profiles, axis=0).astype(np.float32)
        self.labels  = np.concatenate(labels,   axis=0).astype(np.int64)
        self.fam     = np.concatenate(fam,      axis=0).astype(np.int64)
        self.subj    = np.concatenate(subj_ids, axis=0)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        eeg     = torch.from_numpy(self.eeg[idx].copy())
        et      = torch.from_numpy(self.et[idx].copy())
        profile = torch.from_numpy(self.profile[idx])
        label   = torch.tensor(self.labels[idx], dtype=torch.long)
        fam     = torch.tensor(self.fam[idx],    dtype=torch.long)
        subj    = torch.tensor(self.subj[idx],   dtype=torch.long)

        if self.augment:
            # EEG: Gaussian noise
            eeg = eeg + torch.randn_like(eeg) * 0.03

            # EEG: random channel dropout (zero out each channel independently)
            ch_mask = (torch.rand(eeg.shape[0], 1) > 0.10).float()
            eeg = eeg * ch_mask

            # EEG + ET: circular time shift ±15 samples (EEG), ±6 samples (ET)
            shift_eeg = torch.randint(-15, 16, (1,)).item()
            eeg = torch.roll(eeg, shift_eeg, dims=-1)

            shift_et = torch.randint(-6, 7, (1,)).item()
            et = torch.roll(et, shift_et, dims=-1)

            # ET: Gaussian noise
            et = et + torch.randn_like(et) * 0.02
            # Clip ET to [0, 1] after noise (it was normalised to that range)
            et = et.clamp(0.0, 1.0)

        return eeg, et, profile, label, fam, subj


def make_loso_loaders(
    processed_dir: str,
    held_out_sid:  str,
    subject_map:   dict[str, int],
    batch_size:    int = 64,
) -> tuple[DataLoader, DataLoader]:
    """
    Build train and test DataLoaders for one LOSO fold.

    Train set: all subjects except held_out_sid (with augmentation + oversampling)
    Test set : held_out_sid only (no augmentation)
    """
    all_npz = sorted(glob.glob(os.path.join(processed_dir, 'S*.npz')))

    train_paths = [p for p in all_npz if os.path.splitext(os.path.basename(p))[0] != held_out_sid]
    test_paths  = [p for p in all_npz if os.path.splitext(os.path.basename(p))[0] == held_out_sid]

    if not test_paths:
        raise FileNotFoundError(f"No .npz file found for {held_out_sid} in {processed_dir}")

    train_ds = NeuroMktDataset(train_paths, subject_map, augment=True)
    test_ds  = NeuroMktDataset(test_paths,  subject_map, augment=False)

    # Weighted random sampler to oversample the minority (Buy) class
    labels   = train_ds.labels
    n_buy    = labels.sum()
    n_nobuy  = len(labels) - n_buy
    w_buy    = len(labels) / (2.0 * max(n_buy, 1))
    w_nobuy  = len(labels) / (2.0 * max(n_nobuy, 1))
    weights  = np.where(labels == 1, w_buy, w_nobuy)
    sampler  = WeightedRandomSampler(
        torch.from_numpy(weights).float(),
        num_samples=len(train_ds),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=0, pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=False,
    )

    return train_loader, test_loader


def build_subject_map(processed_dir: str) -> dict[str, int]:
    """Map subject IDs to integer indices (used as domain labels)."""
    sids = sorted([
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(processed_dir, 'S*.npz'))
    ])
    return {sid: i for i, sid in enumerate(sids)}
