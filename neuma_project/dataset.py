"""
dataset.py -- PyTorch Dataset and per-subject DataLoader factory.

WHY WITHIN-SUBJECT SPLIT (not cross-subject)?
----------------------------------------------
With only 7 subjects, cross-subject generalisation cannot be assessed
reliably -- the variance between folds would dwarf any real signal.
Within-subject classification answers a different but equally valid
question: "Can we predict from this person's EEG alone whether they
will buy a product?"  This is the standard evaluation protocol for
small-N EEG neuromarketing studies (Yadava 2017, Tao 2022, etc.).
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedShuffleSplit

from config import CONFIG


# -- Dataset -------------------------------------------------------------------

class SubjectDataset(Dataset):
    """
    Wraps pre-epoched EEG data for one subject's train or test split.

    Each sample returns:
        eeg   : FloatTensor  (19, 600)   z-scored EEG epoch
        label : LongTensor   scalar      0=NoBuy  1=Buy
    """

    def __init__(
        self,
        epochs: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        epochs  : (N, 19, 600)  float32
        labels  : (N,)          int32
        augment : add light Gaussian noise to EEG (train only)
        """
        self.epochs  = torch.from_numpy(epochs.astype(np.float32))   # (N, 19, 600)
        self.labels  = torch.from_numpy(labels.astype(np.int64))     # (N,)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        eeg   = self.epochs[idx]                      # (19, 600)
        label = self.labels[idx]                      # scalar

        if self.augment:
            # Additive Gaussian noise ?=0.03 -- mild regularisation for
            # the tiny training set (~115 samples per subject)
            eeg = eeg + 0.03 * torch.randn_like(eeg)

        return eeg, label


# -- DataLoader factory --------------------------------------------------------

def make_subject_loaders(
    subject_id:     str,
    processed_path: str  = None,
    train_ratio:    float = None,
    seed:           int   = None,
) -> tuple[DataLoader, DataLoader, torch.Tensor]:
    """
    Build train and test DataLoaders for a single subject.

    Strategy
    --------
    * Stratified 80/20 split so the Buy/NoBuy ratio is the same in
      both partitions even though Buy trials are rare (~1:7).
    * WeightedRandomSampler on the train loader so every batch sees a
      balanced mix of Buy and NoBuy samples.
    * Test loader uses sequential sampling (no shuffling) for
      reproducible evaluation.

    Parameters
    ----------
    subject_id     : e.g. 'S01'
    processed_path : directory containing <subject_id>.npz
    train_ratio    : fraction of trials for training (default 0.8)
    seed           : random seed (default from CONFIG)

    Returns
    -------
    train_loader : DataLoader with WeightedRandomSampler
    test_loader  : DataLoader  (sequential)
    class_weights: FloatTensor (2,)  per-class loss weights (train set)
    """
    processed_path = processed_path or CONFIG['processed_path']
    train_ratio    = train_ratio    or CONFIG['train_ratio']
    seed           = seed           or CONFIG['random_seed']

    npz_path = os.path.join(processed_path, f"{subject_id}.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"Processed file not found: {npz_path}\n"
            f"Run preprocess_all() first."
        )

    data   = np.load(npz_path)
    epochs = data['epochs']   # (N, 19, 600)
    labels = data['labels']   # (N,)

    # -- Stratified train/test split ------------------------------------------
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=1.0 - train_ratio,
        random_state=seed,
    )
    train_idx, test_idx = next(splitter.split(epochs, labels))

    train_epochs = epochs[train_idx]
    train_labels = labels[train_idx]
    test_epochs  = epochs[test_idx]
    test_labels  = labels[test_idx]

    # -- Class weights (for focal loss) ---------------------------------------
    n_total = len(train_labels)
    n_buy   = int((train_labels == 1).sum())
    n_nobuy = int((train_labels == 0).sum())

    # Inverse-frequency weights; higher weight = rarer class
    w_nobuy = n_total / (2.0 * n_nobuy) if n_nobuy > 0 else 1.0
    w_buy   = n_total / (2.0 * n_buy)   if n_buy   > 0 else 1.0
    class_weights = torch.tensor([w_nobuy, w_buy], dtype=torch.float32)

    # -- WeightedRandomSampler -------------------------------------------------
    sample_weights = np.where(train_labels == 1, w_buy, w_nobuy)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).float(),
        num_samples=len(train_labels),
        replacement=True,
    )

    # -- Datasets --------------------------------------------------------------
    train_ds = SubjectDataset(train_epochs, train_labels, augment=True)
    test_ds  = SubjectDataset(test_epochs,  test_labels,  augment=False)

    batch_sz = CONFIG['batch_sz']

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_sz,
        sampler=sampler,
        drop_last=False,
        num_workers=0,     # 0 = main process (safe on Windows)
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_sz,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    # -- Print split summary --------------------------------------------------
    tr_buy   = int((train_labels == 1).sum())
    tr_nobuy = int((train_labels == 0).sum())
    te_buy   = int((test_labels == 1).sum())
    te_nobuy = int((test_labels == 0).sum())

    print(f"  {subject_id} split -> "
          f"Train: {len(train_labels)} (Buy={tr_buy}, NoBuy={tr_nobuy}) | "
          f"Test:  {len(test_labels)} (Buy={te_buy}, NoBuy={te_nobuy})")

    return train_loader, test_loader, class_weights
