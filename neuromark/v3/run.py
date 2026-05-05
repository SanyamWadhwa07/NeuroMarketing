"""
v3/run.py -- Entry point for NeuroMktNet v3 (within-subject k-fold CV).

Usage
-----
# Full 10-fold, all 19 EEG channels:
    python neuromark/v3/run.py

# 10-fold with only 5 frontal channels:
    python neuromark/v3/run.py --channels 5

# Quick 3-fold test:
    python neuromark/v3/run.py --folds 3

# Run both 5-ch and 19-ch back-to-back (single command):
    python neuromark/v3/run.py --run full
"""

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..'))   # neuromark/
sys.path.insert(0, os.path.join(_HERE, '..', '..'))  # repo root

from config          import CONFIG
from v3.dataset      import get_band_feat_dim
from v3.trainer      import run_kfold


def _build_cfg() -> dict:
    cfg = dict(CONFIG)
    cfg['dropout']             = 0.4
    cfg['n_epochs']            = 150
    cfg['patience']            = 50
    cfg['lr']                  = 1e-4
    cfg['weight_decay']        = 5e-4
    cfg['mixup_alpha']         = 0.3
    cfg['familiarity_weight']  = 0.05
    return cfg


def _run_one(channels: str, folds: int, processed_dir: str, device) -> None:
    cfg = _build_cfg()

    ch_indices = None
    if channels == '5':
        top5 = ['Fp1', 'Fp2', 'Fz', 'F3', 'F4']
        ch_indices = [CONFIG['eeg_channels'].index(c) for c in top5]
        cfg['eeg_n_ch'] = 5
        print(f"\nChannel mode: 5 frontal  {top5}  (indices {ch_indices})")
    else:
        cfg['eeg_n_ch'] = 19
        print("\nChannel mode: all 19 channels")

    cfg['band_feat_dim'] = get_band_feat_dim(cfg['eeg_n_ch'], ch_indices)
    print(f"Band-feature dim: {cfg['band_feat_dim']}")
    print(f"Device: {device}")

    run_kfold(
        processed_dir = processed_dir,
        cfg           = cfg,
        n_splits      = folds,
        ch_indices    = ch_indices,
        device        = device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description='NeuroMktNet v3 — within-subject k-fold CV'
    )
    parser.add_argument(
        '--folds', type=int, default=10,
        help='Number of CV folds (default: 10)',
    )
    parser.add_argument(
        '--channels', choices=['19', '5'], default='19',
        help='EEG channel set: 19 (all) or 5 (frontal only)',
    )
    parser.add_argument(
        '--run', choices=['full'], default=None,
        help='--run full: run 5-ch then 19-ch back-to-back',
    )
    parser.add_argument(
        '--data-dir', default=None,
        help='Override path to processed .npz directory',
    )
    parser.add_argument(
        '--device', default=None,
        help='Force device: cuda / cuda:0 / cpu  (default: auto-detect)',
    )
    args = parser.parse_args()

    processed_dir = args.data_dir or _build_cfg()['processed_dir']
    if not os.path.isdir(processed_dir):
        print(f"ERROR: processed data directory not found:\n  {processed_dir}")
        print("Run:  python neuromark/preprocess.py  first.")
        sys.exit(1)

    import torch
    device = torch.device(args.device) if args.device else \
             torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.run == 'full':
        print("=" * 65)
        print("  FULL RUN: 5-channel frontal  →  19-channel full")
        print("=" * 65)
        _run_one('5',  args.folds, processed_dir, device)
        print("\n" + "=" * 65)
        print("  5-ch done. Starting 19-ch run ...")
        print("=" * 65)
        _run_one('19', args.folds, processed_dir, device)
    else:
        _run_one(args.channels, args.folds, processed_dir, device)


if __name__ == '__main__':
    main()
