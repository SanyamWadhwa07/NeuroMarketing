"""
train.py -- CLI: run LOSO cross-subject training for NeuroMktNet.

Usage:
    # Full LOSO (all subjects)
    python train.py

    # Single fold for quick testing
    python train.py --subject S01

    # Use a different processed data directory
    python train.py --data-dir data/processed
"""

import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from config            import CONFIG
from training.trainer  import run_loso, train_fold
from training.dataset  import build_subject_map


def main():
    parser = argparse.ArgumentParser(description='NeuroMktNet LOSO training')
    parser.add_argument('--data-dir', default=CONFIG['processed_dir'],
                        help='Directory with preprocessed .npz files')
    parser.add_argument('--subject',  default=None,
                        help='Run only one LOSO fold (e.g. S01 as held-out)')
    parser.add_argument('--device',   default=None,
                        help='Force device: cpu / cuda / cuda:0 etc.')
    args = parser.parse_args()

    cfg = {**CONFIG, 'processed_dir': os.path.realpath(args.data_dir)}

    if not os.path.isdir(cfg['processed_dir']):
        print(f"ERROR: processed data dir not found: {cfg['processed_dir']}")
        print("Run 'python preprocess.py' first.")
        sys.exit(1)

    device = torch.device(args.device) if args.device else \
             torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    subject_map = build_subject_map(cfg['processed_dir'])

    if args.subject:
        result = train_fold(args.subject, subject_map, cfg, device)
        results = [result]
    else:
        results = run_loso(cfg)

    # Print final summary
    if len(results) > 1:
        aucs = [r['best_auc'] for r in results]
        print(f"\nFinal LOSO AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
        print(f"(baseline neurogaze 7-subject AUC: 0.611 ± 0.055)")

    print("\nDone. Run 'python evaluate.py' to generate full metrics and plots.")


if __name__ == '__main__':
    main()
