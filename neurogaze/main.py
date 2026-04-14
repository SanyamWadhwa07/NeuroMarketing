"""
main.py -- NeuroGaze end-to-end pipeline runner.

Usage
-----
  python main.py                 # full pipeline
  python main.py --reprocess     # force redo preprocessing
  python main.py --eval-only     # skip training, load checkpoints
  python main.py --subject S01   # single subject (debug)
  python main.py --device cpu    # force CPU

Pipeline
--------
  1. Preprocess: .mat -> .npz  (EEG + ET + Profile + labels)
  2. LOSO train: 7 folds, each trains on 6 subjects, tests on 1
  3. Evaluate:   per-fold metrics + aggregate table + CSV + plots
"""

import argparse
import os
import random
import sys
import time

import numpy as np
import torch

from config import CONFIG


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def parse_args():
    p = argparse.ArgumentParser(description='NeuroGaze multimodal buy-intent pipeline')
    p.add_argument('--reprocess', action='store_true',
                   help='Force redo preprocessing')
    p.add_argument('--eval-only', action='store_true',
                   help='Skip training, load existing checkpoints')
    p.add_argument('--subject', type=str, default=None, metavar='SID',
                   help='Run single LOSO fold for this subject (debug)')
    p.add_argument('--device', type=str, default=None,
                   help='cuda or cpu (auto-detect by default)')
    return p.parse_args()


def stage_preprocess(reprocess):
    print("\n" + "=" * 60)
    print("STAGE 1 -- PREPROCESSING (EEG + ET + Profile)")
    print("=" * 60)
    from preprocess import preprocess_all
    preprocess_all(
        data_path      = CONFIG['data_path'],
        processed_path = CONFIG['processed_path'],
        overwrite      = reprocess,
    )


def run_fold(fold_idx, device, eval_only):
    from dataset  import make_loso_loaders
    from train    import train_subject, load_best_checkpoint
    from evaluate import evaluate_subject

    train_loader, test_loader, class_weights, held_out_sid = \
        make_loso_loaders(fold_idx, processed_path=CONFIG['processed_path'])

    if not eval_only:
        train_subject(
            fold_idx      = fold_idx,
            held_out_sid  = held_out_sid,
            train_loader  = train_loader,
            test_loader   = test_loader,
            class_weights = class_weights,
            device        = device,
            config        = CONFIG,
        )

    model = load_best_checkpoint(held_out_sid, device,
                                 checkpoint_dir=CONFIG['checkpoint_dir'])
    metrics = evaluate_subject(
        held_out_sid = held_out_sid,
        model        = model,
        test_loader  = test_loader,
        device       = device,
        results_path = CONFIG['results_path'],
    )
    return metrics


def main():
    args    = parse_args()
    t_start = time.time()
    set_seed(CONFIG['random_seed'])

    device = torch.device(args.device if args.device
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))

    for d in [CONFIG['processed_path'], CONFIG['results_path'],
              CONFIG['checkpoint_dir']]:
        os.makedirs(d, exist_ok=True)

    print("\n" + "=" * 60)
    print("  NeuroGaze: Multimodal EEG+ET Buy-Intent DANN")
    print("=" * 60)
    print(f"  Device      : {device}")
    print(f"  Subjects    : {CONFIG['subjects']}")
    print(f"  EEG         : {CONFIG['eeg_n_ch']}ch x {CONFIG['eeg_n_times']} samples")
    print(f"  ET          : {CONFIG['et_n_ch']}ch  x {CONFIG['et_n_times']} samples")
    print(f"  Profile dim : {CONFIG['profile_dim']}")
    print(f"  Evaluation  : Leave-One-Subject-Out (LOSO)")

    # Select folds to run
    subjects = CONFIG['subjects']
    if args.subject:
        if args.subject not in subjects:
            print(f"[main] ERROR: '{args.subject}' not in {subjects}")
            sys.exit(1)
        fold_indices = [subjects.index(args.subject)]
    else:
        fold_indices = list(range(len(subjects)))

    # Preprocessing
    if not args.eval_only:
        stage_preprocess(reprocess=args.reprocess)
    else:
        print("\n[main] --eval-only: skipping preprocessing and training.")

    # LOSO folds
    all_results = []
    for fi in fold_indices:
        sid = subjects[fi]
        print(f"\n{'='*60}")
        print(f"  LOSO FOLD {fi+1}/{len(subjects)} -- held-out: {sid}")
        print(f"{'='*60}")

        if args.eval_only:
            ckpt = os.path.join(CONFIG['checkpoint_dir'], f"best_{sid}.pt")
            if not os.path.exists(ckpt):
                print(f"  [main] Checkpoint not found: {ckpt} -- skipping.")
                continue

        metrics = run_fold(fi, device, eval_only=args.eval_only)
        all_results.append(metrics)

    # Aggregate
    if len(all_results) > 1:
        print(f"\n{'='*60}")
        print("AGGREGATE RESULTS")
        print(f"{'='*60}")
        from evaluate import evaluate_all
        evaluate_all(all_results, results_path=CONFIG['results_path'])

    elapsed = time.time() - t_start
    m, s = divmod(int(elapsed), 60)
    print(f"\n[main] Total runtime: {m}m {s}s")
    print("[main] Done.\n")


if __name__ == '__main__':
    main()
