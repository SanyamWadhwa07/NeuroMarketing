"""
main.py -- End-to-end pipeline runner for NeuMa within-subject buy-intent prediction.

Usage
-----
  python main.py                  # full pipeline: preprocess -> train all -> evaluate all
  python main.py --reprocess      # force redo preprocessing even if .npz files exist
  python main.py --eval-only      # skip training; load existing checkpoints and evaluate
  python main.py --subject S01    # run only one subject (fast debug)

Pipeline stages
---------------
  1. Check data/raw/ for .mat files  ->  print download instructions if missing
  2. Preprocess all subjects  ->  save to data/processed/<SID>.npz
  3. For each subject:
       a. make_subject_loaders()
       b. train_subject()           (or load checkpoint if --eval-only)
       c. load best checkpoint
       d. evaluate_subject()
  4. evaluate_all()  ->  print summary table + save CSV
  5. Print total runtime
"""

import argparse
import glob
import os
import random
import sys
import time

import numpy as np
import torch

from config import CONFIG


# -- Reproducibility -----------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# -- Step 1: Data check --------------------------------------------------------

def check_raw_data(data_path: str) -> bool:
    """
    Return True if at least one expected .mat file exists.
    Print exact download instructions and exit-friendly message otherwise.
    """
    mat_files = (
        glob.glob(os.path.join(data_path, '*.mat')) +
        glob.glob(os.path.join(data_path, '**/*.mat'), recursive=True)
    )
    mat_files = list(set(mat_files))

    if mat_files:
        found = [os.path.basename(p) for p in sorted(mat_files)]
        print(f"[main] Found {len(mat_files)} .mat file(s) in {data_path}: {found}")
        return True

    print(
        "\n" + "=" * 65 + "\n"
        "  DATA NOT FOUND\n\n"
        "  Please place NeuMa .mat files in:\n"
        f"    {os.path.abspath(data_path)}\n\n"
        "  Download from Figshare:\n"
        "    https://figshare.com/articles/dataset/\n"
        "    NeuMa_PreProcessed_A_multimodal_Neuromarketing_dataset/22117124\n\n"
        "  Files needed (S04 does not exist in the released dataset):\n"
        "    S01.mat  S02.mat  S03.mat\n"
        "    S05.mat  S06.mat  S07.mat  S08.mat\n\n"
        "  Each file contains a nested MATLAB struct with fields:\n"
        "    EEG_clean.Data  (19 x n_samples)  -- continuous EEG\n"
        "    Page1 ... Page6   (24 products each) -- labels + segment times\n"
        + "=" * 65 + "\n"
    )
    return False


# -- Step 2: Preprocessing ------------------------------------------------------

def stage_preprocess(reprocess: bool) -> None:
    print("\n" + "=" * 60)
    print("STAGE 1 -- PREPROCESSING")
    print("=" * 60)
    from preprocess import preprocess_all
    preprocess_all(
        data_path=CONFIG['data_path'],
        processed_path=CONFIG['processed_path'],
        overwrite=reprocess,
    )


# -- Step 3a: Check all processed files present --------------------------------

def _check_processed(subjects: list[str]) -> None:
    processed_path = CONFIG['processed_path']
    missing = []
    for sid in subjects:
        p = os.path.join(processed_path, f"{sid}.npz")
        if not os.path.exists(p):
            missing.append(sid)
    if missing:
        print(f"\n[main] ERROR: missing processed files for: {missing}")
        print(f"       Run without --eval-only to preprocess first.")
        sys.exit(1)


# -- Per-subject pipeline ------------------------------------------------------

def run_subject(
    subject_id: str,
    device:     torch.device,
    eval_only:  bool,
) -> dict:
    """
    Full per-subject pipeline:
      loaders -> train (or skip) -> load checkpoint -> evaluate
    """
    from dataset import make_subject_loaders
    from train   import train_subject, load_best_checkpoint
    from evaluate import evaluate_subject

    print(f"\n{'-' * 60}")
    print(f"  SUBJECT: {subject_id}")
    print(f"{'-' * 60}")

    train_loader, test_loader, class_weights = make_subject_loaders(
        subject_id,
        processed_path=CONFIG['processed_path'],
    )

    if not eval_only:
        train_subject(
            subject_id=subject_id,
            train_loader=train_loader,
            test_loader=test_loader,
            class_weights=class_weights,
            device=device,
            config=CONFIG,
        )

    model = load_best_checkpoint(subject_id, device,
                                 checkpoint_dir=CONFIG['checkpoint_dir'])

    metrics = evaluate_subject(
        subject_id=subject_id,
        model=model,
        test_loader=test_loader,
        device=device,
        results_path=CONFIG['results_path'],
    )
    return metrics


# -- CLI -----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='NeuMa within-subject buy-intent prediction pipeline'
    )
    p.add_argument(
        '--reprocess', action='store_true',
        help='Force redo preprocessing even if .npz files already exist',
    )
    p.add_argument(
        '--eval-only', action='store_true',
        help='Skip training; load existing checkpoints and evaluate',
    )
    p.add_argument(
        '--subject', type=str, default=None,
        metavar='SID',
        help='Run only one subject, e.g. --subject S01 (for debugging)',
    )
    p.add_argument(
        '--device', type=str, default=None,
        help='Device override: cuda | cpu (default: auto-detect)',
    )
    return p.parse_args()


# -- Entry point ---------------------------------------------------------------

def main() -> None:
    args = parse_args()
    t_start = time.time()

    set_seed(CONFIG['random_seed'])

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Create output directories
    for d in [CONFIG['processed_path'], CONFIG['results_path'],
              CONFIG['checkpoint_dir']]:
        os.makedirs(d, exist_ok=True)

    print(f"\n{'=' * 60}")
    print("  NeuMa Within-Subject Buy-Intent Prediction Pipeline")
    print(f"{'=' * 60}")
    print(f"  Device       : {device}")
    print(f"  Seed         : {CONFIG['random_seed']}")
    print(f"  Raw data     : {os.path.abspath(CONFIG['data_path'])}")
    print(f"  Processed    : {os.path.abspath(CONFIG['processed_path'])}")
    print(f"  Checkpoints  : {os.path.abspath(CONFIG['checkpoint_dir'])}")
    print(f"  Results      : {os.path.abspath(CONFIG['results_path'])}")

    # -- Determine subject list -------------------------------------------------
    if args.subject:
        if args.subject not in CONFIG['subjects']:
            print(f"[main] ERROR: '{args.subject}' is not in CONFIG['subjects']: "
                  f"{CONFIG['subjects']}")
            sys.exit(1)
        subjects = [args.subject]
    else:
        subjects = CONFIG['subjects']

    print(f"  Subjects     : {subjects}")

    # -- Stage 1: Data check ----------------------------------------------------
    if not args.eval_only:
        data_ok = check_raw_data(CONFIG['data_path'])
        if not data_ok:
            sys.exit(1)

        # -- Stage 2: Preprocess ------------------------------------------------
        stage_preprocess(reprocess=args.reprocess)
    else:
        print("\n[main] --eval-only: skipping preprocessing and training.")
        _check_processed(subjects)

    # -- Stage 3: Per-subject train + eval -------------------------------------
    all_results = []
    for sid in subjects:
        metrics = run_subject(sid, device, eval_only=args.eval_only)
        all_results.append(metrics)

    # -- Stage 4: Aggregate evaluation -----------------------------------------
    if len(all_results) > 1:
        print(f"\n{'=' * 60}")
        print("STAGE 4 -- AGGREGATE EVALUATION")
        print(f"{'=' * 60}")
        from evaluate import evaluate_all
        evaluate_all(all_results, results_path=CONFIG['results_path'])

    # -- Done ------------------------------------------------------------------
    elapsed = time.time() - t_start
    m, s    = divmod(int(elapsed), 60)
    print(f"\n[main] Total runtime: {m}m {s}s")
    print("[main] Pipeline complete.\n")


if __name__ == '__main__':
    main()
