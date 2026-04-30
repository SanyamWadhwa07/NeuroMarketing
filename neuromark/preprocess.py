"""
preprocess.py -- CLI: raw XDF + XLSX → processed .npz files.

Usage:
    # Process all 42 subjects
    python preprocess.py

    # Process one subject (smoke test)
    python preprocess.py --subject S01

    # Point to a different raw data directory
    python preprocess.py --raw-dir /path/to/22109696 --out-dir data/processed

    # Re-process even if .npz already exists
    python preprocess.py --overwrite
"""

import argparse
import os
import sys
import glob

# Ensure the project root is on the path regardless of where the script is run
sys.path.insert(0, os.path.dirname(__file__))

from config                   import CONFIG
from pipeline.build_dataset   import process_subject


def main():
    parser = argparse.ArgumentParser(description='NeuroMktNet preprocessing pipeline')
    parser.add_argument('--raw-dir',  default=CONFIG['raw_dir'],
                        help='Directory containing SXX.xdf and SXX.xlsx files')
    parser.add_argument('--out-dir',  default=CONFIG['processed_dir'],
                        help='Output directory for .npz files')
    parser.add_argument('--subject',  default=None,
                        help='Process a single subject (e.g. S01)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Re-process subjects whose .npz already exists')
    parser.add_argument('--coding-file', default=None,
                        help='Path to Questionnaire_Coding.xlsx (auto-detected if omitted)')
    args = parser.parse_args()

    raw_dir     = os.path.realpath(args.raw_dir)
    out_dir     = os.path.realpath(args.out_dir)
    coding_path = args.coding_file

    if not os.path.isdir(raw_dir):
        print(f"ERROR: Raw data directory not found: {raw_dir}")
        sys.exit(1)

    excluded = set(CONFIG['excluded_subjects'])

    if args.subject:
        subjects = [args.subject]
    else:
        # Auto-detect subjects from XDF files
        xdf_files = sorted(glob.glob(os.path.join(raw_dir, 'S*.xdf')))
        subjects  = [
            os.path.splitext(os.path.basename(f))[0]
            for f in xdf_files
            if os.path.splitext(os.path.basename(f))[0] not in excluded
        ]

    print(f"Raw data:  {raw_dir}")
    print(f"Output:    {out_dir}")
    print(f"Subjects:  {subjects}\n")

    summaries = []
    errors    = []

    for sid in subjects:
        try:
            summary = process_subject(
                subject_id  = sid,
                raw_dir     = raw_dir,
                out_dir     = out_dir,
                coding_path = coding_path,
                overwrite   = args.overwrite,
            )
            summaries.append(summary)
        except Exception as e:
            print(f"  [{sid}] ERROR: {e}")
            errors.append((sid, str(e)))

    print("\n-- Preprocessing summary ------------------------------------------")
    total_epochs = 0
    total_buy    = 0
    for s in summaries:
        print(f"  {s['subject']:6}  epochs={s['n_epochs']:4d}  "
              f"buy={s['n_buy']:3d}  no-buy={s['n_no_buy']:4d}  "
              f"buy_rate={s['buy_rate']:.1%}")
        total_epochs += s['n_epochs']
        total_buy    += s['n_buy']

    if summaries:
        print(f"\n  Total: {len(summaries)} subjects | "
              f"{total_epochs} epochs | "
              f"{total_buy} buy ({total_buy/max(total_epochs,1):.1%})")

    if errors:
        print(f"\n  {len(errors)} subject(s) failed:")
        for sid, err in errors:
            print(f"    {sid}: {err}")

    print("\nDone. Run 'python train.py' to start LOSO training.")


if __name__ == '__main__':
    main()
