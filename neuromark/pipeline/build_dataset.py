"""
build_dataset.py -- Orchestrate the full preprocessing pipeline for one subject.

Usage (called from preprocess.py CLI):
    process_subject('S01', raw_dir='../22109696', out_dir='data/processed')

Output .npz per subject:
    eeg         : (N, 19, 300)  z-scored, bandpass-filtered EEG epochs
    et          : (N, 6, 120)   normalised eye-tracking epochs
    profile     : (N, 19)       consumer-psychology feature vector (broadcast)
    labels      : (N,)          binary buy/no-buy
    familiarity : (N,)          product familiarity (0–4; -1 = unknown)
    keys        : (N,)          product key strings
"""

import os
import numpy as np

from pipeline.load_xdf       import load_streams
from pipeline.preprocess_eeg import preprocess_eeg, get_channel_names_from_xdf
from pipeline.preprocess_et  import preprocess_et
from pipeline.parse_xlsx     import parse_subject
from pipeline.epoch_builder  import build_epochs


def process_subject(
    subject_id: str,
    raw_dir: str,
    out_dir: str,
    coding_path: str | None = None,
    overwrite: bool = False,
) -> dict:
    """
    Run the full pipeline for one subject and save a .npz file.

    Parameters
    ----------
    subject_id  : e.g. 'S01'
    raw_dir     : directory containing SXX.xdf and SXX.xlsx files
    out_dir     : directory to write SXX.npz
    coding_path : path to Questionnaire_Coding.xlsx (auto-detected if None)
    overwrite   : re-process even if output already exists

    Returns
    -------
    dict with epoch counts and class balance info
    """
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, f"{subject_id}.npz")
    if os.path.exists(out_path) and not overwrite:
        print(f"  [{subject_id}] Already processed, skipping (use --overwrite to force)")
        data = np.load(out_path, allow_pickle=True)
        return _summary(subject_id, data['labels'])

    xdf_path  = os.path.join(raw_dir, f"{subject_id}.xdf")
    xlsx_path = os.path.join(raw_dir, f"{subject_id}.xlsx")

    if coding_path is None:
        coding_path = os.path.join(raw_dir, 'Questionnaire_Coding.xlsx')

    if not os.path.exists(xdf_path):
        raise FileNotFoundError(f"XDF file not found: {xdf_path}")
    if not os.path.exists(xlsx_path):
        raise FileNotFoundError(f"XLSX file not found: {xlsx_path}")

    print(f"  [{subject_id}] Loading XDF streams...")
    streams = load_streams(xdf_path)

    print(f"  [{subject_id}] Preprocessing EEG...")
    eeg_clean = preprocess_eeg(streams['eeg'], streams['sfreq_eeg'])

    print(f"  [{subject_id}] Preprocessing eye-tracking...")
    et_raw   = streams['et'].copy()   # keep raw gaze coords for bounding-box test
    et_clean = preprocess_et(streams['et'], streams['sfreq_et'])

    print(f"  [{subject_id}] Parsing questionnaire and labels...")
    subject_data = parse_subject(xlsx_path, coding_path)

    print(f"  [{subject_id}] Extracting epochs (gaze-based segmentation)...")
    epochs = build_epochs(
        eeg_clean        = eeg_clean,
        et_clean         = et_clean,
        et_raw           = et_raw,
        page_markers     = streams['page_markers'],
        click_ts         = streams['click_ts'],
        mouse_pos        = streams['mouse_pos'],
        mouse_pos_ts     = streams['mouse_pos_ts'],
        eeg_ts           = streams['eeg_ts'],
        et_ts            = streams['et_ts'],
        buy_labels_xlsx  = subject_data['buy_labels'],
    )

    N = len(epochs['labels'])
    profile_broadcast = np.tile(subject_data['profile'], (N, 1))   # (N, 19)

    familiarity_arr = np.array(
        [subject_data['familiarity'].get(k, -1) for k in epochs['keys']],
        dtype=np.int8,
    )

    np.savez_compressed(
        out_path,
        eeg         = epochs['eeg'],           # (N, 19, 300)
        et          = epochs['et'],             # (N, 6, 120)
        profile     = profile_broadcast,        # (N, 19)
        labels      = epochs['labels'],         # (N,)
        familiarity = familiarity_arr,          # (N,)
        keys        = np.array(epochs['keys']),
    )

    n_buy = int(epochs['labels'].sum())
    print(
        f"  [{subject_id}] Saved {N} epochs "
        f"({n_buy} buy / {N - n_buy} no-buy, "
        f"{epochs['rejected']} rejected) -> {out_path}"
    )

    return _summary(subject_id, epochs['labels'])


def _summary(subject_id: str, labels: np.ndarray) -> dict:
    N     = len(labels)
    n_buy = int(labels.sum())
    return {
        'subject':   subject_id,
        'n_epochs':  N,
        'n_buy':     n_buy,
        'n_no_buy':  N - n_buy,
        'buy_rate':  round(n_buy / max(N, 1), 3),
    }
