"""
preprocess.py -- Extract EEG, ET, and Profile features from NeuMa .mat files.

For each subject, for each of 144 products (6 pages x 24 products):
  1. EEG epoch  : first valid EEG_segment, extract CONFIG['eeg_n_times'] samples,
                  z-score per channel, zero-pad if segment is shorter.
  2. ET epoch   : first valid ET_segment,  extract CONFIG['et_n_times']  samples,
                  normalize per channel,   zero-pad if shorter.
  3. Profile    : 19 numeric consumer-psychology features (same for all trials
                  of that subject).
  4. Label      : ProductInfo.Bought  (0=NoBuy, 1=Buy)

Saves one .npz per subject to processed_path/:
    S01.npz -> arrays: eeg (N,19,300), et (N,6,120), profile (N,19), labels (N,)
"""

import os
import numpy as np
import scipy.io as sio

from config import CONFIG


# ---------------------------------------------------------------------------
# Profile encoding helpers
# ---------------------------------------------------------------------------

_VISITS_MAP = {
    '<1 time': 0, '1-2 times': 1, '3-4 times': 2,
    '5-6 times': 3, 'daily': 4,
}
_DURATION_MAP = {
    '<15 minutes': 1, '15-30 minutes': 2,
    '30-60 minutes': 3, '>60 minutes': 4,
}
_YESNO_MAP = {'yes': 1, 'no': 0}


def _encode_profile(prof: dict) -> np.ndarray:
    """
    Convert the Profile dict into a 19-dim float32 vector.
    Categorical fields are ordinal-encoded; everything else is kept numeric.
    """
    vec = [
        _VISITS_MAP.get(str(prof.get('WeeklySupermarketVisits', '')), 1),
        _DURATION_MAP.get(str(prof.get('SupermarketVisitDuration', '')), 2),
        float(prof.get('PriceImpact',          4)),
        float(prof.get('BrandImpact',          4)),
        float(prof.get('DiscountImpact',       4)),
        float(prof.get('AdvertisementImpact',  4)),
        float(prof.get('SuggestionImpact',     4)),
        _YESNO_MAP.get(str(prof.get('ShoppingList', 'no')), 0),
        float(prof.get('VerbalVisual',          3)),
        float(prof.get('Spontaneous',           3)),
        float(prof.get('VarietySeeker',         3)),
        float(prof.get('UtilitarianMotivation', 3)),
        float(prof.get('HedonicMotivation',     3)),
        float(prof.get('Extraversion',          3)),
        float(prof.get('Neuroticism',           3)),
        float(prof.get('Agreeableness',         3)),
        float(prof.get('Openness',              3)),
        float(prof.get('Conscientiousness',     3)),
        float(prof.get('BargainHunter',         3)),
    ]
    return np.array(vec, dtype=np.float32)


# ---------------------------------------------------------------------------
# Epoch extraction
# ---------------------------------------------------------------------------

def _extract_epoch(signal: np.ndarray, segments: np.ndarray,
                   n_times: int) -> np.ndarray | None:
    """
    Extract the first valid segment >= 10 samples from signal.
    Returns a (n_ch, n_times) array (zero-padded if segment is shorter).
    Returns None if no valid segment exists.

    signal   : (n_ch, N_total)
    segments : (K, 2) or (2,) or (0,)  MATLAB 1-based start/end indices
    n_times  : desired epoch length in samples
    """
    if segments is None or segments.size == 0:
        return None

    # Normalise to 2D: shape (K, 2)
    segs = segments
    if segs.ndim == 1:
        if segs.size == 2:
            segs = segs.reshape(1, 2)   # single segment stored as 1D
        else:
            return None

    n_ch = signal.shape[0]
    for seg in segs:
        start = int(seg[0]) - 1   # MATLAB 1-based -> 0-based
        end   = int(seg[1]) - 1
        length = end - start
        if length < 10:
            continue
        start = max(start, 0)
        chunk = signal[:, start:start + n_times]         # (n_ch, min(n_times, length))
        if chunk.shape[1] < n_times:
            pad   = np.zeros((n_ch, n_times - chunk.shape[1]), dtype=np.float32)
            chunk = np.concatenate([chunk, pad], axis=1)
        return chunk.astype(np.float32)
    return None


def _zscore(arr: np.ndarray) -> np.ndarray:
    """Z-score each channel independently. arr: (n_ch, T)"""
    mu  = arr.mean(axis=1, keepdims=True)
    std = arr.std(axis=1, keepdims=True) + 1e-8
    return (arr - mu) / std


def _normalise_et(arr: np.ndarray) -> np.ndarray:
    """
    Normalise ET channels:
      - gaze x/y (channels 0,1,3,4): divide by max abs to put in [-1,1]
      - pupil (channels 2,5): z-score
    """
    out = arr.copy()
    for ch in [0, 1, 3, 4]:   # x and y channels
        mx = np.abs(out[ch]).max()
        if mx > 0:
            out[ch] /= mx
    for ch in [2, 5]:          # pupil channels
        mu  = out[ch].mean()
        std = out[ch].std() + 1e-8
        out[ch] = (out[ch] - mu) / std
    return out


# ---------------------------------------------------------------------------
# Per-subject processing
# ---------------------------------------------------------------------------

def process_subject(mat_path: str) -> dict | None:
    """
    Load one subject's .mat file and extract multimodal epochs for all products.

    Returns dict with keys:
        eeg     : (N, 19, 300) float32
        et      : (N,  6, 120) float32
        profile : (N, 19)      float32   (same row for all N trials)
        labels  : (N,)         int32
    or None on failure.
    """
    try:
        mat  = sio.loadmat(mat_path, simplify_cells=True)
    except Exception as e:
        print(f"  [preprocess] Failed to load {mat_path}: {e}")
        return None

    sid  = os.path.splitext(os.path.basename(mat_path))[0]   # 'S01'
    subj = mat.get(sid)
    if subj is None:
        print(f"  [preprocess] Key '{sid}' not found in {mat_path}")
        return None

    eeg_signal = subj['EEG_clean']['Data']   # (19, N_total)
    et_signal  = subj['ET_clean']['Data']    # (6,  N_total_et)
    profile_v  = _encode_profile(subj.get('Profile', {}))

    eeg_n  = CONFIG['eeg_n_times']
    et_n   = CONFIG['et_n_times']

    eeg_list, et_list, prof_list, lbl_list = [], [], [], []
    skipped = 0

    for pg_name in [f'Page{i}' for i in range(1, 7)]:
        page = subj.get(pg_name, {})
        for pk in sorted(page.keys()):
            prod = page[pk]
            if not isinstance(prod, dict):
                continue
            info = prod.get('ProductInfo', {})
            label = int(info.get('Bought', 0))

            eeg_segs = prod.get('EEG_segments')
            et_segs  = prod.get('ET_segments')
            if eeg_segs is None or et_segs is None:
                skipped += 1
                continue

            eeg_ep = _extract_epoch(eeg_signal, eeg_segs, eeg_n)
            et_ep  = _extract_epoch(et_signal,  et_segs,  et_n)

            if eeg_ep is None or et_ep is None:
                skipped += 1
                continue

            eeg_ep = _zscore(eeg_ep)
            et_ep  = _normalise_et(et_ep)

            eeg_list.append(eeg_ep)
            et_list.append(et_ep)
            prof_list.append(profile_v)
            lbl_list.append(label)

    if len(lbl_list) == 0:
        print(f"  [preprocess] No valid trials for {sid}")
        return None

    n_buy   = sum(lbl_list)
    n_nobuy = len(lbl_list) - n_buy
    if skipped:
        print(f"  {sid}: {len(lbl_list)} trials "
              f"(Buy={n_buy}, NoBuy={n_nobuy}), skipped {skipped}")
    else:
        print(f"  {sid}: {len(lbl_list)} trials (Buy={n_buy}, NoBuy={n_nobuy})")

    return {
        'eeg':     np.stack(eeg_list,  axis=0),   # (N, 19, 300)
        'et':      np.stack(et_list,   axis=0),   # (N,  6, 120)
        'profile': np.stack(prof_list, axis=0),   # (N, 19)
        'labels':  np.array(lbl_list,  dtype=np.int32),
    }


# ---------------------------------------------------------------------------
# Preprocess all subjects
# ---------------------------------------------------------------------------

def preprocess_all(data_path=None, processed_path=None, overwrite=False):
    data_path      = data_path      or CONFIG['data_path']
    processed_path = processed_path or CONFIG['processed_path']
    os.makedirs(processed_path, exist_ok=True)

    for sid in CONFIG['subjects']:
        out_path = os.path.join(processed_path, f"{sid}.npz")
        if os.path.exists(out_path) and not overwrite:
            print(f"  {sid}: already processed, skipping.")
            continue

        mat_path = os.path.join(data_path, f"{sid}.mat")
        if not os.path.exists(mat_path):
            print(f"  {sid}: .mat not found at {mat_path}, skipping.")
            continue

        result = process_subject(mat_path)
        if result is None:
            continue

        np.savez_compressed(out_path, **result)
        print(f"  Saved -> {out_path}")

    print("[preprocess] Done.")


if __name__ == '__main__':
    preprocess_all(overwrite=True)
