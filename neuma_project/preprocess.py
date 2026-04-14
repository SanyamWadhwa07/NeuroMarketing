"""
preprocess.py -- NeuMa data loading, epoching, and feature extraction.

NeuMa .mat structure (nested, non-obvious):
  mat['S01']              -> mat_struct (subject container)
    .EEG_clean.Data       -> ndarray (19, n_samples)   raw EEG at 300 Hz
    .EEG_clean.Fs         -> int     300
    .EEG_clean.chans      -> ndarray (19,) channel names
    .Page1 ... .Page6       -> mat_struct (one per brochure page)
      .Product1 ... .Product24 -> mat_struct (one per product)
        .ProductInfo.Bought  -> int  1=Buy  0=NoBuy  (the label!)
        .EEG_segments        -> ndarray (n_views, 2)  [start, end] sample pairs

  144 products total per subject (6 pages x 24 products).
  Each product has 1--N viewing segments recorded during free browsing.
  We use the first segment's start sample as the epoch onset and take
  600 samples (2 s) from there.
"""

import os
import glob
import warnings
import numpy as np
import scipy.io as sio
from scipy.signal import welch
from tqdm import tqdm

from config import CONFIG

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ===============================================================================
# 1. detect_mat_keys
# ===============================================================================

def detect_mat_keys(mat_data: dict) -> dict:
    """
    Explore a loaded .mat file and identify where EEG, events, and labels live.

    NeuMa stores everything under one top-level key (the subject ID, e.g. 'S01')
    which maps to a nested mat_struct.  This function prints every level it
    explores so the user can verify the structure is correctly understood.

    Parameters
    ----------
    mat_data : dict returned by scipy.io.loadmat(squeeze_me=True, struct_as_record=False)

    Returns
    -------
    info : dict with keys:
        'subj_key'    -- top-level mat key that holds the subject struct
        'subj_struct' -- the mat_struct object itself
        'eeg_path'    -- human-readable path to the EEG data array
        'events_path' -- human-readable path to epoch onset indices
        'labels_path' -- human-readable path to buy/nobuy labels
        'page_fields' -- list of brochure-page field names found
    """
    user_keys = [k for k in mat_data.keys() if not k.startswith('__')]
    print(f"    Top-level keys in .mat file: {user_keys}")

    info = {
        'subj_key':    None,
        'subj_struct': None,
        'eeg_path':    None,
        'events_path': None,
        'labels_path': None,
        'page_fields': [],
    }

    # -- Try NeuMa nested format (one key = subject ID) ---------------------
    subj_struct = None
    subj_key    = None

    for key in user_keys:
        val = mat_data[key]
        if hasattr(val, '_fieldnames'):
            subj_struct = val
            subj_key    = key
            break

    if subj_struct is not None:
        fields = subj_struct._fieldnames
        print(f"    Nested struct under '{subj_key}' -- fields: {fields}")
        info['subj_key']    = subj_key
        info['subj_struct'] = subj_struct

        # EEG
        if 'EEG_clean' in fields:
            eeg_clean = subj_struct.EEG_clean
            data_shape = np.array(eeg_clean.Data).shape
            chan_names = _extract_chan_names(eeg_clean.chans)
            print(f"    EEG_clean.Data shape: {data_shape}  Fs={eeg_clean.Fs}")
            print(f"    EEG_clean.chans: {chan_names}")
            info['eeg_path'] = f"{subj_key}.EEG_clean.Data"
        else:
            # Fallback: look for any field whose name contains 'EEG'
            eeg_fields = [f for f in fields if 'eeg' in f.lower()]
            if eeg_fields:
                print(f"    EEG field candidates: {eeg_fields}")
                info['eeg_path'] = f"{subj_key}.{eeg_fields[0]}"
            else:
                print("    [WARN] No EEG field found in struct!")

        # Brochure pages -> products -> labels
        page_fields = sorted([f for f in fields if f.lower().startswith('page')])
        if page_fields:
            info['page_fields'] = page_fields
            print(f"    Found {len(page_fields)} brochure page(s): {page_fields}")

            # Peek at first page / first product to confirm structure
            first_page  = getattr(subj_struct, page_fields[0])
            prod_fields = first_page._fieldnames
            first_prod  = getattr(first_page, prod_fields[0])

            print(f"    Sample product fields: {first_prod._fieldnames}")

            bought = getattr(first_prod.ProductInfo, 'Bought', '???')
            segs   = np.array(first_prod.EEG_segments)
            print(f"    ProductInfo.Bought (label): {bought}")
            print(f"    EEG_segments shape: {segs.shape}  "
                  f"(first onset sample: {segs.ravel()[0]})")

            info['events_path'] = "PageN.ProductM.EEG_segments[0,0]"
            info['labels_path'] = "PageN.ProductM.ProductInfo.Bought"
        else:
            print("    [WARN] No Page* fields found -- cannot extract trial epochs!")

        return info

    # -- Fallback: flat key-value format -------------------------------------
    print("    Struct not found; trying flat key search ...")
    eeg_candidates   = ['EEG', 'eeg', 'data', 'eegdata', 'EEGdata']
    evt_candidates   = ['events', 'Events', 'onset', 'timestamps', 'event']
    label_candidates = ['buy_labels', 'labels', 'Bought', 'buyLabels', 'label']

    def _find(candidates):
        for c in candidates:
            if c in user_keys:
                return c
        return None

    eeg_key = _find(eeg_candidates)
    evt_key = _find(evt_candidates)
    lbl_key = _find(label_candidates)
    print(f"    Flat keys found -> eeg={eeg_key}, events={evt_key}, labels={lbl_key}")

    info['eeg_path']    = eeg_key
    info['events_path'] = evt_key
    info['labels_path'] = lbl_key
    return info


# ===============================================================================
# 2. load_subject
# ===============================================================================

def _extract_chan_names(chans_array) -> list:
    """
    Extract plain string channel names from the EEG_clean.chans field.

    NeuMa stores chans as an array of EEGLAB-style mat_structs, each with a
    'labels' field holding the channel name string.  This handles that format
    as well as the simple case where chans is already an array of strings.
    """
    names = []
    for ch in chans_array:
        if hasattr(ch, 'labels'):
            names.append(str(ch.labels))       # EEGLAB struct -> extract name
        elif isinstance(ch, (str, np.str_)):
            names.append(str(ch))
        else:
            names.append('')
    return names


def _reorder_channels(eeg_raw: np.ndarray, found_chans: list) -> np.ndarray:
    """
    Reorder rows of eeg_raw so they match CONFIG['channels'].
    Missing channels are zero-padded; extra channels are dropped.

    Handles the old vs. new 10-20 system naming convention:
      Old (in NeuMa files)  ->  New (in CONFIG)
      T3  ->  T7
      T4  ->  T8
      T5  ->  P7
      T6  ->  P8
    Both directions are supported so neither naming causes a mismatch.
    """
    # Map OLD 10-20 names -> NEW 10-20 names (one direction only).
    # NeuMa files were recorded with older EEGLAB channel labels;
    # CONFIG uses the modern standard.  We normalise everything to
    # new-standard before comparing, so both sides match.
    _OLD_TO_NEW = {'t3': 't7', 't4': 't8', 't5': 'p7', 't6': 'p8'}

    def _normalise(name: str) -> str:
        """Lower-case and map old 10-20 labels to new-standard."""
        n = name.lower()
        return _OLD_TO_NEW.get(n, n)

    target      = CONFIG['channels']
    target_norm = [_normalise(c) for c in target]
    found_norm  = [_normalise(c) for c in found_chans]

    out     = np.zeros((len(target), eeg_raw.shape[1]), dtype=eeg_raw.dtype)
    matched = 0
    for i, tn in enumerate(target_norm):
        if tn in found_norm:
            out[i]  = eeg_raw[found_norm.index(tn)]
            matched += 1
    if matched < len(target):
        missing = [t for t, tn in zip(target, target_norm) if tn not in found_norm]
        print(f"    [WARN] {len(target) - matched} channels not found "
              f"and will be zero-padded: {missing}")
    return out


def load_subject(mat_path: str) -> dict | None:
    """
    Load one NeuMa subject .mat file and return a dict with:
        eeg    : (19, n_samples)  float64  continuous EEG
        events : (144,)           int      sample index of first viewing onset
        labels : (144,)           int      1=Buy  0=NoBuy
        subject_id : str

    Returns None on unrecoverable failure.
    """
    subject_id = os.path.splitext(os.path.basename(mat_path))[0]
    print(f"\n  Loading {subject_id} from {mat_path}")

    # -- Load file ------------------------------------------------------------
    try:
        mat = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    except Exception:
        try:
            import h5py
            # MATLAB v7.3 (HDF5) format
            mat = {}
            with h5py.File(mat_path, 'r') as f:
                for k in f.keys():
                    mat[k] = np.array(f[k])
        except Exception as e:
            print(f"    [ERROR] Cannot load file: {e}")
            return None

    info = detect_mat_keys(mat)

    # -- Extract EEG ----------------------------------------------------------
    subj_struct = info.get('subj_struct')
    if subj_struct is None:
        print(f"    [ERROR] Could not locate subject struct in {mat_path}")
        return None

    eeg_clean   = subj_struct.EEG_clean
    eeg_raw     = np.array(eeg_clean.Data, dtype=np.float64)
    found_chans = _extract_chan_names(eeg_clean.chans)

    # Ensure shape (n_ch, n_times)
    if eeg_raw.ndim == 1:
        eeg_raw = eeg_raw.reshape(1, -1)
    if eeg_raw.shape[0] > eeg_raw.shape[1]:
        eeg_raw = eeg_raw.T

    eeg = _reorder_channels(eeg_raw, found_chans)   # (19, n_samples)

    # -- Extract product onsets + labels --------------------------------------
    events = []
    labels = []

    page_fields = info.get('page_fields', [])
    if not page_fields:
        print(f"    [ERROR] No page fields found for {subject_id}")
        return None

    for page_name in page_fields:
        page = getattr(subj_struct, page_name)
        for prod_name in page._fieldnames:
            prod  = getattr(page, prod_name)
            label = int(getattr(prod.ProductInfo, 'Bought', 0))

            segs = np.array(prod.EEG_segments)
            if segs.ndim == 1:
                segs = segs.reshape(-1, 2) if segs.size >= 2 else np.empty((0, 2))

            # Skip products with no recorded viewing segments
            if segs.size == 0 or segs.shape[0] == 0:
                continue

            # Epoch onset = start of the first viewing segment.
            # This anchors the 2-second window at the moment the subject
            # first looked at this product -- the most stimulus-locked signal.
            onset = int(segs[0, 0])
            events.append(onset)
            labels.append(label)

    events = np.array(events, dtype=int)
    labels = np.array(labels, dtype=int)

    n_buy   = (labels == 1).sum()
    n_nobuy = (labels == 0).sum()
    print(f"    {subject_id}: EEG {eeg.shape} | "
          f"Trials={len(labels)} (Buy={n_buy}, NoBuy={n_nobuy})")

    return {
        'eeg':        eeg,
        'events':     events,
        'labels':     labels,
        'subject_id': subject_id,
    }


# ===============================================================================
# 3. epoch_subject
# ===============================================================================

def _zscore(x: np.ndarray) -> np.ndarray:
    """Z-score each channel (row) independently; handles flat channels."""
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    sd = np.where(sd == 0, 1.0, sd)
    return (x - mu) / sd


def epoch_subject(subject_data: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Slice 2-second EEG epochs from the continuous recording.

    Parameters
    ----------
    subject_data : dict returned by load_subject()

    Returns
    -------
    epochs : (n_valid, 19, 600)  float32   z-scored per channel
    labels : (n_valid,)           int32
    """
    eeg    = subject_data['eeg']        # (19, n_samples)
    events = subject_data['events']     # (n_products,)
    labels = subject_data['labels']     # (n_products,)
    n_times = CONFIG['n_times']         # 600

    epoch_list = []
    label_list = []
    skipped    = 0

    for onset, label in zip(events, labels):
        end = onset + n_times
        if onset < 0 or end > eeg.shape[1]:
            skipped += 1
            continue

        ep = eeg[:, onset:end].copy()   # (19, 600)
        ep = _zscore(ep)
        epoch_list.append(ep.astype(np.float32))
        label_list.append(int(label))

    if skipped:
        print(f"    [INFO] Skipped {skipped} out-of-bounds epochs")

    epochs = np.stack(epoch_list, axis=0)           # (N, 19, 600)
    labels_arr = np.array(label_list, dtype=np.int32)
    return epochs, labels_arr


# ===============================================================================
# 4. extract_features
# ===============================================================================

def _bandpower(epoch: np.ndarray, sfreq: float, fmin: float, fmax: float) -> np.ndarray:
    """
    Mean PSD in [fmin, fmax) Hz for each channel.

    epoch : (n_ch, n_times)
    Returns: (n_ch,) power values
    """
    nperseg = min(256, epoch.shape[-1])
    f, psd  = welch(epoch, fs=sfreq, nperseg=nperseg, axis=-1)
    mask    = (f >= fmin) & (f < fmax)
    if not mask.any():
        return np.zeros(epoch.shape[0])
    return psd[:, mask].mean(axis=-1)


def extract_features(epoch: np.ndarray) -> np.ndarray:
    """
    Compute a 77-dimensional feature vector from one EEG epoch.

    Features
    --------
    * Band powers across all 19 channels:
        theta (4--8 Hz), alpha (8--13 Hz), beta (13--30 Hz), gamma (30--45 Hz)
        = 4 x 19 = 76 features
    * Frontal Alpha Asymmetry (FAA):
        ln(F4_alpha) -- ln(F3_alpha)          1 feature
        (positive FAA -> approach motivation)

    Parameters
    ----------
    epoch : (19, 600)  z-scored EEG epoch

    Returns
    -------
    features : (77,) float32
    """
    sfreq = CONFIG['sfreq']
    bands = [
        (4,   8),   # theta
        (8,  13),   # alpha
        (13, 30),   # beta
        (30, 45),   # gamma
    ]

    bp_vectors = [_bandpower(epoch, sfreq, lo, hi) for lo, hi in bands]
    bp_all     = np.concatenate(bp_vectors)   # (76,)

    # Frontal Alpha Asymmetry
    f3_alpha = max(_bandpower(epoch[[CONFIG['f3_idx']], :], sfreq, 8, 13)[0], 1e-12)
    f4_alpha = max(_bandpower(epoch[[CONFIG['f4_idx']], :], sfreq, 8, 13)[0], 1e-12)
    faa      = np.array([np.log(f4_alpha) - np.log(f3_alpha)])

    return np.concatenate([bp_all, faa]).astype(np.float32)   # (77,)


# ===============================================================================
# 5. preprocess_all
# ===============================================================================

def preprocess_all(
    data_path:      str = None,
    processed_path: str = None,
    overwrite:      bool = False,
) -> dict:
    """
    Preprocess all subjects and save per-subject .npz files.

    Each .npz contains:
        epochs     : (N, 19, 600)   float32
        labels     : (N,)           int32
        features   : (N, 77)        float32   band-power + FAA baseline features
        subject_id : str

    Returns
    -------
    summary : dict mapping subject_id -> {total, buy, nobuy, buy_pct}
    """
    data_path      = data_path      or CONFIG['data_path']
    processed_path = processed_path or CONFIG['processed_path']
    os.makedirs(processed_path, exist_ok=True)

    subjects = CONFIG['subjects']
    summary  = {}

    print(f"\n[preprocess] Starting preprocessing for subjects: {subjects}")
    print(f"[preprocess] Raw dir:       {os.path.abspath(data_path)}")
    print(f"[preprocess] Processed dir: {os.path.abspath(processed_path)}")

    for sid in tqdm(subjects, desc="Subjects", unit="subj"):
        out_path = os.path.join(processed_path, f"{sid}.npz")
        if os.path.exists(out_path) and not overwrite:
            # Load existing to populate summary
            d = np.load(out_path)
            n_buy   = int((d['labels'] == 1).sum())
            n_nobuy = int((d['labels'] == 0).sum())
            total   = n_buy + n_nobuy
            summary[sid] = {
                'total':   total,
                'buy':     n_buy,
                'nobuy':   n_nobuy,
                'buy_pct': 100 * n_buy / total if total else 0,
            }
            print(f"  {sid}: already processed ({total} epochs), skipping.")
            continue

        # Find .mat file
        mat_path = os.path.join(data_path, f"{sid}.mat")
        if not os.path.exists(mat_path):
            # Try alternate capitalisation / paths
            candidates = glob.glob(os.path.join(data_path, f"*{sid}*.mat"))
            if candidates:
                mat_path = candidates[0]
            else:
                print(f"  [WARN] {sid}.mat not found in {data_path}, skipping.")
                continue

        # Load -> epoch -> features
        subject_data = load_subject(mat_path)
        if subject_data is None:
            continue

        epochs, labels = epoch_subject(subject_data)

        print(f"    Extracting features ...", end=' ', flush=True)
        features = np.stack(
            [extract_features(epochs[i]) for i in range(len(epochs))]
        )   # (N, 77)
        print("done.")

        np.savez_compressed(
            out_path,
            epochs=epochs,
            labels=labels,
            features=features,
            subject_id=sid,
        )

        n_buy   = int((labels == 1).sum())
        n_nobuy = int((labels == 0).sum())
        total   = len(labels)
        summary[sid] = {
            'total':   total,
            'buy':     n_buy,
            'nobuy':   n_nobuy,
            'buy_pct': 100 * n_buy / total if total else 0,
        }
        print(f"    Saved {out_path}")

    # -- Summary table ---------------------------------------------------------
    sep = "-" * 50
    print(f"\n{sep}")
    print(f"  {'Subject':<10} {'Total':>6} {'Buy':>6} {'NoBuy':>7} {'Buy%':>7}")
    print(sep)
    for sid, s in summary.items():
        print(f"  {sid:<10} {s['total']:>6} {s['buy']:>6} "
              f"{s['nobuy']:>7} {s['buy_pct']:>6.1f}%")
    print(sep)
    print("[preprocess] Done.\n")
    return summary
