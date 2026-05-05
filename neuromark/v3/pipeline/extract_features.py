"""
extract_features.py -- Band-power feature extraction utilities for NeuroMktNet v3.

Functions
---------
extract_band_powers(eeg, sfreq=300) -> np.ndarray
    Computes Welch PSD per channel and returns handcrafted band-power
    features + asymmetry features for the 19-channel epoch.
"""
from typing import Tuple
import numpy as np


def extract_band_powers(eeg: np.ndarray, sfreq: int = 300) -> np.ndarray:
    """(19, 300) -> (86,) band power features + asymmetry/ratio features

    Bands: delta(1-4), theta(4-8), alpha(8-13), beta(13-30)
    Uses Welch PSD (scipy.signal.welch) with nperseg=128 (as in the plan).
    Returns 76 per-channel log-powers + 5 asymmetry features + 5 frontal
    relative alpha values = 86 total.
    """
    from scipy.signal import welch

    # Validate input shape
    if eeg.ndim != 2:
        raise ValueError("eeg must be (n_ch, n_times)")

    bands = {
        'delta': (1.0, 4.0),
        'theta': (4.0, 8.0),
        'alpha': (8.0, 13.0),
        'beta':  (13.0, 30.0),
    }

    # freqs: (F,), psd: (n_ch, F)
    freqs, psd = welch(eeg, fs=sfreq, nperseg=128, axis=-1)

    band_feats = []
    band_powers = {}
    eps = 1e-8
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs < hi)
        # mean power within band per channel
        power = psd[:, mask].mean(axis=-1)
        # use log1p to stabilise and avoid log(0)
        logp = np.log1p(power + eps)
        band_feats.append(logp)
        band_powers[name] = logp

    feats = np.concatenate(band_feats, axis=0)  # (76,)

    # Channel ordering expected: Fp1=0, Fp2=1, Fz=2, F3=3, F4=4, ...
    # Asymmetry features (use log-powers already computed)
    alpha_asym = band_powers['alpha'][4] - band_powers['alpha'][3]  # F4-F3
    fp_asym    = band_powers['alpha'][1] - band_powers['alpha'][0]  # Fp2-Fp1
    fz_theta   = band_powers['theta'][2]                             # Fz theta
    beta_asym  = band_powers['beta'][4]  - band_powers['beta'][3]    # F4-F3 beta
    at_ratio   = band_powers['alpha'][2] - band_powers['theta'][2]   # Fz alpha-theta

    asym_feats = np.array([alpha_asym, fp_asym, fz_theta, beta_asym, at_ratio])

    # Relative alpha power for frontal channels Fp1, Fp2, Fz, F3, F4
    total_power = band_powers['delta'] + band_powers['theta'] + band_powers['alpha'] + band_powers['beta']
    rel_alpha = band_powers['alpha'] / (total_power + eps)
    frontal_idx = [0, 1, 2, 3, 4]
    rel_alpha_frontal = rel_alpha[frontal_idx]

    out = np.concatenate([feats, asym_feats, rel_alpha_frontal], axis=0)
    # Sanity: 76 + 5 + 5 = 86
    assert out.shape[0] == 86
    return out
