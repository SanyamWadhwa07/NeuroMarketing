"""
preprocess_et.py -- Clean and normalise Tobii Pro Fusion eye-tracking data.

Extracts 6 channels: left/right gaze X, left/right gaze Y,
left/right pupil diameter.  Missing values (blinks, out-of-screen gaze)
are recovered via linear interpolation.
"""

import numpy as np


# Maximum fraction of NaN allowed before the epoch is considered unusable
_MAX_NAN_RATIO = 0.5

# Tobii Pro Fusion column layout (varies by SDK version; try both orderings)
# Primary layout: [lx, ly, rx, ry, lp, rp, ...]
_GAZE_LAYOUTS = [
    # (lx_idx, ly_idx, rx_idx, ry_idx, lp_idx, rp_idx)
    (0, 1, 2, 3, 4, 5),   # most common Tobii LSL outlet
    (0, 1, 4, 5, 2, 3),   # alternate
]


def preprocess_et(
    raw: np.ndarray,
    sfreq: float,
) -> np.ndarray:
    """
    Parameters
    ----------
    raw   : (n_ch, n_samples)  raw eye-tracking from XDF (Tobii)
    sfreq : sampling rate (expected 120 Hz)

    Returns
    -------
    clean : (6, n_samples)  normalised eye-tracking array
    """
    n_ch = raw.shape[0]

    if n_ch >= 6:
        lx_i, ly_i, rx_i, ry_i, lp_i, rp_i = _GAZE_LAYOUTS[0]
    else:
        raise ValueError(f"ET stream has only {n_ch} channels, expected ≥6")

    et = raw[[lx_i, ly_i, rx_i, ry_i, lp_i, rp_i], :].astype(np.float32)

    # Replace Tobii invalid-gaze sentinel values (0.0 for gaze, <0 for pupil)
    # Gaze coordinates are in [0,1] for on-screen; 0.0 often means blink
    et[:4][et[:4] == 0.0] = np.nan   # gaze channels
    et[4:][et[4:] <= 0.0] = np.nan   # pupil channels

    # Linear interpolation over NaN gaps
    for ch in range(6):
        et[ch] = _interpolate(et[ch])

    # Min-max normalise each channel to [0, 1] over the full recording
    for ch in range(6):
        lo = np.nanmin(et[ch])
        hi = np.nanmax(et[ch])
        if hi > lo:
            et[ch] = (et[ch] - lo) / (hi - lo)
        else:
            et[ch] = 0.0

    return et   # (6, n_samples)


def _interpolate(arr: np.ndarray) -> np.ndarray:
    """Linear interpolation over NaN values in a 1D array."""
    nans = np.isnan(arr)
    if not nans.any():
        return arr
    idx   = np.arange(len(arr))
    valid = ~nans
    if valid.sum() < 2:
        arr[nans] = 0.0
        return arr
    arr[nans] = np.interp(idx[nans], idx[valid], arr[valid])
    return arr
