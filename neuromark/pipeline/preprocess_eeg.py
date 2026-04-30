"""
preprocess_eeg.py -- Bandpass filter and z-score normalise raw EEG data.

Uses MNE for filtering (identical to the MATLAB pipeline described in the
dataset documentation: Butterworth 3rd-order, 0.5–45 Hz).
"""

import numpy as np
import mne
from mne.filter import filter_data

from config import CONFIG

# DSI-24 channel name aliases used in different firmware versions
_CHANNEL_ALIASES = {
    'T3': 'T7', 'T4': 'T8',
    'T5': 'P7', 'T6': 'P8',
}

_TARGET_CHANNELS = CONFIG['eeg_channels']   # 19 channels in 10-20 system


def preprocess_eeg(
    raw: np.ndarray,
    sfreq: float,
    channel_names: list[str] | None = None,
) -> np.ndarray:
    """
    Parameters
    ----------
    raw           : (n_ch, n_samples)  raw EEG from XDF
    sfreq         : sampling rate (expected 300 Hz)
    channel_names : list of channel name strings matching raw rows;
                    if None, assume DSI-24 default ordering

    Returns
    -------
    clean : (19, n_samples)  bandpass-filtered, z-scored EEG
    """
    n_ch, n_samples = raw.shape

    # Normalise channel names
    if channel_names is None:
        channel_names = _default_dsi24_channels(n_ch)
    channel_names = [_CHANNEL_ALIASES.get(c, c) for c in channel_names]

    # Select the 19 target channels
    ch_idx = []
    for target in _TARGET_CHANNELS:
        if target in channel_names:
            ch_idx.append(channel_names.index(target))
        else:
            raise ValueError(
                f"Channel '{target}' not found in stream. "
                f"Available: {channel_names}"
            )
    eeg = raw[ch_idx, :]   # (19, n_samples)

    # Bandpass filter 0.5–45 Hz (MNE uses FIR by default but we mirror the
    # Butterworth IIR used in the original MATLAB pipeline via method='iir')
    eeg = filter_data(
        eeg.astype(np.float64),
        sfreq=sfreq,
        l_freq=CONFIG['eeg_bp_low'],
        h_freq=CONFIG['eeg_bp_high'],
        method='iir',
        iir_params={'order': 3, 'ftype': 'butter'},
        verbose=False,
    ).astype(np.float32)

    # Z-score per channel (over the entire recording)
    mu  = eeg.mean(axis=1, keepdims=True)
    std = eeg.std(axis=1,  keepdims=True) + 1e-8
    eeg = (eeg - mu) / std

    return eeg   # (19, n_samples)


def _default_dsi24_channels(n_ch: int) -> list[str]:
    """
    DSI-24 default channel order (21 EEG + 2 reference, occasionally 24).
    """
    dsi24 = [
        'P3', 'C3', 'F3', 'Fz', 'F4', 'C4', 'P4',
        'Cz', 'Pz', 'Fp1', 'Fp2', 'T7', 'P7', 'O1',
        'O2', 'P8', 'T8', 'F7', 'F8', 'P7', 'P8',
        'A1', 'A2',
    ]
    return dsi24[:n_ch]


def get_channel_names_from_xdf(eeg_stream: dict) -> list[str]:
    """Extract channel labels from an XDF stream info dict."""
    try:
        channels = eeg_stream['info']['desc'][0]['channels'][0]['channel']
        return [ch['label'][0] for ch in channels]
    except (KeyError, IndexError, TypeError):
        return None
