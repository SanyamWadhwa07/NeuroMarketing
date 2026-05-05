"""
v3/features.py -- EEG feature extraction for NeuroMktNetV3.

Per-channel features:
  - 4-band log power (delta/theta/alpha/beta, Welch PSD capped at 30 Hz)
  - Frontal asymmetry indices (6 features, neuromarketing literature)
  - Hjorth mobility + complexity per channel (2 × n_ch)
  - Log-variance per channel (n_ch)
  - Skewness + kurtosis per channel (2 × n_ch)
  - DWT energy per decomposition level, db4 level-4 (5 × n_ch)

Total dims: 19ch → 272  |  5ch (frontal) → 76

References
----------
Usman et al. 2024 (Frontiers); Ohme et al. 2010; EEGNet Lawhern et al. 2018;
Hjorth 1970; Mallat 1989 (DWT)
"""

import numpy as np
from scipy.signal import welch
from scipy.stats  import skew, kurtosis as scipy_kurtosis
try:
    import pywt
    _PYWT_AVAILABLE = True
except ImportError:
    _PYWT_AVAILABLE = False

_BANDS = [
    ('delta', 1,  4),
    ('theta', 4,  8),
    ('alpha', 8,  13),
    ('beta',  13, 30),
]

# Indices in the 19-channel standard array (from config.py)
#   Fp1=0, Fp2=1, Fz=2, F3=3, F4=4, F7=5, F8=6, ...
_FP1, _FP2 = 0, 1
_FZ        = 2
_F3,  _F4  = 3, 4


def _hjorth(eeg: np.ndarray) -> np.ndarray:
    """Hjorth mobility and complexity per channel.

    Mobility  ≈ mean frequency (complementary to band powers)
    Complexity ≈ spectral bandwidth / irregularity

    eeg : (n_ch, n_times)
    Returns (2 * n_ch,) float32
    """
    dx   = np.diff(eeg,  axis=-1)   # (n_ch, T-1)
    d2x  = np.diff(dx,   axis=-1)   # (n_ch, T-2)

    var_x   = np.var(eeg, axis=-1) + 1e-10
    var_dx  = np.var(dx,  axis=-1) + 1e-10
    var_d2x = np.var(d2x, axis=-1) + 1e-10

    mob  = np.sqrt(var_dx  / var_x)              # (n_ch,)
    cplx = np.sqrt(var_d2x / var_dx) / (mob + 1e-10)  # (n_ch,)

    return np.concatenate([mob, cplx]).astype(np.float32)


def _log_variance(eeg: np.ndarray) -> np.ndarray:
    """Log-variance per channel — captures signal amplitude."""
    return np.log1p(np.var(eeg, axis=-1)).astype(np.float32)


def _statistical_moments(eeg: np.ndarray) -> np.ndarray:
    """Skewness and kurtosis per channel.
    Complement band powers with higher-order statistics — captures non-Gaussian
    signal structure (sharp transients, asymmetric bursts) used in Usman et al.
    Returns (2 * n_ch,) float32
    """
    sk = skew(eeg, axis=-1).astype(np.float32)
    ku = scipy_kurtosis(eeg, axis=-1).astype(np.float32)
    return np.concatenate([sk, ku])


def _dwt_energy(eeg: np.ndarray, wavelet: str = 'db4', level: int = 4) -> np.ndarray:
    """DWT energy per decomposition level per channel.

    db4 level-4 at 300 Hz covers:
      cA4 ≈ 0–9.4 Hz   (delta / theta / alpha)
      cD4 ≈ 9.4–18.8 Hz (alpha / low beta)
      cD3 ≈ 18.8–37.5 Hz (beta / low gamma)
      cD2 ≈ 37.5–75 Hz  (high gamma / noise)
      cD1 ≈ 75–150 Hz   (noise — still informative as artifact proxy)

    pywt.wavedec operates along axis=-1 on the full (n_ch, T) array at once.
    Returns (n_ch * (level + 1),) float32  [= n_ch * 5 for level=4]
    """
    if not _PYWT_AVAILABLE:
        return np.zeros(eeg.shape[0] * (level + 1), dtype=np.float32)

    coeffs = pywt.wavedec(eeg.astype(np.float64), wavelet, level=level, axis=-1)
    energy = [np.mean(c ** 2, axis=-1) for c in coeffs]   # each: (n_ch,)
    return np.concatenate(energy).astype(np.float32)       # (n_ch * 5,)


def extract_band_powers(
    eeg:        np.ndarray,
    sfreq:      int = 300,
    ch_indices: list | None = None,
) -> np.ndarray:
    """
    Parameters
    ----------
    eeg        : (n_ch, n_times)  filtered EEG epoch
    sfreq      : sampling rate (default 300 Hz)
    ch_indices : positions in the standard 19-ch array for channels in `eeg`.
                 None → assumes sequential [0..n_ch-1].

    Returns
    -------
    feats : (n_ch*7 + n_asym,) float32
        n_ch*4  per-channel log band powers (delta, theta, alpha, beta)
        n_asym  frontal asymmetry indices (up to 6)
        n_ch*2  Hjorth mobility + complexity per channel
        n_ch    log-variance per channel
    """
    n_ch = eeg.shape[0]
    if ch_indices is None:
        ch_indices = list(range(n_ch))

    local = {orig: pos for pos, orig in enumerate(ch_indices)}

    freqs, psd = welch(
        eeg.astype(np.float64), fs=sfreq,
        nperseg=min(128, eeg.shape[-1]), axis=-1,
    )  # psd: (n_ch, n_freqs)

    band_pwr = {}
    per_ch_feats = []
    for name, lo, hi in _BANDS:
        mask = (freqs >= lo) & (freqs < hi)
        if mask.sum() == 0:
            pwr = np.zeros(n_ch, dtype=np.float64)
        else:
            pwr = np.log1p(psd[:, mask].mean(axis=-1))
        band_pwr[name] = pwr
        per_ch_feats.append(pwr)

    feats = np.concatenate(per_ch_feats).astype(np.float32)  # (n_ch * 4,)

    # ── Frontal asymmetry indices ─────────────────────────────────────────────
    asym = []
    # Alpha F4-F3: approach motivation / purchase intent
    if _F4 in local and _F3 in local:
        asym.append(band_pwr['alpha'][local[_F4]] - band_pwr['alpha'][local[_F3]])
    # Alpha Fp2-Fp1: arousal / emotional engagement
    if _FP2 in local and _FP1 in local:
        asym.append(band_pwr['alpha'][local[_FP2]] - band_pwr['alpha'][local[_FP1]])
    # Beta F4-F3: cognitive engagement
    if _F4 in local and _F3 in local:
        asym.append(band_pwr['beta'][local[_F4]] - band_pwr['beta'][local[_F3]])
    # Beta Fp2-Fp1
    if _FP2 in local and _FP1 in local:
        asym.append(band_pwr['beta'][local[_FP2]] - band_pwr['beta'][local[_FP1]])
    # Frontal midline theta Fz: cognitive load
    if _FZ in local:
        asym.append(band_pwr['theta'][local[_FZ]])
    # Alpha/beta ratio at Fz: relaxation vs. engagement
    if _FZ in local:
        asym.append(
            band_pwr['alpha'][local[_FZ]] / (band_pwr['beta'][local[_FZ]] + 1e-8)
        )

    if asym:
        feats = np.concatenate([feats, np.array(asym, dtype=np.float32)])

    # ── Temporal-domain features ──────────────────────────────────────────────
    feats = np.concatenate([
        feats,
        _hjorth(eeg),
        _log_variance(eeg),
        _statistical_moments(eeg),   # skewness + kurtosis (2 × n_ch)
        _dwt_energy(eeg),            # DWT energy per level (5 × n_ch)
    ])

    return feats


def band_feat_dim(n_ch: int, ch_indices: list | None = None) -> int:
    """Feature vector length for a given channel selection."""
    if ch_indices is None:
        ch_indices = list(range(n_ch))
    local_set = set(ch_indices)

    n_asym = 0
    if _F4 in local_set and _F3 in local_set:
        n_asym += 2
    if _FP2 in local_set and _FP1 in local_set:
        n_asym += 2
    if _FZ in local_set:
        n_asym += 2

    # n_ch*4 (bands) + n_asym + n_ch*2 (hjorth) + n_ch (logvar)
    # + n_ch*2 (skew+kurt) + n_ch*5 (dwt levels) = n_ch*14 + n_asym
    return n_ch * 14 + n_asym
