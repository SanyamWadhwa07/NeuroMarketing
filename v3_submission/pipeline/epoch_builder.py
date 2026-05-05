"""
epoch_builder.py -- Gaze-based per-product epoch extraction for the NeuMa dataset.

Segmentation follows the official MATLAB pipeline (segmentationLeaflet.m):

  1. Parse MyMarkerStream3 page markers (FYLLADIO_1–6) to get page time windows.
  2. Within each page window, map ET gaze → bounding box containment to identify
     which ET samples correspond to each of the 24 products.
  3. Extract contiguous gaze windows ≥ MIN_GAZE_SAMPLES on a product as an epoch.
  4. Assign buy labels from mouse click positions → bounding box containment.
  5. Map ET epoch boundaries to EEG sample indices via timestamp alignment.

Coordinate system (from official code):
  - ET gaze channels 0,1 = left eye (x,y) in [0,1] normalised
  - ET gaze channels 3,4 = right eye (x,y) in [0,1] normalised
  - Bounding boxes stored in 3000×1688 space; scale ET by (3000, 1688) to match.
  - Mouse position is in screen pixels (1920×1080); scale by (3000/1920, 1688/1080).
"""

import os
import re
import numpy as np
import scipy.io

from config import CONFIG

# ── Constants ──────────────────────────────────────────────────────────────────
_BB_DIR         = os.path.join(os.path.dirname(__file__), 'bounding_boxes')
_SPACE_W        = 3000.0   # bounding box coordinate space width
_SPACE_H        = 1688.0   # bounding box coordinate space height
_SCREEN_W       = 1920.0   # screen resolution width
_SCREEN_H       = 1080.0   # screen resolution height

_EEG_EPOCH_LEN  = CONFIG['eeg_n_times']   # 300 samples (1s @ 300 Hz)
_ET_EPOCH_LEN   = CONFIG['et_n_times']    # 120 samples (1s @ 120 Hz)

# Minimum contiguous gaze samples on a product to qualify as an epoch
_MIN_GAZE_ET    = 36    # 0.3 seconds at 120 Hz  (was 60 / 0.5 s)

# Artifact threshold: reject EEG epochs where variance > N × median
_ARTIFACT_MULT  = 5.0


# ── Bounding box loading ───────────────────────────────────────────────────────

def _load_bboxes(page: int) -> np.ndarray:
    """
    Load bounding boxes for one page.

    Returns
    -------
    bboxes : (24, 4)  float array of [x, y, w, h] in 3000×1688 space
    """
    path = os.path.join(_BB_DIR, f'BoundingBoxPage_{page}.mat')
    data = scipy.io.loadmat(path)
    roi  = data['ROI_list']   # (1, 24) object array, each cell is (1,4)
    bboxes = np.array([roi[0, i].flatten() for i in range(roi.shape[1])],
                      dtype=np.float64)   # (24, 4)
    return bboxes


# ── Point-in-rectangle test ───────────────────────────────────────────────────

def _in_bbox(x: np.ndarray, y: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    """
    Return boolean mask for points (x, y) inside rectangle bbox=[px,py,w,h].
    Vectorised over arrays of x and y.
    """
    px, py, w, h = bbox
    return (x >= px) & (x <= px + w) & (y >= py) & (y <= py + h)


# ── Main epoch builder ────────────────────────────────────────────────────────

def build_epochs(
    eeg_clean:    np.ndarray,   # (19, T_eeg)
    et_clean:     np.ndarray,   # (6,  T_et)   — normalised, interpolated
    et_raw:       np.ndarray,   # (6,  T_et)   — raw ET (gaze coords pre-normalisation)
    page_markers: list,         # [(timestamp, page_num), ...]
    click_ts:     np.ndarray,   # timestamps of mouse left-clicks
    mouse_pos:    np.ndarray,   # (2, T_mouse) screen pixel coordinates
    mouse_pos_ts: np.ndarray,   # (T_mouse,)
    eeg_ts:       np.ndarray,   # (T_eeg,)
    et_ts:        np.ndarray,   # (T_et,)
    buy_labels_xlsx: dict,      # product_key → 0/1 from parse_xlsx (fallback)
) -> dict:
    """
    Extract per-product EEG + ET epochs using gaze-based segmentation.

    Returns
    -------
    dict:
        eeg      : (N, 19, 300)
        et       : (N, 6, 120)
        labels   : (N,)  int
        keys     : list of N product_key strings ("PageX_ProdYY")
        rejected : int
    """
    eeg_epochs, et_epochs, labels, keys = [], [], [], []
    rejected = 0

    # Build buy-label map from mouse clicks + bounding boxes
    click_labels = _compute_click_labels(
        click_ts, mouse_pos, mouse_pos_ts, page_markers
    )

    page_windows = _get_page_windows(page_markers)

    # ── Pass 1: collect EEG variances for artifact threshold ─────────────────
    all_vars = []

    for page_num, t_start, t_end in page_windows:
        bboxes  = _load_bboxes(page_num)
        et_mask = (et_ts >= t_start) & (et_ts < t_end)
        et_idx  = np.where(et_mask)[0]
        if len(et_idx) < _MIN_GAZE_ET:
            continue

        gaze_x, gaze_y = _valid_gaze(et_raw, et_idx)

        for prod_idx in range(24):
            on_prod  = _in_bbox(gaze_x, gaze_y, bboxes[prod_idx])
            segments = _contiguous_segments(np.where(on_prod)[0], min_len=_MIN_GAZE_ET)

            for seg in segments:
                for et_win_start, eeg_start in _epoch_windows(
                    seg, et_idx, et_ts, eeg_ts, eeg_clean.shape[1],
                ):
                    eeg_seg = eeg_clean[:, eeg_start: eeg_start + _EEG_EPOCH_LEN]
                    all_vars.append(float(eeg_seg.var()))

    if not all_vars:
        raise RuntimeError(
            "No gaze segments found. Check bounding boxes or page marker parsing."
        )
    median_var = float(np.median(all_vars))

    # ── Pass 2: extract and artifact-gate epochs ──────────────────────────────
    for page_num, t_start, t_end in page_windows:
        bboxes  = _load_bboxes(page_num)
        et_mask = (et_ts >= t_start) & (et_ts < t_end)
        et_idx  = np.where(et_mask)[0]
        if len(et_idx) < _MIN_GAZE_ET:
            continue

        gaze_x, gaze_y = _valid_gaze(et_raw, et_idx)

        for prod_idx in range(24):
            on_prod  = _in_bbox(gaze_x, gaze_y, bboxes[prod_idx])
            segments = _contiguous_segments(np.where(on_prod)[0], min_len=_MIN_GAZE_ET)

            prod_key = f"Page{page_num}_Prod{prod_idx + 1:02d}"
            buy = click_labels.get((page_num, t_start, prod_idx), None)
            if buy is None:
                buy = buy_labels_xlsx.get(prod_key, 0)

            for seg in segments:
                windows = list(_epoch_windows(
                    seg, et_idx, et_ts, eeg_ts, eeg_clean.shape[1],
                ))
                if not windows:
                    rejected += 1
                    continue

                for et_win_start, eeg_start in windows:
                    eeg_seg = eeg_clean[:, eeg_start: eeg_start + _EEG_EPOCH_LEN]
                    et_seg  = et_clean[:,  et_win_start: et_win_start + _ET_EPOCH_LEN]

                    if eeg_seg.var() > _ARTIFACT_MULT * median_var:
                        rejected += 1
                        continue

                    eeg_epochs.append(eeg_seg)
                    et_epochs.append(et_seg)
                    labels.append(buy)
                    keys.append(prod_key)

    if not eeg_epochs:
        raise RuntimeError(
            "No valid epochs extracted after artifact rejection. "
            "Check ET data quality and bounding box scale."
        )

    return {
        'eeg':      np.stack(eeg_epochs),
        'et':       np.stack(et_epochs),
        'labels':   np.array(labels, dtype=np.int64),
        'keys':     keys,
        'rejected': rejected,
    }


# ── Helper functions ──────────────────────────────────────────────────────────

def _get_page_windows(page_markers: list) -> list:
    """
    Convert page marker list to (page_num, t_start, t_end) tuples.
    Each consecutive pair of timestamps defines one page viewing window.
    Multiple visits to the same page generate separate windows.
    """
    windows = []
    for i, (ts, page_num) in enumerate(page_markers):
        t_start = ts
        # Window ends at next marker (or 60s later as fallback)
        if i + 1 < len(page_markers):
            t_end = page_markers[i + 1][0]
        else:
            t_end = ts + 60.0
        if t_end > t_start:
            windows.append((page_num, t_start, t_end))
    return windows


def _contiguous_segments(indices: np.ndarray, min_len: int) -> list:
    """
    Split an array of indices into contiguous runs of length ≥ min_len.
    Returns list of arrays, each being one contiguous run.
    """
    if len(indices) == 0:
        return []
    segments = []
    start    = 0
    for i in range(1, len(indices)):
        if indices[i] != indices[i - 1] + 1:
            seg = indices[start:i]
            if len(seg) >= min_len:
                segments.append(seg)
            start = i
    seg = indices[start:]
    if len(seg) >= min_len:
        segments.append(seg)
    return segments


def _epoch_windows(
    seg:        np.ndarray,
    et_idx:     np.ndarray,
    et_ts:      np.ndarray,
    eeg_ts:     np.ndarray,
    eeg_len:    int,
):
    """
    Yield (et_win_start, eeg_start) pairs for all 50%-overlapping 1-second
    windows that fit inside a gaze fixation segment.

    50% overlap (step = ET_EPOCH_LEN // 2 = 60 samples = 0.5 s) replicates
    the windowing strategy of Usman et al. 2024 and roughly doubles the
    number of epochs vs. non-overlapping tiling, increasing training data
    from ~2 K to ~4–5 K epochs across 42 subjects.
    """
    et_seg_start = et_idx[seg[0]]
    et_seg_end   = et_idx[seg[-1]]
    seg_len      = et_seg_end - et_seg_start + 1

    if seg_len < _ET_EPOCH_LEN:
        return   # segment too short even for one window

    step      = _ET_EPOCH_LEN // 2   # 60 ET samples = 0.5 s
    n_windows = (seg_len - _ET_EPOCH_LEN) // step + 1

    for w in range(n_windows):
        et_win_start = et_seg_start + w * step
        if et_win_start + _ET_EPOCH_LEN > et_seg_start + seg_len:
            break
        et_t_start = et_ts[et_win_start]
        eeg_start  = int(np.argmin(np.abs(eeg_ts - et_t_start)))
        if eeg_start + _EEG_EPOCH_LEN > eeg_len:
            continue
        yield et_win_start, eeg_start


def _compute_click_labels(
    click_ts:     np.ndarray,
    mouse_pos:    np.ndarray,
    mouse_pos_ts: np.ndarray,
    page_markers: list,
) -> dict:
    """
    Determine which (page, page_window_start, product_index) was bought
    from mouse click positions.

    Returns {(page_num, window_start, prod_idx): 1} for bought products.
    """
    result = {}
    if len(click_ts) == 0 or mouse_pos.shape[1] == 0:
        return result

    page_windows = _get_page_windows(page_markers)

    for click_t in click_ts:
        # Find nearest mouse position sample
        nearest = int(np.argmin(np.abs(mouse_pos_ts - click_t)))
        cx_px   = float(mouse_pos[0, nearest])
        cy_px   = float(mouse_pos[1, nearest])

        # Scale from screen pixels to bounding box space
        cx = cx_px * (_SPACE_W / _SCREEN_W)
        cy = cy_px * (_SPACE_H / _SCREEN_H)

        # Find which page window this click belongs to
        for page_num, t_start, t_end in page_windows:
            if not (t_start <= click_t < t_end):
                continue
            bboxes = _load_bboxes(page_num)
            for prod_idx in range(24):
                if _in_bbox(np.array([cx]), np.array([cy]), bboxes[prod_idx])[0]:
                    result[(page_num, t_start, prod_idx)] = 1
                    break

    return result


def _valid_gaze(et_raw: np.ndarray, et_idx: np.ndarray):
    """
    Compute gaze (x, y) in 3000×1688 space using valid-eye averaging.

    0.0 values in the raw ET stream mean blink / off-screen (Tobii sentinel).
    Averaging a valid value with 0.0 halves the coordinate, pushing it outside
    bounding boxes.  Replace 0.0 with NaN then use nanmean so one bad eye
    doesn't corrupt the position estimate.

    et_raw channels: 0=lx, 1=ly, 2=lpupil, 3=rx, 4=ry, 5=rpupil
    """
    lx = et_raw[0, et_idx].astype(np.float64)
    ly = et_raw[1, et_idx].astype(np.float64)
    rx = et_raw[3, et_idx].astype(np.float64)
    ry = et_raw[4, et_idx].astype(np.float64)

    lx[lx == 0.0] = np.nan
    ly[ly == 0.0] = np.nan
    rx[rx == 0.0] = np.nan
    ry[ry == 0.0] = np.nan

    with np.errstate(all='ignore'):   # suppress nanmean empty-slice warning
        gaze_x = np.nanmean(np.stack([lx, rx], axis=0), axis=0) * _SPACE_W
        gaze_y = np.nanmean(np.stack([ly, ry], axis=0), axis=0) * _SPACE_H

    return gaze_x, gaze_y
