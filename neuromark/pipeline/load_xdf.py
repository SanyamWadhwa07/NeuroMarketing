"""
load_xdf.py -- Extract EEG, eye-tracking, and marker streams from an XDF file.

NeuMa dataset stream layout:
  WS-default      : EEG (DSI-24, 300 Hz, 24 channels)
  Tobii           : Eye-tracking (120 Hz, 6 channels: lx,ly,lpupil,rx,ry,rpupil)
  MyMarkerStream3 : Experiment page markers (FYLLADIO_1–6, EOE)
  MouseButtons    : Mouse click events ("MouseButtonLeft pressed/released")
  MousePosition   : Mouse cursor position (2 channels: x, y in pixels)
"""

import numpy as np
import pyxdf


def load_streams(xdf_path: str) -> dict:
    """
    Load an XDF file and return all relevant streams.

    Returns
    -------
    dict with keys:
        eeg           : np.ndarray (n_ch, n_samples_eeg)
        et            : np.ndarray (6, n_samples_et)
        page_markers  : list of (timestamp, page_number:int)  -- FYLLADIO events
        click_ts      : np.ndarray  -- timestamps of "MouseButtonLeft pressed" events
        mouse_pos     : np.ndarray (2, n_mouse)  -- cursor x,y in screen pixels
        mouse_pos_ts  : np.ndarray (n_mouse,)
        eeg_ts        : np.ndarray (n_samples_eeg,)
        et_ts         : np.ndarray (n_samples_et,)
        sfreq_eeg     : float
        sfreq_et      : float
    """
    streams, _ = pyxdf.load_xdf(xdf_path)

    eeg_stream = et_stream = exp_marker_stream = mouse_btn_stream = mouse_pos_stream = None

    for s in streams:
        stype = s['info']['type'][0].lower()
        sname = s['info']['name'][0]

        if stype == 'eeg' or 'ws-default' in sname.lower():
            eeg_stream = s
        elif stype == 'eyetracker' or sname == 'Tobii':
            et_stream = s
        elif sname == 'MyMarkerStream3':
            exp_marker_stream = s
        elif sname == 'MouseButtons':
            mouse_btn_stream = s
        elif sname == 'MousePosition' or stype == 'position':
            mouse_pos_stream = s

    if eeg_stream is None:
        raise ValueError(f"No EEG stream found in {xdf_path}")
    if et_stream is None:
        raise ValueError(f"No eye-tracking stream found in {xdf_path}")
    if exp_marker_stream is None:
        raise ValueError(f"No experiment marker stream (MyMarkerStream3) found in {xdf_path}")

    # EEG: pyxdf returns (n_samples, n_channels) → transpose
    eeg_data  = np.array(eeg_stream['time_series'], dtype=np.float32).T
    eeg_ts    = np.array(eeg_stream['time_stamps'],  dtype=np.float64)
    sfreq_eeg = float(eeg_stream['info']['nominal_srate'][0])

    # ET: (n_samples, 6) → transpose
    et_data   = np.array(et_stream['time_series'], dtype=np.float32).T
    et_ts     = np.array(et_stream['time_stamps'],  dtype=np.float64)
    sfreq_et  = float(et_stream['info']['nominal_srate'][0])

    # Page markers: parse "Category:IMG=ID:FYLLADIO_X.tif=..." → page number
    page_markers = []
    for ts, val in zip(exp_marker_stream['time_stamps'],
                       exp_marker_stream['time_series']):
        text = str(val[0])
        if 'FYLLADIO_' in text:
            try:
                page_num = int(text.split('FYLLADIO_')[1].split('.')[0])
                page_markers.append((float(ts), page_num))
            except (ValueError, IndexError):
                pass

    # Mouse click timestamps ("MouseButtonLeft pressed" only)
    click_ts = np.array([], dtype=np.float64)
    if mouse_btn_stream is not None:
        click_ts = np.array([
            float(ts)
            for ts, val in zip(mouse_btn_stream['time_stamps'],
                               mouse_btn_stream['time_series'])
            if 'pressed' in str(val[0]).lower()
        ], dtype=np.float64)

    # Mouse position: (n_samples, 2) → transpose to (2, n_samples)
    mouse_pos    = np.zeros((2, 0), dtype=np.float32)
    mouse_pos_ts = np.zeros(0, dtype=np.float64)
    if mouse_pos_stream is not None:
        mouse_pos    = np.array(mouse_pos_stream['time_series'], dtype=np.float32).T
        mouse_pos_ts = np.array(mouse_pos_stream['time_stamps'],  dtype=np.float64)

    return {
        'eeg':          eeg_data,
        'et':           et_data,
        'page_markers': page_markers,
        'click_ts':     click_ts,
        'mouse_pos':    mouse_pos,
        'mouse_pos_ts': mouse_pos_ts,
        'eeg_ts':       eeg_ts,
        'et_ts':        et_ts,
        'sfreq_eeg':    sfreq_eeg,
        'sfreq_et':     sfreq_et,
    }
