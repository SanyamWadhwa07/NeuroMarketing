"""
dataset_analysis.py -- Analysis of NeuMa preprocessed and raw datasets.

Run this script to get a comprehensive overview of:
  1. Preprocessed dataset (7 subjects, .mat files) -- used by this project
  2. Raw dataset (42 subjects, .xdf files) -- structure overview

Usage:
    python dataset_analysis.py
"""

import os
import sys
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import CONFIG


# ---------------------------------------------------------------------------
# Preprocessed dataset analysis
# ---------------------------------------------------------------------------

def analyse_preprocessed():
    print("=" * 65)
    print("PREPROCESSED DATASET (NeuMa, 7 subjects, .mat files)")
    print("=" * 65)

    data_path = CONFIG['data_path']
    rows = []

    for sid in CONFIG['subjects']:
        mat_path = os.path.join(data_path, f"{sid}.mat")
        if not os.path.exists(mat_path):
            print(f"  {sid}: NOT FOUND at {mat_path}")
            continue

        mat  = sio.loadmat(mat_path, simplify_cells=True)
        subj = mat[sid]

        eeg_shape = subj['EEG_clean']['Data'].shape
        et_shape  = subj['ET_clean']['Data'].shape
        eeg_sfreq = subj['EEG_clean'].get('Fs', 300)
        et_sfreq  = subj['ET_clean'].get('Fs', 120)
        eeg_dur   = eeg_shape[1] / eeg_sfreq
        et_dur    = et_shape[1]  / et_sfreq

        # Count trials per class
        n_buy, n_nobuy, n_skip = 0, 0, 0
        seg_lens = []
        for pg in [f'Page{i}' for i in range(1, 7)]:
            for prod in subj[pg].values():
                if not isinstance(prod, dict):
                    continue
                bought = prod['ProductInfo']['Bought']
                segs   = prod.get('EEG_segments', np.array([]))
                if segs.size == 0:
                    n_skip += 1
                    continue
                # Length of first valid segment
                for seg in segs:
                    seg_len = int(seg[1]) - int(seg[0])
                    if seg_len >= 10:
                        seg_lens.append(seg_len)
                        break
                if bought == 1:
                    n_buy += 1
                else:
                    n_nobuy += 1

        profile = subj.get('Profile', {})
        rows.append({
            'sid':      sid,
            'n_buy':    n_buy,
            'n_nobuy':  n_nobuy,
            'n_skip':   n_skip,
            'eeg_ch':   eeg_shape[0],
            'eeg_dur':  round(eeg_dur, 0),
            'et_ch':    et_shape[0],
            'avg_seg':  round(np.mean(seg_lens) / eeg_sfreq * 1000, 0) if seg_lens else 0,
            'buy_rate': round(n_buy / (n_buy + n_nobuy) * 100, 1),
        })

    # Table
    print(f"\n{'Subject':8} {'Buy':5} {'NoBuy':7} {'Buy%':6} {'EEG(ch,dur)':15} "
          f"{'ET(ch)':8} {'AvgSeg(ms)':12}")
    print("-" * 65)
    for r in rows:
        print(f"  {r['sid']:6} {r['n_buy']:5} {r['n_nobuy']:7} {r['buy_rate']:5.1f}% "
              f"  ({r['eeg_ch']:2}ch, {r['eeg_dur']:4.0f}s)   "
              f"{r['et_ch']:3}ch   {r['avg_seg']:6.0f} ms")

    total_buy   = sum(r['n_buy']   for r in rows)
    total_nobuy = sum(r['n_nobuy'] for r in rows)
    total       = total_buy + total_nobuy
    print("-" * 65)
    print(f"  {'TOTAL':6} {total_buy:5} {total_nobuy:7} "
          f"{total_buy/total*100:5.1f}%   Total trials: {total}")

    print(f"\nModalities available in preprocessed .mat files:")
    print(f"  [X] EEG    : {rows[0]['eeg_ch']} channels @ 300 Hz (cleaned, ASR artifact removal)")
    print(f"  [X] ET     :  6 channels @ 120 Hz (lx, ly, lpupil, rx, ry, rpupil)")
    print(f"  [X] Profile: 19 consumer psychology features per subject")
    print(f"  [X] Labels : per-product binary Bought (0/1)")
    print(f"  [X] Reasons: purchase reasons (text)")
    print(f"  [X] Familiarity / FrequentBuy: per-product self-report")

    # Buy/NoBuy distribution plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    sids   = [r['sid']    for r in rows]
    n_buys = [r['n_buy']  for r in rows]
    n_nbs  = [r['n_nobuy']for r in rows]

    x = np.arange(len(sids))
    axes[0].bar(x, n_nbs,  label='NoBuy', color='#5C85D6')
    axes[0].bar(x, n_buys, bottom=n_nbs, label='Buy', color='#E05C5C')
    axes[0].set_xticks(x); axes[0].set_xticklabels(sids)
    axes[0].set_ylabel('Number of Trials')
    axes[0].set_title('Trial Distribution per Subject')
    axes[0].legend()

    axes[1].bar(sids, [r['buy_rate'] for r in rows], color='#E05C5C')
    axes[1].axhline(np.mean([r['buy_rate'] for r in rows]),
                    color='black', linestyle='--', label='Mean')
    axes[1].set_ylabel('Buy Rate (%)')
    axes[1].set_title('Buy Rate per Subject')
    axes[1].legend()

    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/dataset_analysis_preprocessed.png', dpi=120)
    plt.close()
    print(f"\n  Plot saved: results/dataset_analysis_preprocessed.png")

    return rows


# ---------------------------------------------------------------------------
# Raw dataset analysis
# ---------------------------------------------------------------------------

def analyse_raw():
    print("\n" + "=" * 65)
    print("RAW DATASET (NeuMa, 42 subjects, .xdf files)")
    print("=" * 65)

    raw_dir = '../22109696'
    if not os.path.exists(raw_dir):
        print(f"  Raw dataset not found at {raw_dir}")
        print("  Expected path: d:/neuromarketing/22109696/")
        return

    try:
        import pyxdf
    except ImportError:
        print("  pyxdf not installed. Run: pip install pyxdf")
        return

    xdf_files = sorted([f for f in os.listdir(raw_dir) if f.endswith('.xdf')])
    print(f"\n  Found {len(xdf_files)} XDF files: {[f.replace('.xdf','') for f in xdf_files]}")

    print(f"\n  Streams in each XDF file:")
    print(f"    Stream 0: MyMarkerStream3 (Markers) -- page/fixation events")
    print(f"    Stream 1: MouseButtons    (Markers) -- click events (buy actions)")
    print(f"    Stream 2: Tobii           (Eyetracker, 600 Hz, 6ch) -- raw gaze")
    print(f"    Stream 3: MousePosition   (Position) -- cursor x,y")
    print(f"    Stream 4: WS-default      (EEG, 300 Hz, 24ch) -- raw EEG")

    # Load one subject as example
    sample_path = os.path.join(raw_dir, xdf_files[0])
    streams, _ = pyxdf.load_xdf(sample_path)
    eeg_s   = next(s for s in streams if s['info']['name'][0]=='WS-default')
    tobii_s = next(s for s in streams if s['info']['name'][0]=='Tobii')
    btn_s   = next(s for s in streams if s['info']['name'][0]=='MouseButtons')

    n_clicks   = sum(1 for e in btn_s['time_series'] if 'pressed' in e[0])
    eeg_dur    = (eeg_s['time_stamps'][-1] - eeg_s['time_stamps'][0])
    et_valid   = (~np.isnan(tobii_s['time_series'][:, 0])).sum()
    et_pct     = et_valid / len(tobii_s['time_stamps']) * 100

    print(f"\n  Sample subject (S01) stats:")
    print(f"    EEG duration    : {eeg_dur:.0f}s, {eeg_s['time_series'].shape[1]} channels")
    print(f"    Eye tracking    : {len(tobii_s['time_stamps'])} samples, {et_pct:.0f}% valid")
    print(f"    Mouse clicks    : {n_clicks} (= approx. products selected to buy)")
    print(f"    Products shown  : 6 pages x 24 products = 144 per subject")
    print(f"    Approx buy rate : {n_clicks/144*100:.1f}%")

    print(f"\n  Label extraction from raw data:")
    print(f"    (1) Mouse clicks -> product selection events")
    print(f"    (2) BoundingBox .mat files -> 24 product ROIs per page (x,y,w,h)")
    print(f"    (3) Match click position to ROI -> Buy=1 for clicked product")
    print(f"    (4) All unclicked products on same page -> NoBuy=0")
    print(f"    (5) EEG epoch: 1s from page onset, aligned to product position")
    print(f"    (6) Gaze preprocessing: normalize Tobii [0,1] coords")

    print(f"\n  NOTE: Full raw preprocessing (bandpass, ASR artifact removal)")
    print(f"  requires the MATLAB scripts in NeuMa_Dataset_Processing repo.")
    print(f"  This project uses the pre-processed .mat files (7 subjects)")
    print(f"  which already include cleaned EEG + ET + per-product epochs.")

    print(f"\n  Raw dataset potential (if fully processed):")
    print(f"    42 subjects x 144 trials = {42*144:,} trials")
    print(f"    vs current: 7 subjects x 144 = {7*144:,} trials")
    print(f"    6x more data -> significantly better cross-subject generalization")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("\nNeuroGaze Dataset Analysis")
    print("=" * 65)
    analyse_preprocessed()
    analyse_raw()
    print("\nAnalysis complete.")
