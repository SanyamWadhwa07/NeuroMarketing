"""
config.py -- Single source of truth for all NeuroMktNet hyperparameters.
"""

import os

CONFIG = {
    # ── Paths ──────────────────────────────────────────────────────────────────
    'raw_dir':        os.path.join(os.path.dirname(__file__), '..', '22109696'),
    'processed_dir':  os.path.join(os.path.dirname(__file__), 'data', 'processed'),
    'checkpoint_dir': os.path.join(os.path.dirname(__file__), 'checkpoints'),
    'results_dir':    os.path.join(os.path.dirname(__file__), 'results'),

    # ── Dataset ────────────────────────────────────────────────────────────────
    'n_subjects': 42,
    # S04 and S11 are excluded (high EEG artifact contamination)
    'excluded_subjects': ['S04', 'S11'],

    # ── EEG ────────────────────────────────────────────────────────────────────
    'eeg_n_ch':    19,
    'eeg_n_times': 300,     # 1 second @ 300 Hz
    'eeg_fs':      300,
    'eeg_channels': [
        'Fp1', 'Fp2', 'Fz', 'F3', 'F4', 'F7', 'F8',
        'Cz', 'C3', 'C4', 'T7', 'T8',
        'Pz', 'P3', 'P4', 'P7', 'P8',
        'O1', 'O2',
    ],
    'eeg_bp_low':  0.5,
    'eeg_bp_high': 45.0,

    # Top-5 frontal channels for neuromarketing (Ohme et al. 2010)
    'eeg_channels_5': ['Fp1', 'Fp2', 'Fz', 'F3', 'F4'],

    # ── Eye-tracking ───────────────────────────────────────────────────────────
    'et_n_ch':    6,
    'et_n_times': 120,      # 1 second @ 120 Hz
    'et_fs':      120,
    # Channels: left_gaze_x, left_gaze_y, right_gaze_x, right_gaze_y,
    #           left_pupil, right_pupil

    # ── Profile ────────────────────────────────────────────────────────────────
    'profile_dim': 19,
    # Q1, Q2, Q3-Q8 (8 shopping-behavior features) +
    # Q9-Q30 sub-scores collapsed to 11 visual/verbal processing features

    # ── Model dimensions ───────────────────────────────────────────────────────
    'd_eeg':    64,
    'd_et':     32,
    'd_prof':   16,
    'd_fuse':   64,
    'd_cross':  64,   # common dim for cross-modal attention

    'eeg_heads':  4,
    'eeg_layers': 2,
    'eeg_d_ff':   128,

    'et_heads':   4,
    'et_layers':  1,
    'et_d_ff':    64,

    'cross_attn_heads': 4,

    'dropout': 0.4,

    # ── Loss weights ───────────────────────────────────────────────────────────
    'focal_gamma':          2.0,
    'dann_lambda':          0.3,
    'lambda_warmup':        15,    # epochs to ramp lambda 0 → dann_lambda
    'familiarity_weight':   0.1,   # aux task coefficient

    # ── Training ───────────────────────────────────────────────────────────────
    'lr':           1e-4,
    'weight_decay': 1e-4,
    'batch_size':   64,
    'n_epochs':     100,
    'patience':     25,
}
