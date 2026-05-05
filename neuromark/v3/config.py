"""
v3/config.py -- Config for NeuroMktNet v3 experiments (within-subject k-fold + band features)
"""
import os

CONFIG = {
    # Paths
    'raw_dir':        os.path.join(os.path.dirname(__file__), '..', '..', '22109696'),
    'processed_dir':  os.path.join(os.path.dirname(__file__), '..', 'data', 'processed'),
    'checkpoint_dir': os.path.join(os.path.dirname(__file__), '..', 'checkpoints'),
    'results_dir':    os.path.join(os.path.dirname(__file__), '..', 'results'),

    # Dataset
    'n_subjects': 42,
    'excluded_subjects': ['S04', 'S11'],

    # EEG
    'eeg_n_ch':    19,
    'eeg_n_times': 300,
    'eeg_fs':      300,
    'eeg_channels': [
        'Fp1', 'Fp2', 'Fz', 'F3', 'F4', 'F7', 'F8',
        'Cz', 'C3', 'C4', 'T7', 'T8',
        'Pz', 'P3', 'P4', 'P7', 'P8',
        'O1', 'O2',
    ],
    'eeg_bp_low':  0.5,
    'eeg_bp_high': 45.0,

    # 5-channel frontal subset
    'eeg_channels_5': ['Fp1', 'Fp2', 'F3', 'F4', 'Fz'],
    'eeg_n_ch_5': 5,

    # Band-feature dimension (76 band powers + 5 asym + 5 frontal rel alpha)
    'band_feat_dim': 86,
    # Eye-tracking (kept from main config)
    'et_n_ch':    6,
    'et_n_times': 120,
    'et_fs':      120,

    # Model dims
    'profile_dim': 19,
    'd_eeg':    64,
    'd_et':     32,
    'd_prof':   16,
    'd_fuse':   64,
    'd_cross':  64,

    'eeg_heads':  4,
    'eeg_layers': 2,
    'eeg_d_ff':   128,

    'et_heads':   4,
    'et_layers':  1,
    'et_d_ff':    64,

    'cross_attn_heads': 4,
    'dropout': 0.4,

    # Loss / training
    'focal_gamma':          2.0,
    'dann_lambda':          0.3,
    'lambda_warmup':        15,
    'familiarity_weight':   0.1,

    'lr':           1e-4,
    'weight_decay': 1e-4,
    'batch_size':   64,
    'n_epochs':     30,
    'patience':     25,
}
