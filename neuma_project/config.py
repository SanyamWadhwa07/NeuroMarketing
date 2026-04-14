"""
config.py — Central configuration for NeuMa within-subject buy-intent prediction.
All tunable values live here; every other module imports CONFIG from here.
"""

CONFIG = {
    # ── Paths ─────────────────────────────────────────────────────────────────
    'data_path':      '../data/raw/',
    'processed_path': '../data/processed/',
    'results_path':   'results/',
    'checkpoint_dir': 'checkpoints/',

    # ── Subjects ──────────────────────────────────────────────────────────────
    # S04 does not exist in the publicly released NeuMa dataset.
    'subjects': ['S01', 'S02', 'S03', 'S05', 'S06', 'S07', 'S08'],

    # ── EEG signal ────────────────────────────────────────────────────────────
    'sfreq':   300,      # Hz (NeuMa native sampling rate)
    'n_ch':    19,       # usable channels (excludes A1/A2 reference electrodes)
    'n_times': 600,      # 2 seconds × 300 Hz = 600 samples per epoch

    # 19 usable channels in target order.
    # A1 and A2 (mastoid references) are excluded as they carry no cortical
    # signal — NeuMa's EEG_clean already omits them.
    'channels': [
        'Fp1', 'Fp2', 'Fz',
        'F3',  'F4',  'F7',  'F8',
        'Cz',  'C3',  'C4',
        'T7',  'T8',
        'Pz',  'P3',  'P4',  'P7',  'P8',
        'O1',  'O2',
    ],

    # Frontal Alpha Asymmetry indices in the channel list above (0-based)
    'f3_idx': 3,   # F3  → index 3
    'f4_idx': 4,   # F4  → index 4

    # ── Epoching / splitting ───────────────────────────────────────────────────
    't_window':    2.0,    # epoch length in seconds
    'train_ratio': 0.8,    # 80 % of each subject's trials → train
    'random_seed': 42,

    # ── Model ─────────────────────────────────────────────────────────────────
    # Architecture is intentionally small because each subject has only
    # ~115 training trials after the 80/20 split.  A large model would
    # overfit immediately; d_model=64 with 2 Transformer layers is the
    # largest we can reliably train on this dataset without strong
    # regularisation getting in the way of learning.
    'd_model':  64,
    'n_heads':   4,
    'n_layers':  2,
    'd_ff':    128,
    'dropout':   0.5,   # high dropout — compensation for tiny dataset

    # ── Training ──────────────────────────────────────────────────────────────
    'batch_sz':     16,    # small batches keep gradient noise useful
    'lr':          1e-4,
    'n_epochs':     80,
    'weight_decay': 1e-4,
    'patience':     15,    # early-stopping patience (epochs without AUC gain)

    # ── Focal loss ────────────────────────────────────────────────────────────
    'focal_gamma': 2.0,    # focuses learning on hard examples
}
