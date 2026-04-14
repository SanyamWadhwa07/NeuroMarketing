"""
config.py -- NeuroGaze: Multimodal EEG + Eye Tracking Buy-Intent Prediction
All tunable parameters live here.

Modalities
----------
EEG     : 19 channels, 300 Hz -> 1-second epochs = 300 samples
ET      : 6 channels  (lx, ly, lpupil, rx, ry, rpupil), 120 Hz -> 120 samples
Profile : 19 consumer-psychology features per subject (shared across trials)

Architecture
------------
EEG branch   : Temporal CNN + Transformer + CLS token -> h_eeg  (d_eeg)
ET  branch   : Temporal CNN + Transformer + CLS token -> h_et   (d_et)
Profile MLP  : Linear layers                          -> h_prof (d_prof)
Fusion       : Concat -> FC -> shared_repr            (d_fuse)
Task head    : Linear -> 2  (Buy / NoBuy logits)
Domain head  : GRL -> Linear -> n_subjects  (adversarial subject discriminator)

Evaluation
----------
Leave-One-Subject-Out (LOSO) cross-validation, 7 folds.
"""

CONFIG = {
    # -- Paths -----------------------------------------------------------------
    'data_path':      '../data/raw/',
    'processed_path': '../data/processed_mg/',
    'results_path':   'results/',
    'checkpoint_dir': 'checkpoints/',

    # -- Subjects --------------------------------------------------------------
    'subjects': ['S01', 'S02', 'S03', 'S05', 'S06', 'S07', 'S08'],

    # -- EEG -------------------------------------------------------------------
    'eeg_sfreq':  300,
    'eeg_n_ch':    19,
    'eeg_n_times': 300,   # 1 second x 300 Hz
    'eeg_channels': [
        'Fp1', 'Fp2', 'Fz',
        'F3',  'F4',  'F7',  'F8',
        'Cz',  'C3',  'C4',
        'T7',  'T8',
        'Pz',  'P3',  'P4',  'P7',  'P8',
        'O1',  'O2',
    ],

    # -- Eye Tracking ----------------------------------------------------------
    'et_sfreq':  120,
    'et_n_ch':     6,     # lx, ly, lpupil, rx, ry, rpupil
    'et_n_times': 120,    # 1 second x 120 Hz

    # -- Profile ---------------------------------------------------------------
    'profile_dim': 19,    # consumer psychology feature vector

    # -- EEG model branch ------------------------------------------------------
    'd_eeg':    64,
    'eeg_heads': 4,
    'eeg_layers': 2,
    'eeg_d_ff': 128,

    # -- ET model branch -------------------------------------------------------
    'd_et':    32,
    'et_heads':  4,
    'et_layers': 1,
    'et_d_ff':  64,

    # -- Profile MLP -----------------------------------------------------------
    'd_prof': 16,

    # -- Fusion ----------------------------------------------------------------
    'd_fuse': 64,    # concat(h_eeg, h_et, h_prof) -> Linear -> d_fuse

    # -- DANN ------------------------------------------------------------------
    'n_subjects':    7,
    'dann_lambda': 0.3,
    'lambda_warmup': 15,   # epochs to ramp lambda from 0 -> dann_lambda

    # -- Training --------------------------------------------------------------
    'batch_sz':    32,
    'lr':         2e-4,
    'n_epochs':   120,
    'weight_decay': 1e-4,
    'patience':    25,     # early stopping on val AUC
    'dropout':     0.4,

    # -- Focal loss ------------------------------------------------------------
    'focal_gamma': 2.0,

    # -- Augmentation (train only) ---------------------------------------------
    'aug_eeg_noise':     0.03,
    'aug_et_noise':      0.02,
    'aug_time_shift':    15,    # max samples to circularly shift EEG
    'aug_channel_drop':  0.1,   # prob of zeroing one EEG channel

    # -- Reproducibility -------------------------------------------------------
    'random_seed': 42,
}
