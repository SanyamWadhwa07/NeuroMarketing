# NeuroMarketing — EEG & Eye-Tracking Buy-Intent Prediction

A deep learning research project that decodes **consumer purchase intent** directly from brain signals (EEG) and eye-tracking data. The project contains two independent models trained on the **NeuMa dataset** — a real-world neuromarketing dataset recorded while participants browsed product leaflets.

---

## Repository Structure

```
neuromarketing/
├── 22109696/                  # NeuMa raw dataset (XDF + questionnaire files)
│   ├── S01.xdf … S44.xdf      # Raw EEG+ET recordings per subject (XDF format)
│   ├── S01.xlsx … S44.xlsx    # Questionnaire / product metadata per subject
│   ├── Questionnaire_Coding.xlsx
│   └── RawDataset_Info.pdf
│
├── data/
│   ├── raw/                   # Converted .mat files (per-subject EEG)
│   ├── processed/             # Preprocessed .npz files for neuma_project
│   └── processed_mg/          # Preprocessed .npz files for neurogaze
│
├── neuma_project/             # Model 1: EEG-only within-subject classifier
│   ├── config.py
│   ├── preprocess.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── main.py
│   ├── requirements.txt
│   ├── checkpoints/           # Saved best model weights per subject
│   └── results/               # Confusion matrices + final_summary.csv
│
└── neurogaze/                 # Model 2: Multimodal EEG+ET cross-subject (DANN)
    ├── config.py
    ├── preprocess.py
    ├── dataset.py
    ├── dataset_analysis.py
    ├── model.py
    ├── train.py
    ├── evaluate.py
    ├── main.py
    ├── requirements.txt
    ├── checkpoints/           # Saved best model weights per subject
    └── results/               # Confusion matrices + final_summary.csv
```

---

## The NeuMa Dataset

**Source:** [Figshare 22109696](https://figshare.com/articles/dataset/22109696)

NeuMa (Neuromarketing Multimodal) is a publicly released dataset of simultaneous EEG and eye-tracking recordings collected during a simulated online shopping task.

### Recording Setup

| Property | Details |
|---|---|
| Subjects | 44 participants (S01–S44; S04 missing from public release) |
| Task | Free browsing of 6 product leaflet pages × 24 products = **144 products per subject** |
| EEG device | DSI-24 dry-electrode headset |
| EEG channels | 21 channels (19 usable after excluding A1/A2 mastoid references) |
| EEG sampling rate | 300 Hz |
| Eye tracking | Tobii ET at 120 Hz (6 channels: lx, ly, left pupil, rx, ry, right pupil) |
| File format | XDF (Lab Streaming Layer) |

### Labels

After browsing, participants reported which products they would buy. Each product is labelled:
- **Buy = 1** — participant declared purchase intent
- **NoBuy = 0** — no purchase intent

The dataset is **heavily class-imbalanced**: roughly 1 Buy for every 7 NoBuy trials (~12–13% buy rate).

### Data Files

Each subject has:
- `SXX.xdf` — raw LSL stream (EEG + eye-tracking, synchronized)
- `SXX.xlsx` — per-product metadata and questionnaire responses
- `SXX.mat` (in `data/raw/`) — extracted EEG already cleaned, in MATLAB format with the following structure:

```
mat['SXX']
  .EEG_clean.Data     → (19, n_samples)  continuous EEG at 300 Hz
  .EEG_clean.Fs       → 300
  .EEG_clean.chans    → (19,) channel structs with .labels
  .Page1 … .Page6     → brochure page structs
    .Product1 … .Product24
      .ProductInfo.Bought  → 1 or 0  (THE LABEL)
      .EEG_segments        → (n_views, 2)  [start, end] sample pairs
```

---

## Model 1: `neuma_project` — EEG-Only Within-Subject Classifier

### Goal

Predict buy vs. no-buy from a **2-second EEG epoch** recorded when the subject first looked at each product. Trained and evaluated **per subject** (each subject gets its own model).

### Preprocessing (`preprocess.py`)

1. **Load** `.mat` file for each subject using `scipy.io.loadmat`
2. **Channel reorder** — normalise old 10-20 names (T3→T7, T4→T8, T5→P7, T6→P8) to match CONFIG order
3. **Epoch** — slice 600 samples (2 s × 300 Hz) starting from the first viewing segment onset for each product
4. **Z-score** each channel independently: `(x - mean) / std`
5. **Feature extraction** (for logging, not used in deep model):
   - Band power: theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz), gamma (30–45 Hz) × 19 channels = 76 features
   - Frontal Alpha Asymmetry (FAA): `ln(F4_alpha) − ln(F3_alpha)` = 1 feature
   - Total: **77-dimensional feature vector** per epoch
6. Save as `.npz` with keys: `epochs (N,19,600)`, `labels (N,)`, `features (N,77)`

### Model Architecture (`model.py`)

`BuyIntentModel` — lightweight CNN + Transformer, ~80K parameters.

Deliberately constrained because each subject has only ~115 training trials.

```
Input: (B, 19, 600)   — batch of z-scored EEG epochs

Block 1 — Temporal CNN
  Conv1d(19 → 40, kernel=25, pad=12)   temporal filter over 83 ms window
  BatchNorm1d + GELU
  AvgPool1d(stride=4)                  600 → 150 time steps

Block 2 — Depthwise Spatial Conv
  Conv1d(40 → 40, groups=40, k=1)      per-channel depthwise transform
  Conv1d(40 → 64, k=1)                 pointwise channel projection
  BatchNorm1d + GELU + Dropout(0.5)

Block 3 — Positional Encoding
  Prepend learnable CLS token
  Add fixed sinusoidal PE              (B, 151, 64)

Block 4 — Transformer Encoder
  2 × TransformerEncoderLayer(
      d_model=64, nhead=4, d_ff=128,
      dropout=0.5, norm_first=True     Pre-LayerNorm for stability
  )

Block 5 — Classification Head
  CLS token → LayerNorm → Dropout → Linear(64, 2)

Output: (B, 2)   raw logits [NoBuy, Buy]
```

**Why this design?**
- Temporal CNN compresses 600 → 150 steps before Transformer attention (reduces compute, keeps temporal structure)
- Depthwise-then-pointwise spatial conv mixes EEG channels efficiently (EEGNet-inspired)
- Pre-LayerNorm (`norm_first=True`) stabilises training without a warmup schedule
- CLS-token classification captures global temporal context better than mean-pooling
- High dropout (0.5) compensates for the tiny per-subject dataset size

### Training (`train.py`)

| Hyperparameter | Value | Reason |
|---|---|---|
| Optimizer | AdamW | weight_decay=1e-4 |
| Learning rate | 1e-4 | conservative for small data |
| Batch size | 16 | small batches keep gradient noise useful |
| Epochs | 80 max | |
| Early stopping | 15 epochs patience on val AUC | |
| Loss | Focal Loss (γ=2.0) + class weights | handles ~1:7 Buy:NoBuy imbalance |
| Train/val split | 80/20 per subject | |

**Focal Loss** — down-weights easy negatives so the model focuses on hard-to-classify Buy examples:

```
FL(p_t) = -alpha_t × (1 − p_t)^γ × log(p_t)
```

Combined with inverse-frequency class weights, this addresses the severe Buy/NoBuy imbalance from two complementary angles.

### Evaluation Strategy

- Never use raw accuracy (misleading under class imbalance)
- Metrics: **AUC-ROC**, **F1 (Buy class)**, **Balanced Accuracy**, **Recall (Buy)**
- Threshold tuned per subject to maximise F1 on validation set
- Output: confusion matrix PNG + `final_summary.csv`

### Results (7 subjects)

| Subject | AUC | F1 (Buy) | Bal. Acc | Recall (Buy) |
|---|---|---|---|---|
| S01 | 0.800 | 0.400 | 0.710 | 0.500 |
| S02 | 0.733 | 0.500 | 0.773 | 0.667 |
| S03 | 0.397 | 0.250 | 0.590 | 0.333 |
| S05 | 0.481 | 0.250 | 0.654 | 0.500 |
| S06 | 0.400 | 0.294 | 0.500 | 1.000 |
| S07 | 0.500 | 0.235 | 0.750 | 1.000 |
| S08 | 0.718 | 0.333 | 0.769 | 1.000 |
| **Mean** | **0.576** | **0.323** | **0.678** | **0.714** |
| **Std** | **0.157** | **0.090** | **0.095** | **0.263** |

---

## Model 2: `neurogaze` — Multimodal EEG + Eye-Tracking (DANN)

### Goal

Predict buy intent from **combined EEG + eye-tracking + consumer psychology profile**, while learning **subject-invariant** representations using Domain-Adversarial Neural Networks (DANN). Evaluated with Leave-One-Subject-Out (LOSO) cross-validation across 7 subjects.

### Why DANN?

EEG signals vary enormously between individuals (non-stationarity). A naive classifier trained on pooled subjects will largely learn to identify *who* the subject is rather than their intent. DANN forces the feature extractor to produce representations where subject identity cannot be predicted — making the learned features genuinely about cognitive state rather than individual differences.

### Preprocessing (`preprocess.py`)

- **EEG:** same channel normalisation as neuma_project; 1-second epochs (300 samples @ 300 Hz)
- **Eye Tracking:** 6 channels (lx, ly, left pupil, rx, ry, right pupil), 1-second epochs (120 samples @ 120 Hz), parsed from XDF streams
- **Profile:** 19 consumer psychology features per subject (from questionnaire: shopping frequency, brand loyalty, etc.), normalised to zero mean / unit variance
- All modalities synchronised to the same epoch onsets (product first-view)

**Data augmentation (train only):**
- EEG Gaussian noise (σ=0.03)
- ET Gaussian noise (σ=0.02)
- Circular time shift up to ±15 samples
- Random EEG channel dropout (p=0.1 per channel)

### Model Architecture (`model.py`)

`NeuroGazeModel` — three-branch multimodal encoder with Gradient Reversal Layer (GRL).

```
┌─────────────────────────────────────────────────────────────┐
│  EEG Branch   (B, 19, 300)                                  │
│   Temporal CNN  Conv1d(19→40, k=15) → BN → GELU → Pool(2)  │
│   Spatial Conv  Depthwise(40→40) → Pointwise(40→64)         │
│   CLS + SinPE + 2× Transformer → h_eeg  (B, 64)            │
├─────────────────────────────────────────────────────────────┤
│  ET Branch    (B, 6, 120)                                   │
│   Temporal CNN  Conv1d(6→16, k=7) → BN → GELU → Pool(2)    │
│   Projection    Conv1d(16→32, k=1) → BN → GELU              │
│   CLS + SinPE + 1× Transformer → h_et   (B, 32)            │
├─────────────────────────────────────────────────────────────┤
│  Profile MLP  (B, 19)                                       │
│   Linear(19→32) → GELU → Linear(32→16) → h_prof (B, 16)   │
└──────────────────────┬──────────────────────────────────────┘
                       │ Concat: (B, 112)
               Linear(112→64) → GELU → Dropout
                       │ shared_repr (B, 64)
          ┌────────────┴────────────┐
   Task Head                  Domain Head
   LayerNorm → Dropout     GRL(λ) → Linear(64→32)
   → Linear(64→2)          → GELU → Linear(32→7)
   [Buy / NoBuy logits]    [subject identity logits]
```

**Total parameters:** ~180K

### The Gradient Reversal Layer (GRL)

The GRL is an identity function during the forward pass but **negates the gradient** during backprop:

```python
# Forward: identity
output = x.clone()

# Backward: gradient reversal
grad_input = -lambda * grad_output
```

**Training objective:**

```
L_total = L_task  −  λ × L_domain
```

- The **task head** minimises buy-intent classification loss (Focal Loss)
- The **domain head** minimises subject-identity classification loss (CrossEntropy)
- The **encoder** is trained with the combined loss: it learns to classify buy-intent *while simultaneously being unable to identify which subject the data came from*

Lambda is warmed up linearly over 15 epochs (0 → 0.3) to prevent the adversary from dominating early training.

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW, lr=2e-4, weight_decay=1e-4 |
| Batch size | 32 |
| Epochs | 120 max |
| Early stopping | 25 epochs patience on val AUC |
| Task loss | Focal Loss (γ=2.0) + class weights |
| Domain loss | CrossEntropy |
| DANN λ | 0.3 (warmed up over 15 epochs) |
| Evaluation | LOSO cross-validation (7 folds) |

### Results (LOSO, 7 subjects)

| Subject | AUC | F1 (Buy) | Bal. Acc | Precision | Recall | N_Buy | N_Total |
|---|---|---|---|---|---|---|---|
| S01 | 0.576 | 0.234 | 0.655 | 0.134 | 0.917 | 12 | 129 |
| S02 | 0.599 | 0.279 | 0.639 | 0.169 | 0.800 | 15 | 128 |
| S03 | 0.558 | 0.264 | 0.612 | 0.184 | 0.467 | 15 | 143 |
| S05 | 0.694 | 0.246 | 0.773 | 0.143 | 0.875 | 8 | 136 |
| S06 | 0.549 | 0.339 | 0.610 | 0.278 | 0.435 | 23 | 144 |
| S07 | 0.610 | 0.333 | 0.612 | 0.500 | 0.250 | 12 | 124 |
| S08 | 0.692 | 0.286 | 0.612 | 0.267 | 0.308 | 13 | 143 |
| **Mean** | **0.611** | **0.283** | **0.645** | **0.239** | **0.579** | — | — |
| **Std** | **0.055** | **0.038** | **0.055** | **0.119** | **0.258** | — | — |

---

## Model Comparison

| Metric | neuma_project (EEG-only, within-subject) | neurogaze (EEG+ET+Profile, LOSO) |
|---|---|---|
| Mean AUC | 0.576 | **0.611** |
| Mean Bal. Acc | **0.678** | 0.645 |
| Mean Recall (Buy) | **0.714** | 0.579 |
| Training paradigm | Per-subject | Cross-subject (LOSO) |
| Modalities | EEG only | EEG + Eye-tracking + Profile |
| Parameters | ~80K | ~180K |

The multimodal DANN model achieves better AUC (+3.5%) while being evaluated in the strictly harder LOSO setting. The within-subject model has higher recall because it can overfit to each individual's neural patterns.

---

## Quick Start

### Setup

```bash
# Clone
git clone https://github.com/SanyamWadhwa07/NeuroMarketing.git
cd NeuroMarketing

# Create virtualenv
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies for whichever model you want to run
pip install -r neuma_project/requirements.txt
# or
pip install -r neurogaze/requirements.txt
```

### Data Preparation

Place the `.mat` files (converted from XDF using the NeuMa pipeline) in `data/raw/`:
```
data/raw/S01.mat
data/raw/S02.mat
...
```

### Run neuma_project (EEG-only)

```bash
cd neuma_project

# 1. Preprocess all subjects (creates data/processed/*.npz)
python main.py --preprocess

# 2. Train all subjects
python main.py --train

# 3. Evaluate and generate results
python main.py --evaluate

# Or run all steps at once
python main.py --all
```

### Run neurogaze (Multimodal DANN)

```bash
cd neurogaze

# 1. Preprocess (creates data/processed_mg/*.npz)
python main.py --preprocess

# 2. Train with LOSO cross-validation
python main.py --train

# 3. Evaluate
python main.py --evaluate
```

### Configuration

All hyperparameters are centralised in `config.py` in each project folder. Key parameters:

```python
# neuma_project/config.py
CONFIG = {
    'subjects':    ['S01', 'S02', 'S03', 'S05', 'S06', 'S07', 'S08'],
    'n_ch':        19,       # EEG channels
    'n_times':     600,      # 2s × 300 Hz
    'd_model':     64,       # Transformer embedding dim
    'n_heads':     4,
    'n_layers':    2,
    'dropout':     0.5,
    'focal_gamma': 2.0,
    'lr':          1e-4,
    'n_epochs':    80,
    'patience':    15,
}
```

---

## Key Design Decisions

### Why Focal Loss?

The NeuMa dataset has ~12% buy rate (1:7 imbalance). Standard cross-entropy lets the model achieve 88% accuracy by predicting NoBuy for everything — useless. Focal Loss adds a modulating factor `(1 − p_t)^γ` that down-weights correctly classified easy examples, forcing the model to focus on hard, minority-class samples.

### Why CLS Token (not mean-pooling)?

Mean-pooling averages all time steps and loses the temporal dynamics the Transformer has learned to encode. The CLS token acts as a learned global summary that attends to whatever temporal patterns are most informative for classification.

### Why Pre-LayerNorm?

Standard Post-LN Transformers (original "Attention is All You Need") can have gradient explosion or vanishing in early training. Pre-LN applies LayerNorm before each sub-layer, which keeps gradients stable throughout training — especially important here since we train for up to 120 epochs.

### Why Depthwise-Pointwise Spatial Conv?

Inspired by EEGNet (Lawhern et al., 2018). A depthwise conv processes each EEG channel independently (learning per-channel temporal patterns), then pointwise conv mixes channels. This has far fewer parameters than a full Conv1d with the same input/output channels, reducing overfitting on the tiny per-subject datasets.

### Why DANN for the Multimodal Model?

EEG is subject-non-stationary — the same cognitive state produces different waveforms in different people. Without domain adaptation, a cross-subject model memorises individual differences. The Gradient Reversal Layer adversarially forces the shared representation to be subject-agnostic, making the task classifier generalise across subjects.

---

## Dependencies

**neuma_project:**
```
torch, mne, numpy, scipy, pandas, scikit-learn, matplotlib, seaborn, tqdm, h5py
```

**neurogaze:**
```
torch>=2.0.0, numpy>=1.24.0, scipy>=1.10.0, scikit-learn>=1.3.0,
matplotlib>=3.7.0, pyxdf>=1.16.0, openpyxl>=3.1.0, tqdm>=4.65.0
```

---

## References

- NeuMa Dataset: [Figshare 22109696](https://figshare.com/articles/dataset/22109696)
- EEGNet: Lawhern et al. (2018). *EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces.* Journal of Neural Engineering.
- Focal Loss: Lin et al. (2017). *Focal Loss for Dense Object Detection.* ICCV.
- DANN: Ganin et al. (2016). *Domain-Adversarial Training of Neural Networks.* JMLR.
- Transformer: Vaswani et al. (2017). *Attention is All You Need.* NeurIPS.
