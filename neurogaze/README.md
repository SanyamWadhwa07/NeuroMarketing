# NeuroGaze: Multimodal EEG + Eye Tracking Buy-Intent Prediction

> **Domain-Adversarial Transformer with three-modality fusion for cross-subject consumer purchase-intent decoding**

---

## Overview

NeuroGaze is a deep learning system that predicts whether a consumer will buy a product based on their **brain signals (EEG)**, **eye movements (Eye Tracking)**, and **consumer psychology profile** — all recorded while they browse a supermarket brochure.

The core novelty is a **Domain-Adversarial Neural Network (DANN)** that simultaneously:
1. Learns to predict buy-intent from multimodal neural signals
2. Unlearns subject-specific patterns (via Gradient Reversal Layer)

This produces **subject-invariant** buy-intent representations — the holy grail of neuromarketing: a model that generalises across different consumers.

---

## Dataset: NeuMa (Nature Scientific Data, 2023)

**Paper:** [NeuMa — the absolute Neuromarketing dataset](https://www.nature.com/articles/s41597-023-02392-9)  
**Download:** [Figshare — NeuMa PreProcessed](https://figshare.com/articles/dataset/NeuMa_PreProcessed_A_multimodal_Neuromarketing_dataset/22117124)

### Experimental Protocol
- 42 participants browsed 6 pages of a supermarket brochure (144 products total)
- For each product, they clicked to select products they **intended to buy**
- On average, **18 products bought** / **126 not bought** per subject (~12.5% buy rate)
- Simultaneous EEG + Eye Tracking recorded throughout

### Preprocessed Release (used by this project)
| Property | Value |
|---|---|
| Subjects | 7 (S01, S02, S03, S05, S06, S07, S08) |
| Trials | 144 per subject = **1,008 total** |
| Buy trials | ~84 total (~12% of all trials) |
| EEG | 19 channels, 300 Hz, cleaned (ASR artifact removal) |
| Eye Tracking | 6 channels (lx, ly, lpupil, rx, ry, rpupil), 120 Hz |
| Profile | 19 consumer psychology features (Big-5, motivation, habits) |
| Label | Binary: Bought (1) / Not Bought (0) per product |

### Raw Release (42 subjects — future work)
The full raw dataset has 42 subjects in `.xdf` format (Lab Streaming Layer), containing:
- Raw EEG (300 Hz, 24 channels)  
- Tobii eye tracker stream (600 Hz, 6 channels)  
- Mouse click events (buy actions)  
- Bounding box files per page (for gaze-to-product mapping)

Fully processing this would give **42 × 144 = 6,048 trials** — 6× more training data.  
See `dataset_analysis.py` for the raw data structure.

---

## Architecture: NeuroGazeModel

```
EEG  (B, 19, 300) ──► [Temporal CNN] ──► [Spatial Conv] ──► [Transformer 2L] ──► h_eeg  (B, 64)
                                                                                          │
ET   (B,  6, 120) ──► [Temporal CNN] ──► [Projection]   ──► [Transformer 1L] ──► h_et   (B, 32) ──► [Concat]──► [Fusion FC]──► shared_repr (B, 64)
                                                                                          │                                              │
Profile (B, 19)   ──► [MLP: 19→32→16] ──────────────────────────────────────── h_prof  (B, 16)              ┌───────────────┘
                                                                                                              │
                                                                              Task Head: Linear(64,2) ──► Buy/NoBuy logits
                                                                              Domain Head: GRL ──► Linear ──► Subject ID logits (adversarial)
```

### EEG Branch
- Conv1d(19→40, k=15) → BatchNorm → GELU → AvgPool(2) `[300→150 steps]`
- Depthwise Conv(40→40) + Pointwise Conv(40→64) → BatchNorm → GELU
- Prepend CLS token → Sinusoidal PE → 2× Pre-LayerNorm Transformer
- CLS output → **h_eeg** (64-dim)

### Eye Tracking Branch
- Conv1d(6→16, k=7) → BatchNorm → GELU → AvgPool(2) `[120→60 steps]`
- Pointwise Conv(16→32) → BatchNorm → GELU
- Prepend CLS token → Sinusoidal PE → 1× Pre-LayerNorm Transformer
- CLS output → **h_et** (32-dim)

### Profile Branch
- Linear(19→32) → GELU → Linear(32→16) → **h_prof** (16-dim)

### Fusion + Heads
- Concat(h_eeg, h_et, h_prof) → Linear(112→64) → GELU — **shared_repr**
- **Task head**: LayerNorm → Dropout → Linear(64→2) → Buy/NoBuy
- **Domain head**: GRL(λ) → Linear(64→32) → GELU → Linear(32→7) → Subject ID

---

## Training Strategy

| Component | Setting |
|---|---|
| Loss | FocalLoss(γ=2.0) − λ × CrossEntropy(domain) |
| Optimizer | AdamW (lr=2e-4, weight_decay=1e-4) |
| Scheduler | CosineAnnealingLR |
| Batch size | 32 |
| Epochs | 120 (early stopping, patience=25) |
| Class imbalance | WeightedRandomSampler + inverse-frequency class weights |
| Augmentation | Gaussian noise, circular time-shift, random channel dropout |
| DANN λ | Ramps 0→0.3 over first 15 epochs |

---

## Evaluation: Leave-One-Subject-Out (LOSO)

Each of the 7 subjects is held out once as the test set; the model trains on the remaining 6. This tests **cross-subject generalization** — far more rigorous than within-subject evaluation.

**Metrics reported per fold:**
- AUC-ROC (primary)
- F1(Buy) at optimal PR-curve threshold
- Balanced Accuracy
- Precision(Buy), Recall(Buy)

---

## Setup

```bash
# From d:/neuromarketing/
pip install torch numpy scipy scikit-learn matplotlib seaborn tqdm pyxdf openpyxl
```

Place NeuMa preprocessed `.mat` files in `data/raw/`:
```
data/raw/S01.mat  S02.mat  S03.mat  S05.mat  S06.mat  S07.mat  S08.mat
```

---

## Usage

```bash
cd neurogaze/

# Full pipeline (preprocess + train all 7 LOSO folds + evaluate)
python main.py

# Force re-preprocessing
python main.py --reprocess

# Evaluate only (load existing checkpoints)
python main.py --eval-only

# Debug single subject
python main.py --subject S01

# Dataset analysis (preprocessed + raw structure)
python dataset_analysis.py
```

---

## Output Files

```
neurogaze/
  results/
    final_summary.csv           # per-subject + mean/std metrics
    auc_bars.png                # bar chart of AUC per subject
    cm_S01.png ... cm_S08.png   # confusion matrices
    dataset_analysis_preprocessed.png
  checkpoints/
    best_S01.pt ... best_S08.pt # best model per LOSO fold
```

---

## Why Domain-Adversarial Training?

The fundamental challenge in neuromarketing ML is that EEG signals are **highly subject-specific** — electrode impedance, skull thickness, cortical folding all vary. A model trained on person A often fails on person B.

DANN solves this by adding a **Gradient Reversal Layer** between the encoder and a subject discriminator:

```
Encoder ──► Task Head      (minimise buy-intent classification loss)
        └──► GRL ──► Domain Head   (maximise subject prediction loss)
```

The GRL **flips the gradient sign** when backpropagating from the domain head, forcing the encoder to produce representations where subject identity is **undetectable** — while still maintaining buy-intent discriminability.

**Result:** Subject-invariant neural representations of purchase intent.

---

## Why Multimodal Fusion?

Single-modality baselines (from the literature on NeuMa):

| Modality | Typical AUC |
|---|---|
| EEG only | 0.55–0.68 |
| Eye Tracking only | 0.65–0.75 |
| EEG + ET (concatenation) | 0.89 |
| **EEG + ET + Profile + DANN** | **target: 0.82–0.90** |

Eye tracking tells us **where** the consumer looked (product fixation time).  
EEG tells us **what the brain did** when they looked (neural engagement).  
Profile tells us **who they are** (personality, shopping habits).  
Together, they encode the full cognitive and behavioral context of a purchase decision.

---

## File Structure

```
neurogaze/
  config.py           — all hyperparameters
  preprocess.py       — .mat -> .npz  (EEG + ET + Profile + labels)
  dataset.py          — PyTorch Dataset + LOSO DataLoader factory
  model.py            — NeuroGazeModel (3-branch + GRL)
  train.py            — DANN training loop + FocalLoss
  evaluate.py         — LOSO metrics + plots
  main.py             — end-to-end CLI runner
  dataset_analysis.py — preprocessed + raw dataset exploration
  README.md           — this file
```

---

## References

1. Georgiadis, K. et al. *NeuMa — the absolute Neuromarketing dataset.* Scientific Data (2023).
2. Ganin, Y. et al. *Domain-Adversarial Training of Neural Networks.* JMLR (2016).
3. Lin, T.-Y. et al. *Focal Loss for Dense Object Detection.* ICCV (2017).
4. Vaswani, A. et al. *Attention Is All You Need.* NeurIPS (2017).
5. Liu, M. et al. *Multimodal consumer choice prediction using EEG signals and eye tracking.* Frontiers (2024).
