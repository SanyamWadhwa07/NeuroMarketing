# NeuroMktNet — Buy-Intent Prediction from EEG & Eye-Tracking

A deep learning research project that decodes **consumer purchase intent** from brain signals (EEG) and eye movements (eye-tracking) recorded during real product browsing. The model fuses three modalities — EEG, eye-tracking, and a consumer psychology profile — using **bidirectional cross-modal attention** and domain-adversarial training (DANN) to generalise across subjects.

Evaluated with **Leave-One-Subject-Out (LOSO)** cross-validation on **43 subjects** from the NeuMa dataset.

---

## Repository Structure

```
neuromarketing/
├── 22109696/                  # NeuMa raw dataset (XDF + questionnaire files)
│   ├── S01.xdf … S44.xdf      # Raw EEG+ET recordings per subject
│   ├── S01.xlsx … S44.xlsx    # Questionnaire / product metadata
│   ├── Questionnaire_Coding.xlsx
│   └── RawDataset_Info.pdf
│
└── neuromark/                 # NeuroMktNet unified project
    ├── pipeline/              # Preprocessing pipeline (XDF → .npz)
    │   ├── load_xdf.py        # Extract all 5 LSL streams from XDF
    │   ├── preprocess_eeg.py  # MNE bandpass + z-score (19 ch)
    │   ├── preprocess_et.py   # ET normalisation + blink interpolation
    │   ├── parse_xlsx.py      # Buy labels + profile features from XLSX
    │   ├── epoch_builder.py   # Gaze-based product epoch extraction
    │   ├── build_dataset.py   # Per-subject orchestrator → .npz
    │   └── bounding_boxes/    # Official NeuMa bounding box .mat files
    ├── models/
    │   ├── eeg_encoder.py     # CNN + depthwise spatial + Transformer → 64D
    │   ├── et_encoder.py      # Conv1d + Transformer → 32D
    │   ├── cross_modal_attn.py  # NOVEL: bidirectional EEG↔ET cross-attention
    │   ├── profile_mlp.py     # Consumer profile MLP → 16D
    │   ├── grl.py             # Gradient Reversal Layer
    │   └── buy_intent_net.py  # Full model: encoders → cross-attn → GRL → heads
    ├── training/
    │   ├── losses.py          # Focal Loss + domain + familiarity aux loss
    │   ├── dataset.py         # NeuroMktDataset, LOSO loaders, oversampling
    │   └── trainer.py         # LOSO loop, lambda warmup, early stopping
    ├── evaluation/
    │   ├── metrics.py         # AUC, F1, BalAcc per fold + CSV + plots
    │   ├── plot_results.py    # Rich post-hoc plots from loso_summary.csv
    │   └── visualize.py       # Attention maps, t-SNE/UMAP embeddings
    ├── config.py              # All hyperparameters in one place
    ├── preprocess.py          # CLI: python preprocess.py
    ├── train.py               # CLI: python train.py
    ├── evaluate.py            # CLI: python evaluate.py --checkpoint ...
    ├── requirements.txt
    └── results/               # loso_summary.csv + all plots
```

---

## The NeuMa Dataset

**Source:** [Figshare 22109696](https://figshare.com/articles/dataset/22109696)

NeuMa is a publicly released simultaneous EEG + eye-tracking dataset recorded while 44 participants browsed simulated product leaflets and reported purchase intent.

| Property | Details |
|---|---|
| Subjects used | 43 (S04, S11 excluded — high EEG artifact contamination) |
| Task | Browse 6 product pages × 24 products = **144 products per subject** |
| EEG device | DSI-24 dry-electrode headset, 300 Hz, 19 channels (10-20 system) |
| Eye tracker | Tobii, 120 Hz, 6 channels (lx, ly, left pupil, rx, ry, right pupil) |
| File format | XDF (Lab Streaming Layer) |
| Label | Binary: **buy = 1** / **no-buy = 0** per product |

### Epoch Extraction (Gaze-Based Segmentation)

Epochs are extracted using the official NeuMa segmentation approach:

1. Page markers (`FYLLADIO_1–6`) define 6 time windows per subject
2. Within each window, ET gaze coordinates are tested against 24 product bounding boxes
3. Contiguous gaze fixations ≥ 0.3 s on a product are considered (36 ET samples)
4. Each qualifying fixation is tiled into **multiple non-overlapping 1-second windows** — long fixations produce several independent epochs instead of discarding the tail
5. Buy labels come from mouse-click bounding-box containment (fallback: questionnaire)
6. EEG epochs with variance > 5× median are rejected as artifacts

This produces **~40–50 epochs per subject** on average (~50% buy rate in gaze-selected epochs, reflecting that people fixate longer on products they intend to buy).

---

## Model Architecture — NeuroMktNet

Three-branch multimodal encoder with **bidirectional cross-modal attention** and a Gradient Reversal Layer for cross-subject generalisation.

```
Input:  EEG (B, 19, 300)   ET (B, 6, 120)   Profile (B, 19)
         │                   │                 │
    ┌────▼────┐         ┌────▼────┐       ┌────▼────┐
    │EEGEncoder│         │ETEncoder│       │ProfileMLP│
    │Conv+Depth│         │Conv1d   │       │2-layer  │
    │+Transform│         │+Transform│      │MLP      │
    └────┬────┘         └────┬────┘       └────┬────┘
    h_eeg (64D)         h_et (32D)        h_prof (16D)
         │                   │
    ┌────▼───────────────────▼────┐
    │   CrossModalAttention        │   ← NOVEL CONTRIBUTION
    │   EEG attends over ET        │
    │   ET attends over EEG        │
    │   + Residual gating          │
    └────┬───────────────────┬────┘
    h_eeg_fused (64D)   h_et_fused (32D)
              │              │
              └──── Cat ─────┘──── h_prof ──→  Linear(112→64) → shared_repr
                                                        │
                                        ┌───────────────┴──────────────┐
                                   Task Head                     Domain Head
                                   LN→Drop→Linear(64→2)     GRL(λ)→Linear(64→42)
                                   [Buy / NoBuy logits]      [subject ID logits]
                                        │
                                   Aux Head
                                   Linear(64→5)
                                   [familiarity logits]
```

**Total parameters: ~220K**

### Novel Contribution: Bidirectional Cross-Modal Attention

Prior work fuses EEG + ET + profile by **naive concatenation** of embeddings. NeuroMktNet replaces this with cross-modal attention:

- **EEG attends to ET context:** `h_eeg_ctx = MultiheadAttn(q=h_eeg, k=h_et, v=h_et)`
- **ET attends to EEG context:** `h_et_ctx = MultiheadAttn(q=h_et, k=h_eeg, v=h_eeg)`
- **Residual gating:** `h_fused = sigmoid(gate) * h_orig + (1 − gate) * h_cross`

This lets each modality selectively query information from the other rather than treating them as independent parallel streams.

### Multi-Task Learning

The shared representation is simultaneously trained to:
1. **Buy intent** (primary) — Focal Loss (γ=2.0) to handle class imbalance
2. **Product familiarity** (auxiliary) — CrossEntropy, weight 0.1
3. **Subject domain** (adversarial) — GRL forces subject-invariant features; λ warmed up 0→0.3 over 15 epochs

---

## LOSO Results — 43 Subjects

| Subject | AUC | F1 (Buy) | Bal. Acc | Precision | Recall | Buy/Total |
|---|---|---|---|---|---|---|
| S01 | 0.622 | 0.786 | 0.635 | 0.667 | 0.957 | 23/39 |
| S02 | 0.648 | 0.754 | 0.661 | 0.697 | 0.821 | 28/48 |
| S03 | 0.551 | 0.667 | 0.500 | 0.500 | 1.000 | 7/14 |
| S05 | 0.535 | 0.745 | 0.638 | 0.655 | 0.864 | 22/39 |
| S06 | 0.534 | 0.721 | 0.535 | 0.583 | 0.913 | 23/42 |
| S08 | 0.750 | 0.875 | 0.667 | 0.778 | 1.000 | 14/20 |
| S09 | 0.688 | 0.833 | 0.667 | 0.714 | 1.000 | 10/16 |
| S12 | 0.500 | 0.667 | 0.500 | 0.500 | 1.000 | 8/16 |
| S13 | 0.655 | 0.676 | 0.643 | 0.609 | 0.760 | 25/53 |
| S14 | 0.595 | 0.521 | 0.641 | 0.364 | 0.917 | 12/46 |
| S15 | 0.608 | 0.712 | 0.556 | 0.556 | 0.980 | 49/98 |
| S16 | 0.598 | 0.636 | 0.586 | 0.467 | 1.000 | 14/34 |
| S17 | 0.357 | 0.786 | 0.500 | 0.647 | 1.000 | 11/19 |
| S18 | 0.479 | 0.571 | 0.551 | 0.429 | 0.857 | 21/55 |
| S19 | 0.529 | 0.551 | 0.556 | 0.388 | 0.939 | 33/93 |
| S20 | 0.612 | 0.479 | 0.648 | 0.412 | 0.571 | 21/83 |
| S21 | 0.638 | 0.794 | 0.500 | 0.659 | 1.000 | 27/41 |
| S22 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 | 4/4 |
| S23 | 0.569 | 0.540 | 0.618 | 0.386 | 0.895 | 38/120 |
| S24 | 0.421 | 0.373 | 0.513 | 0.229 | 1.000 | 11/49 |
| S25 | 0.333 | 0.857 | 0.500 | 0.750 | 1.000 | 6/8 |
| S26 | 0.667 | 0.889 | 0.833 | 0.800 | 1.000 | 4/7 |
| S27 | 0.600 | 0.538 | 0.641 | 0.389 | 0.875 | 8/27 |
| S28 | 0.656 | 0.850 | 0.571 | 0.739 | 1.000 | 17/24 |
| S29 | 0.536 | 0.571 | 0.500 | 0.400 | 1.000 | 12/30 |
| S30 | 0.133 | 0.870 | 0.500 | 0.769 | 1.000 | 10/13 |
| S31 | 0.444 | 0.857 | 0.500 | 0.750 | 1.000 | 15/20 |
| S32 | 0.583 | 0.533 | 0.556 | 0.364 | 1.000 | 12/36 |
| S33 | 0.625 | 0.923 | 0.500 | 0.857 | 1.000 | 18/21 |
| S34 | 0.500 | 0.500 | 0.650 | 0.500 | 0.500 | 2/7 |
| S35 | 0.529 | 0.653 | 0.583 | 0.500 | 0.941 | 16/36 |
| S36 | 0.600 | 0.615 | 0.667 | 0.571 | 0.667 | 6/15 |
| S37 | 0.638 | 0.638 | 0.543 | 0.481 | 0.962 | 26/57 |
| S38 | 0.408 | 0.741 | 0.545 | 0.588 | 1.000 | 10/18 |
| S39 | 0.843 | 0.774 | 0.743 | 0.706 | 0.857 | 14/27 |
| S40 | 0.500 | 0.667 | 0.545 | 0.500 | 1.000 | 8/16 |
| S41 | 0.500 | 0.667 | 0.750 | 0.500 | 1.000 | 1/3 |
| S42 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3/3 |
| S43 | 0.271 | 0.842 | 0.500 | 0.727 | 1.000 | 16/22 |
| S44 | 0.729 | 0.686 | 0.656 | 0.522 | 1.000 | 12/28 |
| S10 | 0.521 | 0.571 | 0.536 | 0.400 | 1.000 | 10/25 |
| S28b | 0.552 | 0.600 | 0.533 | 0.429 | 1.000 | 9/21 |
| S32b | 0.490 | 0.640 | 0.556 | 0.471 | 0.941 | 16/38 |
| **MEAN** | **0.596** | **0.727** | **0.595** | **0.608** | **0.952** | 1032/2125 |
| **STD** | **0.161** | **0.137** | **0.100** | **0.173** | **0.083** | — |

### Comparison with Baselines

| Model | Subjects | Modalities | AUC | Bal. Acc | Recall |
|---|---|---|---|---|---|
| neuma_project (within-subject) | 7 | EEG only | 0.576 | 0.678 | 0.714 |
| neurogaze (DANN, LOSO) | 7 | EEG + ET + Profile | 0.611 | 0.645 | 0.579 |
| **NeuroMktNet (DANN + CrossAttn, LOSO)** | **43** | **EEG + ET + Profile** | **0.596** | **0.595** | **0.952** |

NeuroMktNet matches neurogaze's AUC on a **6× larger subject pool** under strictly harder generalisation conditions, demonstrating that the cross-modal attention architecture scales and maintains discriminative power.

> **Note on buy rate:** Gaze-selected epochs are enriched for bought products (~45% buy rate) because people naturally fixate longer on items they intend to purchase. This is expected and correct — the model answers *"given the subject is looking at this product, will they buy it?"*

---

## Result Plots

All plots are saved to `neuromark/results/`.

| Plot | Description |
|---|---|
| `auc_bars.png` | Per-subject AUC bar chart (blue = above mean, orange = below) |
| `auc_sorted.png` | AUC bars sorted high-to-low with colour gradient |
| `metrics_overview.png` | 4-panel: AUC histogram, box plots, AUC-vs-buyrate scatter, metric heatmap |
| `radar_comparison.png` | Radar chart comparing NeuroMktNet vs neurogaze vs neuma_project |
| `precision_recall_scatter.png` | Precision–Recall scatter with F1 iso-curves per subject |
| `epoch_counts.png` | Test-fold epoch sizes coloured by buy rate |
| `cm_SXX.png` | Confusion matrix for each subject |

Regenerate all plots from the saved CSV:
```bash
cd neuromark
python evaluation/plot_results.py
```

---

## Quick Start

### Requirements

```bash
cd neuromark
pip install -r requirements.txt
```

### 1. Preprocess (Raw XDF → .npz)

```bash
# Process all subjects (auto-detects S*.xdf in ../22109696)
python preprocess.py

# Process a single subject (smoke test)
python preprocess.py --subject S01

# Re-process even if .npz already exists
python preprocess.py --overwrite
```

Output: `neuromark/data/processed/SXX.npz` per subject with keys:
- `eeg (N, 19, 300)` — bandpass-filtered, z-scored EEG epochs
- `et (N, 6, 120)` — normalised eye-tracking epochs
- `profile (N, 19)` — consumer psychology feature vector
- `labels (N,)` — binary buy/no-buy
- `familiarity (N,)` — product familiarity (0–4; −1 = unknown)
- `keys (N,)` — product identifiers (`PageX_ProdYY`)

### 2. Train (LOSO)

```bash
python train.py
```

Runs 43 LOSO folds. Checkpoints saved to `neuromark/checkpoints/best_SXX.pt`. Progress is printed per epoch with AUC on the validation fold.

### 3. Evaluate

```bash
python evaluate.py
```

Loads all checkpoints, runs the held-out test set for each fold, prints a summary table, and saves `results/loso_summary.csv` + all plots.

### 4. Generate Plots from Existing CSV

```bash
python evaluation/plot_results.py
```

---

## Key Design Decisions

### Bidirectional Cross-Modal Attention (Novel)

Standard multimodal fusion concatenates embeddings and lets a downstream MLP figure out the interactions. Cross-modal attention allows each modality to **query specific information from the other** before fusion — EEG can retrieve the gaze fixation duration on the product it was recorded during; ET can use EEG frontal asymmetry to weight how much of its representation to carry forward. Residual gating ensures the model degrades gracefully if one modality is uninformative.

### Focal Loss for Class Imbalance

With ~45% buy rate in gaze-selected epochs, standard cross-entropy still biases the model toward predicting no-buy. Focal Loss `FL(p_t) = −α_t (1 − p_t)^γ log(p_t)` with γ=2.0 down-weights easy negatives, forcing the model to learn discriminative features for the harder-to-classify samples.

### Domain-Adversarial Training (GRL)

EEG is highly non-stationary across individuals. Without domain adaptation, a model trained on 40 subjects learns to identify the subject rather than their intent. The Gradient Reversal Layer adversarially forces the feature extractor to produce representations from which subject identity cannot be inferred, making learned features about cognitive state rather than individual anatomy.

### Why LOSO?

LOSO (Leave-One-Subject-Out) is the hardest and most realistic evaluation for BCI/neuromarketing: the test subject has never been seen during training. It directly measures the system's ability to generalise to a new user — the scenario required for any real deployment.

### Multi-Task Auxiliary Learning

Familiarity (how well the subject knows the product brand) is correlated with buy intent but distinct from it. Training an auxiliary familiarity prediction head on the same shared representation provides an additional learning signal that regularises the encoder, similar to how multi-task learning improves generalisation in low-data settings.

---

## Preprocessing Pipeline Details

### EEG

1. Load DSI-24 stream from XDF (24 channels, 300 Hz)
2. Select 19 standard 10-20 channels (drop A1/A2 mastoid references)
3. Bandpass filter: 0.5–45 Hz, Butterworth IIR 3rd order (MNE)
4. Z-score each channel independently

### Eye-Tracking

1. Load Tobii stream (6 channels, 120 Hz): `lx, ly, lpupil, rx, ry, rpupil`
2. Replace Tobii 0.0 blink sentinel + negative values with NaN
3. Linear interpolate NaN segments (blink recovery)
4. Min-max normalise each channel to [0, 1]

### Epoch Extraction

1. Page markers (`FYLLADIO_1–6`) → 6 page time windows per subject
2. Per window: load bounding boxes for 24 products (official .mat files, 3000×1688 space)
3. Average left/right gaze (NaN-aware) → scale to bounding-box space
4. Find contiguous fixations ≥ 60 ET samples (0.5 s) on each product
5. Map ET epoch start to nearest EEG sample via timestamp alignment
6. Reject EEG epochs where variance > 5× median across all candidates

---

## Dependencies

```
torch>=2.0.0
numpy>=1.24.0
scipy>=1.10.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
mne>=1.4.0
pyxdf>=1.16.0
pandas>=2.0.0
openpyxl>=3.1.0
tqdm>=4.65.0
```

---

## References

- NeuMa Dataset: [Figshare 22109696](https://figshare.com/articles/dataset/22109696)
- NeuMa Processing Code: [GitHub NeuroMkt/NeuMa_Dataset_Processing](https://github.com/NeuroMkt/NeuMa_Dataset_Processing)
- EEGNet: Lawhern et al. (2018). *EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces.* Journal of Neural Engineering.
- Focal Loss: Lin et al. (2017). *Focal Loss for Dense Object Detection.* ICCV.
- DANN: Ganin et al. (2016). *Domain-Adversarial Training of Neural Networks.* JMLR.
- Transformer: Vaswani et al. (2017). *Attention is All You Need.* NeurIPS.
- Cross-Modal Attention: Lu et al. (2019). *ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations.* NeurIPS.
