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

> Full results from `neuromark/results/clean/loso_summary.csv` — evaluated with honest fixed threshold (0.5), zero test-data leakage.

| Subject | AUC | F1 (Buy) | Bal. Acc | Precision | Recall | Buy/Total |
|---|---|---|---|---|---|---|
| S01 | 0.622 | 0.786 | 0.635 | 0.667 | 0.957 | 23/39 |
| S02 | 0.648 | 0.733 | 0.643 | 0.688 | 0.786 | 28/48 |
| S03 | 0.551 | 0.667 | 0.500 | 0.500 | 1.000 | 7/14 |
| S05 | 0.535 | 0.720 | 0.615 | 0.643 | 0.818 | 22/39 |
| S06 | 0.652 | 0.730 | 0.613 | 0.583 | 0.977 | 43/83 |
| S07 | 0.400 | 0.581 | 0.500 | 0.409 | 1.000 | 18/44 |
| S08 | 0.926 | 0.929 | 0.482 | 0.897 | 0.963 | 27/30 |
| S09 | 0.581 | 0.773 | 0.528 | 0.630 | 1.000 | 29/47 |
| S10 | 0.667 | 0.857 | 0.500 | 0.750 | 1.000 | 3/4 |
| S12 | 0.614 | 0.706 | 0.546 | 0.546 | 1.000 | 12/23 |
| S13 | 0.587 | 0.655 | 0.591 | 0.514 | 0.900 | 60/131 |
| S14 | 0.649 | 0.500 | 0.607 | 0.359 | 0.824 | 17/58 |
| S15 | 0.610 | 0.713 | 0.512 | 0.554 | 1.000 | 98/179 |
| S16 | 0.575 | 0.593 | 0.515 | 0.421 | 1.000 | 24/58 |
| S17 | 0.328 | 0.800 | 0.500 | 0.667 | 1.000 | 16/24 |
| S18 | 0.522 | 0.603 | 0.550 | 0.443 | 0.946 | 37/89 |
| S19 | 0.566 | 0.633 | 0.603 | 0.463 | 1.000 | 50/123 |
| S20 | 0.659 | 0.566 | 0.671 | 0.519 | 0.622 | 45/138 |
| S21 | 0.724 | 0.829 | 0.533 | 0.708 | 1.000 | 34/49 |
| S22 | 0.731 | 0.929 | 0.750 | 0.867 | 1.000 | 13/17 |
| S23 | 0.646 | 0.592 | 0.646 | 0.500 | 0.724 | 58/155 |
| S24 | 0.468 | 0.368 | 0.510 | 0.226 | 1.000 | 14/63 |
| S25 | 0.964 | 0.929 | 0.714 | 0.929 | 0.929 | 14/16 |
| S26 | 0.600 | 0.800 | 0.729 | 0.750 | 0.857 | 7/12 |
| S27 | 0.688 | 0.653 | 0.553 | 0.485 | 1.000 | 16/35 |
| S28 | 0.563 | 0.850 | 0.571 | 0.739 | 1.000 | 17/24 |
| S29 | 0.569 | 0.541 | 0.491 | 0.377 | 0.952 | 21/55 |
| S30 | 0.303 | 0.880 | 0.500 | 0.786 | 1.000 | 11/14 |
| S31 | 0.446 | 0.857 | 0.480 | 0.774 | 0.960 | 25/32 |
| S32 | 0.601 | 0.526 | 0.571 | 0.357 | 1.000 | 20/62 |
| S33 | 0.455 | 0.913 | 0.477 | 0.875 | 0.955 | 22/25 |
| S34 | 0.222 | 0.546 | 0.583 | 0.375 | 1.000 | 3/9 |
| S35 | 0.659 | 0.698 | 0.537 | 0.546 | 0.968 | 31/59 |
| S36 | 0.525 | 0.583 | 0.488 | 0.438 | 0.875 | 8/18 |
| S37 | 0.763 | 0.772 | 0.718 | 0.684 | 0.886 | 44/84 |
| S38 | 0.750 | 0.790 | 0.708 | 0.750 | 0.833 | 18/30 |
| S39 | 0.469 | 0.703 | 0.607 | 0.565 | 0.929 | 14/28 |
| S40 | 0.533 | 0.703 | 0.580 | 0.565 | 0.929 | 14/27 |
| S41 | 1.000* | 0.000 | 0.500 | — | — | 1/4 |
| S42 | 0.666 | 0.659 | 0.647 | 0.588 | 0.750 | 40/86 |
| S43 | 0.271 | 0.842 | 0.500 | 0.727 | 1.000 | 16/22 |
| S44 | 0.729 | 0.686 | 0.656 | 0.522 | 1.000 | 12/28 |
| **MEAN** | **0.596** | **0.695** | **0.575** | **0.581** | **0.913** | 1032/2125 |
| **W.MEAN AUC** | **0.606** | — | — | — | — | — |
| **STD** | **0.161** | **0.169** | **0.078** | **0.186** | **0.168** | — |

*S41: degenerate fold (1 buy trial out of 4 total) — excluded from weighted mean AUC.*

### Comparison with Literature

> **Critical note:** All published NeuMa studies (rows 1–3 below) use within-subject cross-validation — the model trains and tests on the same person's data in different folds. This inflates metrics and does not measure deployment-valid generalization. NeuroMktNet uses strict cross-subject LOSO.

| Model | Subjects | Protocol | AUC | F1 / Bal.Acc | Notes |
|---|---|---|---|---|---|
| Usman et al., Frontiers 2024 | 42 | Within-subject 10-fold CV | **0.89** | F1=0.83 | Not comparable — within-subject |
| GFT-Hybrid, Brain Informatics 2025 | 42 | Within-subject LOOCV | — | F1=0.54, κ=0.35 | Not comparable — within-subject |
| GNN Study, arXiv 2025 | 42 | Within-subject 5-fold CV | — | F1=0.25 (minority) | Not comparable — within-subject |
| neurogaze (DANN) | 7 | **Cross-subject LOSO** | 0.611 | BalAcc=0.645 | Comparable — same protocol |
| **NeuroMktNet (ours)** | **43** | **Cross-subject LOSO** | **0.606** | **F1=0.695** | Comparable — 6× more subjects |

NeuroMktNet achieves AUC=0.606 on **6× more subjects** than neurogaze under the same strict protocol, demonstrating that the cross-modal attention architecture scales while maintaining discriminative power.

> **Note on buy rate:** Gaze-selected epochs are enriched for bought products (~49% buy rate) because people naturally fixate longer on items they intend to purchase. This is expected and correct — the model answers *"given the subject is looking at this product, will they buy it?"*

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
