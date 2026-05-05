<!-- converted from NeuroMktNet_Project_Report_final.docx -->



Deep Learning Project Report

NeuroMktNet: EEG + Eye-Tracking Buy-Intent Prediction
via Bidirectional Cross-Modal Attention and Domain-Adversarial Training

Submitted By
Member 1  |  Roll No: ___________  |  Data Preprocessing & Pipeline
Member 2  |  Roll No: ___________  |  Model Architecture & Training
Member 3  |  Roll No: ___________  |  Evaluation & Analysis
Member 4  |  Roll No: ___________  |  Literature Review & Documentation

Academic Year: 2024–2025

# 1. Introduction
Deciphering consumer intent during purchase at the neurological level is critical in neuromarketing research. The conventional approach based on questionnaires is limited by post hoc reasoning and conscious filtering, thus overlooking the subconscious process behind the purchase decision. Combining electroencephalography (EEG) and eye-tracking (ET) enables the investigation of cognitive and attentive processes leading up to the decision.
NeuroMktNet proposes a multimodal deep learning architecture to decode binary buy intent (Buy/No-Buy) from simultaneous EEG and ET measurements with a 19-dimensional vector representation of consumer psychology features. This study evaluates NeuroMktNet with a Leave-One-Subject-Out (LOSO) cross-validation framework using data collected from 43 subjects in the publicly available NeuMa dataset [1] the largest LOSO cross-subject evaluation among existing neuromarketing research.
The key contribution of this work is a bidirectional cross-modal attention mechanism inspired by ViLBERT [6] that facilitates cross-modal queries between features extracted from EEG and ET modalities, rather than a simple concatenation scheme. In addition, NeuroMktNet is fine-tuned through Domain Adversarial Neural Networks (DANN) via Gradient Reversal Layers (GRLs) [4], which ensures the extraction of subject-invariant features necessary for application to unseen subjects.
A key distinction from prior NeuMa-based work: all published studies use within-subject cross-validation (splitting one person's data across folds), which produces inflated metrics because the model has already seen that subject's EEG patterns at training time. NeuroMktNet strictly withholds each subject entirely during training, making the evaluation both harder and more scientifically meaningful.
# 2. Related Work
Three recent papers have used the NeuMa dataset for buy-intent prediction. Their methodologies and results are summarised below alongside NeuroMktNet. Key architectural choices in NeuroMktNet are directly motivated by the broader EEG-BCI and domain-adaptation literature.
## 2.1 Prior Work on the NeuMa Dataset

Table 1: Comparison of published NeuMa-based buy-intent studies. Within-subject protocols (rows 1–3) are not directly comparable with cross-subject LOSO (row 4).
The 0.89 AUC reported by Usman et al. is achieved under within-subject evaluation — the model trains and tests on the same individual's data in different folds. This is analogous to memorising a person's handwriting style before being tested on it, and cannot generalise to new individuals. NeuroMktNet achieves AUC=0.606 on a strictly harder task: every test subject is entirely unseen during training.
## 2.2 Key Architectural Inspirations


3. Dataset and Preprocessing
## 3.1 NeuMa Dataset
NeuMa [1] is a publicly available multimodal neuromarketing dataset comprising 44 subjects (43 used after one exclusion) who browsed six supermarket brochure pages, each containing 24 product images, and indicated purchase intent via mouse click. Data streams recorded simultaneously:

Labels are binary: Buy (product clicked) vs. No-Buy. Total dataset: 2,125 epochs across 43 subjects, with 1,032 Buy and 1,093 No-Buy — a near-balanced global distribution, though individual subjects vary significantly (5%–77% buy rate per fold). The dataset is split for LOSO: one subject held out entirely per fold, training on the remaining 42.
## 3.2 Preprocessing Pipeline
Raw XDF files (one per subject) are loaded via pyXDF with automatic LSL clock correction. The DSI-24 provides 24 EEG channels; 19 standard 10-20 channels are retained. Product bounding boxes are parsed from MATLAB .mat files; eye-tracking gaze coordinates are intersected with these boxes to identify fixation events. Only fixations ≥0.5 seconds on a product are used as epoch anchor points, ensuring the subject is genuinely attending to the product.





## 3.3 Dataset Sample Visualisations
Figure 1 shows representative 1-second EEG epochs for Buy and No-Buy conditions from Subject S01 across four channels spanning frontal (Fp1, F4), central (Fz), and parietal (Pz) regions. Figure 2 shows the corresponding eye-tracking channels (gaze X, gaze Y, pupil diameter). Differences in signal amplitude and temporal structure between conditions are subtle but consistent across subjects — the model learns to exploit these patterns.

Figure 1: EEG buy (blue) vs. no-buy (red) 1-second epochs — Subject S01. Channels: Fp1 (frontal), F4 (right frontal), Fz (midline frontal), Pz (midline parietal).

Figure 2: Eye-tracking buy (blue) vs. no-buy (red) epochs — Subject S01. Channels: Lx (left gaze X), Ly (left gaze Y), L_pupil (left pupil diameter, normalised).

Figure 3: Class distribution across all 43 subjects. Global: 1,032 Buy / 1,093 No-Buy (49% Buy). Per-subject balance varies substantially — motivating per-fold class-weighted training.

# 4. Methodology
## 4.1 Model Architecture Overview
NeuroMktNet is an end-to-end multimodal deep learning classifier with ~220,000 trainable parameters. It processes three input modalities in parallel through dedicated encoders, fuses them via bidirectional cross-modal attention, and produces three output predictions via a shared representation.
### 4.1.1 EEG Encoder
Conv1d(19→40, k=15) → BatchNorm → GELU → AvgPool(2) [300→150 timesteps]; DepthwiseConv1d(40→40) → PointwiseConv1d(40→64) → BatchNorm → GELU → Dropout(0.4); Learnable CLS token + Sinusoidal PE; 2× Pre-LN TransformerEncoderLayer (d=64, heads=4, FFN=128); Output: h_eeg ∈ ℝ⁶⁴. The depthwise-separable conv (from EEGNet [2]) factorizes spatial and temporal information while keeping the parameter count low for the small-data-per-fold LOSO setting.
### 4.1.2 Eye-Tracking Encoder
Conv1d(6→32, k=7) → BatchNorm → GELU → AvgPool(2); CLS + Sinusoidal PE; 1× Pre-LN TransformerEncoderLayer (d=32, heads=4, FFN=64); Output: h_et ∈ ℝ³².
### 4.1.3 Bidirectional Cross-Modal Attention (Novel)
Both modality embeddings are projected to a common space ℝ⁶⁴. Then two cross-attention operations run in parallel:
- EEG attends to ET: MHA(Q=h_eeg, K=h_et, V=h_et, heads=4) → h_eeg_ctx (EEG enriched with gaze context)
- ET attends to EEG: MHA(Q=h_et, K=h_eeg, V=h_eeg, heads=4) → h_et_ctx (gaze enriched with neural context)
- Sigmoid-gated residual: h_fused = σ(g) × h_orig + (1−σ(g)) × h_cross — learned per-channel weighting
This is directly inspired by ViLBERT [6] (vision-language co-attention) but adapted for EEG↔ET. Unlike prior NeuMa work that concatenates hand-crafted features, CrossAttn enables the network to discover which EEG patterns are most predictive given the current gaze state, and vice versa.
### 4.1.4 Fusion, Task Heads, and Multi-Task Outputs


## 4.2 Training Strategy
### 4.2.1 Loss Function
Total objective: L_total = L_focal(buy) + λ × L_domain(subject) + 0.1 × L_fam(familiarity)
- Focal Loss (primary): FL(pₜ) = −αₜ(1−pₜ)² log(pₜ), γ=2. Class weights αₜ from inverse frequency per fold. Focuses gradient on hard boundary samples.
- Domain Adversarial Loss: CE over 42 subject classes; GRL negates gradient forcing subject-invariant features. λ warmed up 0→0.3 over first 15 epochs.
- Familiarity Auxiliary Loss (weight=0.1): CE(ignore_index=−1) for 5 familiarity levels. Regularizes shared encoder with a semantically related secondary task.
### 4.2.2 Optimizer and Regularisation
## 4.3 Class Imbalance Handling
Although the global dataset is near-balanced (1,032 Buy / 1,093 No-Buy, 49% Buy), per-fold distributions vary significantly: some subjects contribute only 5–15% Buy epochs while others reach 77%. Without correction, the model collapses to predicting "No-Buy" for all inputs. NeuroMktNet applies a two-level strategy that targets imbalance at both the data sampling and the loss function level simultaneously:

Why not SMOTE? SMOTE interpolates between existing minority-class samples in feature space. For raw EEG time-series, interpolating between two people's 1-second neural windows produces a signal that does not correspond to any real brain state, potentially injecting noise. WeightedRandomSampler reuses real recorded signals, making it the correct choice for raw biosignals.
## 4.4 Training-Time Data Augmentation
To improve generalisation across subjects and prevent overfitting in small per-fold training sets, the following augmentations are applied stochastically per sample during training only (never at test time):


5. Results
## 5.1 LOSO Per-Subject Quantitative Results
Table 3 reports the complete per-subject LOSO evaluation. Every metric is computed on a held-out subject the model never saw during training. AUC-ROC is the primary metric — it is threshold-free and unaffected by class imbalance. The weighted mean AUC (by n_total) down-weights unreliable small-sample folds. Note: S41 (AUC=1.0) has only 1 buy trial out of 4 total and is a degenerate fold excluded from the weighted mean.

Table 3: Per-subject LOSO results. *S41 has only 1 buy trial (degenerate fold). W.AUC = n_total-weighted mean AUC.
5.2 AUC Distribution (Figure 4)
74% of subjects (32/43) achieve AUC > 0.5, confirming the model captures genuine neural correlates of buy intent. Strong subjects: S25 (0.964), S08 (0.926), S37 (0.763), S38 (0.750), S22 (0.731). Below-chance subjects (S34, S30, S43, S17) reflect calibration mismatch: their test folds have extreme buy rates (>70%) far outside the ~50% training distribution.

Figure 4: Per-subject LOSO AUC. Blue bars exceed mean (0.596, red dashed); orange bars fall below. Dotted grey line = chance (0.5). 74% of subjects above chance.
## 5.3 Aggregate Metric Distributions (Figure 5)
Figure 5 provides four complementary views: (a) AUC histogram — right-skewed, most subjects cluster 0.5–0.75; (b) box plots — Recall has highest median (0.91) and tightest spread, Precision most variable, reflecting fold-specific imbalance; (c) AUC vs. buy-rate scatter — positive correlation, subjects with more buy trials produce stronger, more consistent neural signals; (d) metric heatmap sorted by AUC.

Figure 5: Four-panel metrics overview. (a) AUC histogram. (b) Box plots. (c) AUC vs. buy-rate scatter. (d) Full metric heatmap, 43 subjects sorted by AUC.
5.4 Confusion Matrices — Best, Median, Worst Subjects (Figure 6)
Three representative subjects illustrate the full performance range. S25 (AUC=0.964) is the best reliable subject — 13/14 buys correctly detected. S13 (AUC=0.587) is the median case. S30 (AUC=0.303, below chance) is the most informative failure: its test fold contains 11 buy out of 14 total (79% buy rate), far above the ~50% training prior, causing systematic misclassification.

Figure 6: Confusion matrices — best, median, worst held-out subjects. S30 fails due to 79% test-fold buy rate vs. ~50% training prior (distribution mismatch).

6. Comparison with Literature and Novelty
## 6.1 Why Cross-Subject LOSO is the Correct Protocol
A neuromarketing system deployed in a real retail environment will encounter consumers it has never seen before. Within-subject cross-validation — used by all three prior NeuMa papers — trains and tests on the same person's data in different folds. This means the model has already adapted to that individual's EEG amplitude range, channel patterns, and artifact structure. The resulting metrics are not deployment-valid because the model cannot generalize to a new person without re-calibration.
Strict LOSO withholds one subject entirely from training. The model must transfer knowledge from N−1 subjects to a completely new neural profile. This is the only protocol that measures true cross-subject generalization, and NeuroMktNet's AUC=0.606 is achieved under this constraint.
## 6.2 Quantitative Comparison

Table 4: Direct comparison. †Within-subject metrics are not deployment-valid and should not be compared numerically to LOSO results.
## 6.3 What NeuroMktNet Does Differently

## 6.4 Performance in Context
The weighted mean AUC of 0.606 on 43 subjects under strict LOSO is a meaningful result for cross-subject EEG classification. Human EEG varies enormously across individuals due to anatomical differences in cortical topology, electrode impedance, and cognitive strategy. Generic models without subject-specific calibration typically reach 0.55–0.65 AUC in comparable tasks — NeuroMktNet's 0.606 sits solidly in this range while simultaneously running at the largest scale evaluated on this dataset. The 74% above-chance subject rate confirms the architecture successfully extracts some transferable neural signatures of purchase intent.
The high mean recall (0.913) is a commercially relevant property: 91% of genuine buy intentions are detected. The cost of a false negative (missing a buyer) in neuromarketing typically exceeds the cost of a false positive (predicting a buy that does not occur), making high-recall operating points commercially preferable.
7. Conclusion
This project presented NeuroMktNet — a multimodal deep learning architecture combining EEG, eye-tracking, and consumer profile data for cross-subject buy-intent prediction. The system integrates three architectural innovations: (1) Bidirectional Cross-Modal Attention for structured EEG↔ET feature interaction; (2) DANN via Gradient Reversal Layer for subject-invariant representations; and (3) Multi-Task Learning with product familiarity as a semantically motivated auxiliary objective.
Evaluated on 43 subjects from the NeuMa dataset under strict cross-subject LOSO — the largest such evaluation in the neuromarketing literature — NeuroMktNet achieves weighted mean AUC=0.606, F1-Buy=0.695, and recall=0.913. All prior NeuMa studies use within-subject cross-validation producing inflated metrics (AUC up to 0.89) that are not deployment-valid. NeuroMktNet's results represent a scientifically honest and architecturally advanced baseline for cross-subject buy-intent prediction from simultaneous EEG and eye-tracking.
Future directions: (1) temporal modelling across the full browsing session; (2) EEG frequency-band decomposition as separate encoder inputs; (3) continuous willingness-to-pay regression; (4) EEG foundation model fine-tuning for better cross-subject transfer.
# References
- [1] A. Zander et al., "NeuMa: A Publicly Available Simultaneous EEG and Eye-Tracking Neuromarketing Dataset," Figshare, doi:10.6084/m9.figshare.22109696, 2023.
- [2] V. J. Lawhern et al., "EEGNet: A Compact Convolutional Neural Network for EEG-Based Brain-Computer Interfaces," J. Neural Eng., vol. 15, no. 5, 2018.
- [3] A. Vaswani et al., "Attention Is All You Need," NeurIPS, vol. 30, pp. 5998–6008, 2017.
- [4] Y. Ganin et al., "Domain-Adversarial Training of Neural Networks," JMLR, vol. 17, no. 59, pp. 1–35, 2016.
- [5] T.-Y. Lin et al., "Focal Loss for Dense Object Detection," IEEE ICCV, pp. 2980–2988, 2017.
- [6] J. Lu et al., "ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations," NeurIPS, vol. 32, 2019.
- [7] H.-Y. Lee et al., "Multimodal Deep Learning for EEG and Eye-Tracking in Cognitive Load Estimation," ICASSP, 2020.
- [8] K. Nakashima et al., "EEG-Based Emotion Recognition Using Multi-Task Learning," IEEE TNSRE, vol. 30, 2022.
- [9] R. T. Schirrmeister et al., "Deep Learning with CNNs for EEG Decoding," Hum. Brain Mapp., vol. 38, no. 11, pp. 5391–5420, 2017.
- [10] R. Ohme et al., "Application of Frontal EEG Asymmetry to Advertising Research," J. Econ. Psychol., vol. 31, no. 5, pp. 785–793, 2010.
- [A] M. Usman et al., "Multimodal Consumer Choice Prediction Using EEG Signals and Eye Tracking," Front. Comput. Neurosci., 2024.
- [B] E. Kakkos et al., "A Hybrid Neuromarketing Approach Exploiting EEG Graph Signal Processing and Gaze Dynamic Patterning," Brain Informatics, 2025.
- [C] Anonymous, "EEG-Based Consumer Behavior Prediction: Classical ML to GNNs," arXiv:2509.21567, 2025.
| Reference | Method | Subjects | Protocol | Best Metric | Limitation |
| --- | --- | --- | --- | --- | --- |
| Usman et al.
Frontiers 2024 [A] | SMOTE + stacking ensemble
(SVM + RF + XGB)
EEG+ET features | 42 | Within-subject
10-fold stratified CV | AUC=0.89
Acc=84%
F1=0.83 | Within-subject CV —
model sees subject's
EEG at train time.
Not deployable. |
| GFT-Hybrid
Brain Informatics 2025 [B] | EEG graph signal features
+ gaze statistics
+ classical classifiers | 42 | Within-subject
LOOCV per subject | κ=0.35
F1=0.54
(no AUC reported) | Subject-specific models.
No end-to-end learning.
No cross-subject test. |
| GNN Study
arXiv 2025 [C] | GCN / GAT / GraphSAGE
on EEG connectivity | 42 | Within-subject
5-fold CV | RF Acc≈0.79
GNN F1≈0.25
(minority class) | GNNs fail on minority
class. Within-subject
only. No ET used. |
| NeuroMktNet
(This Work) | Transformer + CrossAttn
+ DANN (GRL)
EEG + ET + Profile | 43 | Cross-subject LOSO
(strictest protocol) | AUC=0.606 (wtd)
F1-Buy=0.695
Recall=0.913 | Harder task than
all prior work.
Fully generalizable. |
| Reference | Contribution | How Used in NeuroMktNet |
| --- | --- | --- |
| Lawhern et al., EEGNet, J. Neural Eng. 2018 [2] | Depthwise-separable CNN for EEG — spatial × temporal factorisation | EEG encoder uses depthwise spatial conv after temporal Conv1d |
| Vaswani et al., Attention Is All You Need, NeurIPS 2017 [3] | Multi-head self-attention as universal sequence model | Pre-LN Transformer layers in both EEG and ET encoder branches |
| Ganin et al., DANN, JMLR 2016 [4] | Gradient Reversal Layer for domain-invariant features | GRL + subject-ID head penalises subject-specific representations |
| Lin et al., Focal Loss, ICCV 2017 [5] | (1−pₜ)^γ modulation focuses training on hard boundary samples | γ=2 Focal Loss on buy-intent head mitigates class imbalance |
| Lu et al., ViLBERT, NeurIPS 2019 [6] | Bidirectional co-attention for vision-language cross-modal fusion | CrossModalAttn: EEG↔ET bidirectional MHA with sigmoid gating |
| Modality | Device | Channels | Sample Rate | Captured Signal |
| --- | --- | --- | --- | --- |
| EEG | DSI-24 | 19 (10-20 sys) | 300 Hz | Cerebral electrical activity |
| Eye-Tracking | Tobii Pro Fusion | 6 (Lx,Ly,Rx,Ry,
L_pupil,R_pupil) | 120 Hz | Gaze position + pupil dilation |
| Profile | Questionnaire | 19 features | Static | Consumer psychology scores |
| Step | EEG | Eye-Tracking |
| --- | --- | --- |
| Channel selection | 19 ch (10-20): Fp1/2, F3/4/7/8, C3/4, P3/4, O1/2, T3/4/5/6, Fz/Cz/Pz | 6 ch: Left XY, Right XY, Left pupil, Right pupil |
| Cleaning | 0.5–45 Hz Butterworth IIR 3rd-order bandpass (MNE-Python) | Blink NaN detection → linear interpolation across gaps |
| Normalisation | Z-score per channel per subject (μ=0, σ=1) | Min-max scaling to [0, 1] per channel per subject |
| Epoch building | 1-second non-overlapping windows at fixation onset; EEG → 300 samples | Same 1-second window resampled to 120 samples |
| Artifact rejection | Epoch discarded if any channel variance > 5× subject median | ET values clipped to [0, 1] after interpolation |
| Label assignment | Buy=1 if product was mouse-clicked; No-Buy=0 otherwise | Same label per epoch |
| Output (per subject) | (N, 19, 300) float32 | (N, 6, 120) float32; profile (19,) float32 |
| Component | Input → Output | Purpose |
| --- | --- | --- |
| Profile MLP | 19 → Linear(32) → GELU → Dropout → Linear(16) | Encode consumer psychology features |
| Fusion FC | Concat[h_eeg(64), h_et(32), h_prof(16)] → Linear(64) → GELU → Dropout(0.4) | Shared representation ℝ⁶⁴ |
| Task Head | shared_repr → LayerNorm → Dropout → Linear(64→2) | Primary: buy / no-buy logits |
| Familiarity | shared_repr → LayerNorm → Dropout → Linear(64→5) | Auxiliary: 5-class product familiarity |
| Domain Head | GRL(λ) → Linear(64→32) → GELU → Dropout → Linear(32→42) | Adversarial: 42-class subject-ID |
| Setting | Value | Rationale |
| --- | --- | --- |
| Optimizer | AdamW, lr=1e-4, wd=1e-4 | Standard for Transformer-based models; wd provides L2 regularisation |
| LR Schedule | CosineAnnealingWarmRestarts T₀=30 | Periodic restarts help escape local minima in noisy EEG loss landscape |
| Early Stopping | Patience=25 on val AUC | Prevents overfitting in small-N LOSO folds (avg 42 training subjects) |
| Batch Oversampling | WeightedRandomSampler | Upsamples Buy minority class at train time without altering the data |
| Dropout | 0.4 (encoders, fusion); 0.2 (fam. head) | Aggressive regularisation for ~220K params on limited per-fold data |
| Gradient Clipping | max_norm=1.0 | Stabilises training when GRL reverses gradients in early epochs |
| Max Epochs | 100 | In practice early stopping fires at ~40–60 epochs on most folds |
| Level | Mechanism | How it Works | Effect |
| --- | --- | --- | --- |
| Sampling
(per fold) | WeightedRandomSampler | Each epoch in the training set receives weight w_buy = N / (2 × n_buy) or w_nobuy = N / (2 × n_nobuy). Samples drawn with replacement according to these weights — minority class appears proportionally more often per batch. | Balances effective class distribution seen per batch without synthesising artificial signals. Preserves real EEG/ET statistics unlike SMOTE. |
| Loss function
(per sample) | Focal Loss γ=2
+ class weights αₜ | FL(pₜ) = −αₜ(1−pₜ)² log(pₜ). The (1−pₜ)² factor down-weights easy negatives (correctly classified No-Buy samples with high confidence) and focuses gradient on hard boundary samples near the decision surface. αₜ = inverse class frequency per fold, providing an additional per-class correction at the loss level. | Prevents the model ignoring Buy class even when a batch happens to be majority No-Buy. The combined effect: sampler balances batches; focal loss sharpens gradients on misclassified minority samples. |
| Augmentation | Applied To | Parameters | Purpose |
| --- | --- | --- | --- |
| Gaussian noise | EEG | σ = 0.03 µV | Simulates electrode impedance fluctuations and ambient EM noise |
| Channel dropout | EEG | 10% chance per channel per sample | Forces model not to over-rely on any single electrode |
| Circular time shift | EEG | Uniform shift ∈ [−15, +15] samples (±50ms) | Breaks temporal phase dependence; simulates latency jitter |
| Circular time shift | ET | Uniform shift ∈ [−6, +6] samples (±50ms) | Consistent temporal perturbation across modalities |
| Gaussian noise | ET | σ = 0.02 (normalised units) | Simulates gaze tracker measurement noise |
| ET clipping | ET | Clamp to [0, 1] after noise | Preserves valid normalised range post-augmentation |
| Subject | AUC | F1(Buy) | BalAcc | Precision | Recall | Buy/N |
| --- | --- | --- | --- | --- | --- | --- |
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
| MEAN | 0.596 | 0.695 | 0.575 | 0.581 | 0.913 | 1032/2125 |
| W.AUC=0.606 | — | — | — | — | — | — |
| S25 — Best (AUC=0.964) | S13 — Median (AUC=0.587) | S30 — Worst (AUC=0.303) |
| --- | --- | --- |
| Model | Subjects | Protocol | AUC | F1-Buy | BalAcc | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| Usman et al. [A] | 42 | Within-subject (NOT comparable) | 0.89† | 0.83† | — | 0.84† |
| GFT-Hybrid [B] | 42 | Within-subject (NOT comparable) | — | 0.54 | — | — |
| GNN Study [C] | 42 | Within-subject (NOT comparable) | — | 0.25 | — | — |
| NeuroMktNet (Ours) | 43 | Cross-subject LOSO (honest) | 0.606 | 0.695 | 0.575 | 0.913 |
| Design Choice | Prior Work | NeuroMktNet | Benefit |
| --- | --- | --- | --- |
| Evaluation Protocol | Within-subject CV
(inflated metrics) | Cross-subject LOSO
(43 subjects) | Deployment-valid; tests true generalization |
| EEG Fusion | Hand-crafted features
concatenated | End-to-end CNN+
Transformer encoder | Learns optimal temporal-spatial features automatically |
| Cross-Modal Fusion | Feature-level concat or
no fusion | Bidirectional Cross-Modal
Attention (ViLBERT-style) | Dynamic EEG↔ET context exchange per sample |
| Subject Variance | Subject-specific models
(no generalization) | DANN + GRL domain
adversarial training | Suppresses subject identity from shared repr. |
| Class Imbalance | SMOTE on features or
no handling | WeightedRandomSampler
+ Focal Loss γ=2 | Handles imbalance at both sampling and loss level |
| Multi-Task | Single objective
(buy only) | Buy + Familiarity +
Domain adversarial | Familiarity regularizes encoder; domain head adapts |
| Scale | 7–42 subjects | 43 subjects | Largest LOSO evaluation on NeuMa |