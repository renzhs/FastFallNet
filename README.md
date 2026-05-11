# FastFallNet: A Deep-Learning Model for Fall Detection Using Multimodal Wearable Sensors

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

Official implementation of **FastFallNet** — a lightweight deep learning model for real-time fall detection using tri-axial accelerometer data from wearable sensors.

> **Paper:** *A Deep-Learning based Model for Fall Detection using Multimodal Wearable Sensors* (under review)

---

## Overview

FastFallNet integrates four complementary modules into a unified end-to-end architecture:

| Module | Role |
|--------|------|
| **Multi-Scale CNN** | Captures local motion patterns at multiple time scales |
| **weight_norm TCN** | Models long-range temporal dependencies without batch normalization |
| **BiLSTM** | Encodes bidirectional sequential context |
| **SE + Multi-head Attention** | Channel recalibration (SE) and sequence-level self-attention (8 heads) |

A **200+ dimensional hand-crafted feature branch** (time-domain + frequency-domain statistics) is fused with the deep features before final classification.

### Architecture Diagram

```
Accelerometer sequence (T × 3)
         │
    ┌────┴─────────────────────────────┐
    │  Multi-Scale CNN                 │  (3 parallel kernels: 3, 7, 15)
    └────┬─────────────────────────────┘
         │
    weight_norm TCN  (expansion=4, dilation=[1,2,4,8,16])
         │
    Bidirectional LSTM
         │
    SE Channel Attention  ──►  Multi-head Self-Attention (8 heads)
         │                              │
         └──── Softmax Fusion ──────────┘
                     │
         ┌───────────┴───────────┐
         │  Hand-crafted features│  (200+ dims: statistical, frequency)
         └───────────────────────┘
                     │
              Fully Connected → Softmax (Fall / Non-Fall)
```

---

## Datasets

The model is evaluated on two public fall detection benchmarks:

| Dataset | Subjects | Fall samples | Non-fall samples | Sensor |
|---------|----------|-------------|------------------|--------|
| [MobiFall](http://www.bmi.teicrete.gr/index.php/research/mobifall) | 57 | 2,750 | 10,193 | Smartphone ACC |
| [UniMiB-SHAR](http://www.sal.disco.unimib.it/technologies/unimib-shar/) | 30 | ~1,600 | ~5,400 | Wrist ACC |

**Download and place datasets** at `datasets/MobiFall/` and `datasets/UniMiB-SHAR/` relative to this repository root. The scripts also search `~/paper/datasets/` on Linux servers.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/FastFallNet.git
cd FastFallNet

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate       # Linux / macOS
# venv\Scripts\activate        # Windows

# 3. Install PyTorch (GPU — adjust CUDA version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# CPU-only alternative:
# pip install torch torchvision

# 4. Install remaining dependencies
pip install -r requirements.txt
```

---

## Quick Start

### Method Comparison (FastFallNet vs. SOTA baselines)

Runs FastFallNet against traditional ML (SVM, RF, KNN, GB, MLP) and deep learning baselines (CNN, LSTM, CNN-LSTM, TCN-LSTM) using 3-fold stratified cross-validation.

```bash
# Single dataset
python train_comparison.py MobiFall
python train_comparison.py UniMiB-SHAR

# All datasets sequentially
python train_comparison.py all
```

**Output:** `experiment_results/comparison_<dataset>.csv`, `logs/comparison_final_<dataset>.txt`

---

### Ablation Study

Three-part ablation study to analyse the contribution of each design choice:

| Part | What is tested |
|------|---------------|
| **A. TCN Expansion Factor** | `expansion ∈ {3, 4, 5, 6}` — bottleneck width |
| **B. Attention Fusion Strategy** | Softmax Attention · Additive · Concat+Linear · Gated |
| **C. Module Contribution** | Remove each of: Multi-Scale CNN · TCN · BiLSTM · Attention · SE · Feature Fusion |

```bash
# Single dataset
python train_ablation.py MobiFall
python train_ablation.py UniMiB-SHAR

# Both datasets sequentially
python train_ablation.py all
```

**Output:** `experiment_results/ablation_<dataset>.csv`, `logs/ablation_<dataset>.txt`

---

### Running on a GPU Server (Linux)

```bash
# Edit dataset path in the script if needed, then:
bash run_on_server.sh

# Or run in background with nohup:
nohup python train_comparison.py all > logs/stdout_comparison.txt 2>&1 &
nohup python train_ablation.py all   > logs/stdout_ablation.txt   2>&1 &

# Monitor progress
tail -f logs/comparison_final_mobifall.txt
```

---

## Training Configuration

All experiments use the same fixed training setup:

| Hyperparameter | Value |
|---------------|-------|
| Optimizer | Adam (lr=3e-4) |
| Loss | 0.7 × CrossEntropy + 0.3 × FocalLoss |
| LR Schedule | CosineAnnealingWarmRestarts (T₀=20, Tₘᵤₗₜ=2) |
| Epochs | 80 (early stopping, patience=15) |
| Batch size | 64 |
| Cross-validation | StratifiedKFold (k=3, seed=42) |
| Feature scaler | RobustScaler |
| Gradient clipping | max norm = 1.0 |

---

## Results (MobiFall, 3-fold CV)

### Method Comparison

| Model | Accuracy | F1-Score | Recall | Specificity |
|-------|----------|---------|--------|------------|
| SVM | ~0.94 | ~0.93 | ~0.94 | ~0.94 |
| Random Forest | ~0.95 | ~0.94 | ~0.95 | ~0.95 |
| CNN-LSTM | ~0.97 | ~0.96 | ~0.97 | ~0.97 |
| **FastFallNet (ours)** | **0.9832** | **0.9754** | **0.9832** | **0.9829** |

### Ablation — TCN Expansion Factor

| expansion | Accuracy | F1-Score |
|-----------|----------|---------|
| 3 | 0.9829 | 0.9749 |
| **4** | **0.9832** | **0.9754** |
| 5 | 0.9818 | 0.9733 |
| 6 | 0.9824 | 0.9742 |

---

## Repository Structure

```
FastFallNet/
├── train_comparison.py        # SOTA comparison experiments (main entry)
├── train_ablation.py          # Ablation study experiments
├── run_on_server.sh           # One-click launch script for Linux GPU servers
├── requirements.txt           # Python dependencies
├── .gitignore
├── README.md
│
├── weights/
│   ├── fastfallnet_weights.pt # Pre-trained FastFallNet weights (~8 MB)
│   └── best_model.pth         # Best checkpoint from training
│
├── experiment_results/
│   ├── figures/               # Visualisation figures (bar charts, heatmaps, radar)
│   ├── ablation_v3_tcn_results.csv
│   ├── ablation_v3_fusion_results.csv
│   ├── ablation_final_mobifall.csv
│   └── ablation_v3_analysis_report.md
│
└── logs/                      # Auto-generated training logs (git-ignored)
```

> **Note:** Both `train_comparison.py` and `train_ablation.py` are **fully self-contained** — all model architectures and data loading logic are embedded. No additional module files are required.

---

## Pre-trained Weights

Pre-trained weights for FastFallNet (trained on MobiFall) are provided in `weights/fastfallnet_weights.pt`.

To load the weights:

```python
import torch

checkpoint = torch.load('weights/fastfallnet_weights.pt', map_location='cpu')
# The weight dict keys match the MBCNNLSTMTCNFull class defined in train_comparison.py
```

## Acknowledgements

- [MobiFall Dataset](http://www.bmi.teicrete.gr/index.php/research/mobifall) — Technological Educational Institute of Crete
- [UniMiB-SHAR Dataset](http://www.sal.disco.unimib.it/technologies/unimib-shar/) — University of Milano-Bicocca
