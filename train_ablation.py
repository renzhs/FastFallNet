"""
Ablation Study Script v3 — Based on FastFallNet Optimal Configuration
======================================================================

Experimental Design:
  This script runs three categories of ablation experiments on both
  MobiFall and UniMiB-SHAR datasets:

  A. TCN Expansion Factor (4 configs)
     - Vary expansion ∈ {3, 4, 5, 6}
     - All other components fixed at optimal: SoftmaxAttn fusion, SE + MH(8-head)
     - Goal: determine the best bottleneck expansion factor

  B. Attention Feature Fusion Strategy (4 configs)
     - Fixed: expansion=5, SE + MH(8-head) both enabled
     - Fusion targets: SE_out (channel-weighted) + MH_out (self-attention)
       1. SoftmaxAttn (baseline) — weighted fusion via cross-attention
       2. Additive             — F = SE_out + MH_out, equal weight
       3. ConcatLinear         — F = [SE_out, MH_out] @ W, concat then project
       4. Gated                — F = g⊙SE_out + (1-g)⊙MH_out, learnable gate

  C. Module Contribution (7 configs)
     - Fixed: expansion=5, attn_fusion=SoftmaxAttn
       1. FullModel (baseline)
       2. w/o Multi-Scale CNN
       3. w/o TCN
       4. w/o BiLSTM
       5. w/o Attention (no SE, no MH)
       6. w/o SE (MH only)
       7. w/o Feature Fusion

  Attention Fusion Module:
    SE Channel Attention: reweights channels (channel-level attention)
    MH Self-Attention:   attends over sequence (sequence-level attention)
    Fusion strategy:       decides how to merge these two outputs into one feature vector

  Training Strategy (aligned with train_comparison.py):
    - weight_norm TCN + expansion=5
    - Loss: 0.7×CrossEntropy + 0.3×FocalLoss
    - LR schedule: CosineAnnealingWarmRestarts (T_0=20, T_mult=2)
    - Training: 50 epochs + early stopping (patience=8)
    - batch_size: 64
    - 200+ dimensional rich hand-crafted features
    - Class-weighted CrossEntropy
    - 3-fold Stratified Cross-Validation (StratifiedKFold, random_state=42)

  Usage:
    python train_ablation.py MobiFall
    python train_ablation.py UniMiB-SHAR
    python train_ablation.py all
"""
import os
import sys
import time
import warnings
import traceback
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# ====================== Path Configuration ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, 'logs')
RESULTS_DIR = os.path.join(BASE_DIR, 'experiment_results')
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)

# Dataset root: Linux server path first, then Windows fallback
DATASETS_ROOT_CANDIDATES = [
    os.path.expanduser('~/paper/datasets'),
    r'E:\个人资料\论文\再出发\Fall-Detection\datasets',
    os.path.join(os.path.dirname(BASE_DIR), 'datasets'),
]
DATASETS_ROOT = next((p for p in DATASETS_ROOT_CANDIDATES if os.path.exists(p)),
                     DATASETS_ROOT_CANDIDATES[0])

# ====================== Argument Parsing ======================
TARGET = sys.argv[1] if len(sys.argv) > 1 else 'all'
ALL_DATASETS = ['MobiFall', 'UniMiB-SHAR']
RUN_DATASETS = ALL_DATASETS if TARGET.lower() == 'all' else [TARGET]

# ====================== Logging (tee to file + stdout) ======================
LOG_FILE = os.path.join(LOG_DIR, f'ablation_v3_{TARGET.lower()}.txt')

class Tee:
    """Duplicate stdout to both console and log file (line-buffered)."""
    def __init__(self, fpath):
        self.file = open(fpath, 'w', buffering=1, encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, msg):
        self.stdout.write(msg)
        self.file.write(msg)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()

sys.stdout = Tee(LOG_FILE)

def log(msg=''):
    print(msg, flush=True)

log("=" * 70)
log("Ablation Study v3 — MB-CNN-LSTM-TCN Fall Detection")
log(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
log(f"Target dataset(s): {RUN_DATASETS}")
log("=" * 70)
log("\n[Three Experiment Categories]")
log("  A. TCN Expansion Factor: [3, 4, 5, 6]")
log("  B. Attention Fusion: [SoftmaxAttn, Additive, ConcatLinear, Gated]")
log("  C. Module Contribution: [Full, w/o CNN, w/o TCN, w/o BiLSTM, w/o Attn, w/o SE, w/o FeatFusion]")
log("\n[Training Strategy]")
log("  weight_norm TCN | 0.7*CE + 0.3*FocalLoss | CosineAnnealingWarmRestarts(T_0=20)")
log("  50 epochs | early_stopping(patience=8) | batch_size=64 | 200+ rich features | 3-fold CV")
log("\n" + "=" * 70 + "\n")

# ====================== Import Dependencies ======================
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils import weight_norm
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                              confusion_matrix, precision_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler

try:
    from scipy import signal as sp_signal
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
log(f"PyTorch version: {torch.__version__}")
log(f"Device: {DEVICE}")
if torch.cuda.is_available():
    log(f"GPU: {torch.cuda.get_device_name(0)}")
log(f"Dataset root: {DATASETS_ROOT}\n")


# ============================================================
# Rich Feature Extraction (200+ dimensions, time + freq + stats)
# ============================================================

def _zcr(sig):
    """Zero Crossing Rate."""
    return float(np.sum(np.abs(np.diff(np.sign(sig)))) / (2 * max(len(sig), 1)))

def _peak_cnt(sig):
    """Peak count above adaptive threshold."""
    thr = np.std(sig) * 0.5
    p = 0
    for i in range(1, len(sig) - 1):
        if sig[i] > sig[i-1] and sig[i] > sig[i+1] and sig[i] > thr:
            p += 1
    return float(p)

def _wave_len(sig):
    """Waveform Length — sum of absolute first differences."""
    return float(np.sum(np.abs(np.diff(sig))))

def _ssc(sig):
    """Slope Sign Changes."""
    d = np.diff(sig)
    return float(np.sum(np.abs(np.diff(np.sign(d)))))

def _skew(sig):
    """Skewness."""
    mu, s = np.mean(sig), np.std(sig)
    return 0.0 if s < 1e-10 else float(np.mean(((sig - mu) / s) ** 3))

def _kurt(sig):
    """Kurtosis."""
    mu, s = np.mean(sig), np.std(sig)
    return 0.0 if s < 1e-10 else float(np.mean(((sig - mu) / s) ** 4) - 3.0)

def extract_rich_features(X):
    """
    Extract 200+ dimensional rich features per sample.
    Categories: time-domain (22/ch), frequency-domain (8/ch),
    magnitude vector, inter-channel correlation, segment RMS.
    """
    N, W, C = X.shape
    all_feats = []
    for i in range(N):
        sample = X[i]
        feat = []
        # ---- Time-domain features (22 per channel) ----
        for ch in range(C):
            s = sample[:, ch]
            feat.extend([
                np.mean(s), np.std(s), np.var(s),
                np.max(s), np.min(s),
                np.max(s) - np.min(s),                          # peak-to-peak
                float(np.sqrt(np.mean(s ** 2))),               # RMS
                float(np.percentile(s, 25)),                   # Q1
                float(np.median(s)),
                float(np.percentile(s, 75)),                   # Q3
                float(np.percentile(s, 75) - np.percentile(s, 25)),  # IQR
                float(np.sum(np.abs(np.diff(s)))),              # total variation
                float(np.argmax(s)) / len(s),                   # argmax position
                float(np.argmin(s)) / len(s),                  # argmin position
                float(np.sum(np.abs(s))),                      # L1 norm
                float(np.mean(np.abs(s - np.mean(s)))),        # MAD
                _zcr(s), _peak_cnt(s), _wave_len(s), _ssc(s), _skew(s), _kurt(s),
            ])
        # ---- Frequency-domain features (8 per channel) ----
        for ch in range(C):
            s = sample[:, ch]
            if HAS_SCIPY and len(s) >= 8:
                freqs, psd = sp_signal.periodogram(s, fs=50.0)
                tp = np.sum(psd) + 1e-12
                feat.extend([
                    np.sum(psd[freqs < 1]) / tp,
                    np.sum(psd[(freqs >= 0.5) & (freqs < 3)]) / tp,
                    np.sum(psd[(freqs >= 3) & (freqs < 8)]) / tp,
                    np.sum(psd[(freqs >= 8) & (freqs < 15)]) / tp,
                    np.sum(psd[freqs >= 15]) / tp,
                ])
                didx = np.argmax(psd)
                feat.append(float(freqs[didx]) if len(freqs) > 0 else 0.0)   # dominant freq
                feat.append(float(np.sum(freqs * psd) / tp))                 # spectral centroid
                psd_n = psd / (tp + 1e-12)
                psd_n = psd_n[psd_n > 0]
                feat.append(float(-np.sum(psd_n * np.log2(psd_n + 1e-12))))   # spectral entropy
            else:
                fv = np.abs(np.fft.rfft(s))
                fs = np.sum(fv) + 1e-12
                H = len(fv)
                feat.extend([
                    fv[0] / fs,
                    np.sum(fv[:max(1, H//4)]) / fs,
                    np.sum(fv[H//4:H//2]) / fs,
                    np.sum(fv[H//2:3*H//4]) / fs,
                    np.sum(fv[3*H//4:]) / fs,
                    float(np.argmax(fv)) / (H + 1),
                    0.0, 0.0,
                ])
        # ---- Magnitude vector features (acc + gyro) ----
        if C >= 3:
            an = np.sqrt(np.sum(sample[:, :3] ** 2, axis=1))
            feat.extend([
                np.mean(an), np.std(an), np.max(an), np.min(an),
                np.max(an) - np.min(an),
                float(np.sqrt(np.mean(an ** 2))),
                float(np.argmax(an)) / W,
                _zcr(an - np.mean(an)), _peak_cnt(an),
            ])
        if C >= 6:
            gn = np.sqrt(np.sum(sample[:, 3:6] ** 2, axis=1))
            feat.extend([np.mean(gn), np.std(gn), np.max(gn), np.min(gn),
                         np.max(gn) - np.min(gn), float(np.argmax(gn)) / W])
        # ---- Inter-channel correlation ----
        for ci in range(C):
            for cj in range(ci + 1, min(C, 4)):
                corr = np.corrcoef(sample[:, ci], sample[:, cj])[0, 1]
                feat.append(0.0 if np.isnan(corr) else float(corr))
        # ---- Segmented RMS (4 segments × min(3, C) channels) ----
        sl = W // 4
        for ch in range(min(C, 3)):
            for seg in range(4):
                sd = sample[seg*sl:(seg+1)*sl, ch]
                feat.append(float(np.sqrt(np.mean(sd ** 2))))
        all_feats.append(feat)
    arr = np.array(all_feats, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)


# ============================================================
# Model Components
# ============================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for class imbalance.
    FL(pt) = -alpha * (1-pt)^gamma * CE(pt).
    """
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()


class LightResBlk(nn.Module):
    """Lightweight residual block with Conv-BN-GELU-Conv-BN + skip connection."""
    def __init__(self, cin, cout, k=3, d=1):
        super().__init__()
        p = (k - 1) * d // 2
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, k, padding=p, dilation=d), nn.BatchNorm1d(cout), nn.GELU(),
            nn.Conv1d(cout, cout, k, padding=p, dilation=d), nn.BatchNorm1d(cout))
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.net(x) + self.skip(x))


class WeightNormTCNBlock(nn.Module):
    """
    TCN block using weight_norm (from FastFallNet) with bottleneck expansion.
    Structure: expand(1x1) -> depthwise-conv -> contract(1x1) + residual
    """
    def __init__(self, in_c, hidden_c, expansion=5, kernel=3, dilation=1, dropout=0.2):
        super().__init__()
        mid_c = int(hidden_c * expansion)
        pad = (kernel - 1) * dilation // 2
        self.expand   = weight_norm(nn.Conv1d(in_c, mid_c, 1))
        self.depthwise = weight_norm(nn.Conv1d(mid_c, mid_c, kernel,
                                               padding=pad, dilation=dilation))
        self.contract = weight_norm(nn.Conv1d(mid_c, hidden_c, 1))
        self.bn1 = nn.BatchNorm1d(mid_c)
        self.bn2 = nn.BatchNorm1d(mid_c)
        self.bn3 = nn.BatchNorm1d(hidden_c)
        self.skip = nn.Conv1d(in_c, hidden_c, 1) if in_c != hidden_c else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.act(self.bn1(self.expand(x)))
        h = self.act(self.bn2(self.depthwise(h)))
        h = self.dropout(h)
        h = self.bn3(self.contract(h))
        return self.act(h + self.skip(x))


class SEAttention(nn.Module):
    """Squeeze-and-Excitation Channel Attention."""
    def __init__(self, dim, reduction=4):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(dim, dim // reduction),
            nn.ReLU(),
            nn.Linear(dim // reduction, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, seq_len, dim)
        w = self.se(x.transpose(1, 2))       # (B, dim)
        return x * w.unsqueeze(1)             # broadcast: (B, seq_len, dim)


class SoftmaxAttentionPool(nn.Module):
    """Softmax-weighted attention pooling: sequence -> single vector."""
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Linear(dim, 1)

    def forward(self, x):
        # x: (B, seq_len, dim)
        a = torch.softmax(self.attn(x), dim=1)  # (B, seq_len, 1)
        return (x * a).sum(dim=1)                # (B, dim)


# ============================================================
# Attention Feature Fusion Strategies (Experiment B)
# Merges SE Channel Attention output with MH Self-Attention output.
# ============================================================

class FusionAdditive(nn.Module):
    """
    [Strategy 1] Additive (Equal Weight).
    F = norm(SE_out + MH_out), equal-weight sum with residual-style normalization.
    """
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, se_out, mh_out):
        return self.norm(se_out + mh_out)


class FusionConcatLinear(nn.Module):
    """
    [Strategy 2] Concatenation + Linear Projection.
    F = [SE_out, MH_out] @ W, concatenate and project to dim.
    """
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, se_out, mh_out):
        fused = torch.cat([se_out, mh_out], dim=-1)  # (B, L, 2*dim)
        return self.proj(fused)


class FusionGated(nn.Module):
    """
    [Strategy 3] Gated Fusion.
    g = σ(W_g @ [SE, MH]), F = g ⊙ SE + (1-g) ⊙ MH.
    The gate learns to balance SE and MH contributions automatically.
    """
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, se_out, mh_out):
        fused = torch.cat([se_out, mh_out], dim=-1)
        gate = self.gate_net(fused)           # (B, L, dim) ∈ (0, 1)
        return gate * se_out + (1 - gate) * mh_out


class FusionSoftmaxAttn(nn.Module):
    """
    [Strategy 4] Softmax Cross-Attention Fusion (current FullModel strategy).
    Uses (SE_out + MH_out)/2 as Query, [SE_out, MH_out] concatenated as Key-Value.
    Equivalent to: both branches mutually attend to each other via weighted sum.
    """
    def __init__(self, dim, heads=4, dropout=0.2):
        super().__init__()
        self.query = nn.Linear(dim, heads)
        self.key_proj   = nn.Linear(dim * 2, dim)
        self.value_proj = nn.Linear(dim * 2, dim)
        self.heads = heads
        self.out_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, se_out, mh_out):
        B, L, D = se_out.shape
        kv = torch.cat([se_out, mh_out], dim=-1)          # (B, L, 2D)
        K = self.key_proj(kv)                              # (B, L, D)
        V = self.value_proj(kv)                           # (B, L, D)
        Q = (se_out + mh_out) / 2                         # (B, L, D) — fused query
        Q = Q.view(B, L, self.heads, D // self.heads).transpose(1, 2)   # (B, H, L, D/H)
        K = K.view(B, L, self.heads, D // self.heads).transpose(1, 2)
        V = V.view(B, L, self.heads, D // self.heads).transpose(1, 2)
        attn = torch.softmax(Q @ K.transpose(-2, -1) / (D ** 0.5), dim=-1)
        fused = (attn @ V).transpose(1, 2).reshape(B, L, D)  # (B, L, D)
        return self.out_proj(fused)


# ============================================================
# Attention Fusion Factory (Experiment B)
# ============================================================
ATTENTION_FUSION_STRATEGIES = {
    'Additive':       FusionAdditive,
    'ConcatLinear':   FusionConcatLinear,
    'Gated':          FusionGated,
    'SoftmaxAttn':    FusionSoftmaxAttn,
}


# ============================================================
# Full Model Builder — supports all ablation variants
# ============================================================

class FullModelBuilder(nn.Module):
    """
    Unified model builder supporting all ablation study variants.

    Parameters:
      in_c, seq_len, feat_dim: input dimensions
      expansion:            TCN bottleneck expansion factor (Experiment A)
      attn_fusion:           attention feature fusion strategy (Experiment B)
                             Options: 'SoftmaxAttn' (baseline), 'Additive',
                             'ConcatLinear', 'Gated', 'none' (no MH fusion)
      use_se:               enable SE Channel Attention (Experiment C: w/o SE)
      use_mha:              enable Multi-head Attention (Experiment C: w/o MH)
      mha_heads:             number of MH attention heads (Experiment B)
      use_cnn:              enable Multi-Scale CNN branch (Experiment C)
      use_tcn:              enable TCN branch (Experiment C: w/o TCN)
      use_lstm:             enable BiLSTM (Experiment C: w/o BiLSTM)
      use_feat_fusion:      enable hand-crafted feature fusion (Experiment C)
    """
    def __init__(self, in_c, seq_len, feat_dim,
                 expansion=5,
                 attn_fusion='SoftmaxAttn',
                 use_se=True,
                 use_mha=True,
                 mha_heads=8,
                 use_cnn=True,
                 use_tcn=True,
                 use_lstm=True,
                 use_feat_fusion=True,
                 dropout=0.3):
        super().__init__()
        H = 64
        self.expansion = expansion
        self.attn_fusion = attn_fusion
        self.use_se = use_se
        self.use_mha = use_mha
        self.mha_heads = mha_heads
        self.use_cnn = use_cnn
        self.use_tcn = use_tcn
        self.use_lstm = use_lstm
        self.use_feat_fusion = use_feat_fusion

        # ---- Multi-Scale CNN branch (Experiment C: w/o CNN) ----
        if use_cnn:
            self.branch3 = LightResBlk(in_c, 32, 3)
            self.branch5 = LightResBlk(in_c, 32, 5)
            self.merge_cnn = LightResBlk(64, H)
            cnn_out_ch = H
        else:
            # Simple single-branch CNN as replacement
            self.cnn_simple = nn.Sequential(
                nn.Conv1d(in_c, 32, 3, padding=1), nn.BatchNorm1d(32), nn.GELU(),
                nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.GELU(),
            )
            cnn_out_ch = 64

        # ---- weight_norm TCN branch (Experiment A: expansion, C: w/o TCN) ----
        if use_tcn:
            self.tcn = nn.Sequential(
                WeightNormTCNBlock(in_c, H, expansion=expansion, kernel=3, dilation=1, dropout=dropout),
                WeightNormTCNBlock(H,    H, expansion=expansion, kernel=3, dilation=2, dropout=dropout)
            )
            tcn_out_ch = H
        else:
            # TCN replaced with a simple projection
            self.tcn_simple = nn.Conv1d(in_c, H, 1)
            tcn_out_ch = H

        # ---- BiLSTM (Experiment C: w/o BiLSTM) ----
        if use_lstm:
            lstm_in_ch = cnn_out_ch + tcn_out_ch
            self.lstm = nn.LSTM(lstm_in_ch, H, 1, batch_first=True, bidirectional=True)
            seq_dim = H * 2   # 128
        else:
            # Without LSTM: direct fusion followed by global pooling
            if use_cnn and use_tcn:
                self.fusion_proj = nn.Conv1d(cnn_out_ch + tcn_out_ch, H, 1)
            elif use_cnn:
                self.fusion_proj = nn.Conv1d(cnn_out_ch, H, 1)
            elif use_tcn:
                self.fusion_proj = nn.Conv1d(tcn_out_ch, H, 1)
            else:
                self.fusion_proj = nn.Conv1d(in_c, H, 1)
            seq_dim = H

        # ---- SE Channel Attention (Experiment B/C: w/o SE) ----
        if use_se:
            self.se = SEAttention(seq_dim, reduction=4)

        # ---- Multi-head Self-Attention (Experiment B/C: w/o MH) ----
        if use_mha:
            if seq_dim % mha_heads != 0:
                mha_heads = max(1, seq_dim // 16)
            self.mha = nn.MultiheadAttention(seq_dim, num_heads=mha_heads,
                                              dropout=dropout, batch_first=True)
        else:
            self.mha = None

        # ---- Attention Feature Fusion Strategy (Experiment B core) ----
        # Only built when both SE and MH are enabled
        if use_se and use_mha and attn_fusion != 'none':
            self.fusion = ATTENTION_FUSION_STRATEGIES[attn_fusion](seq_dim, dropout=dropout)
        else:
            self.fusion = None

        # ---- Attention Pooling ----
        self.attn_pool = SoftmaxAttentionPool(seq_dim)

        # ---- Hand-Crafted Feature Fusion (Experiment C: w/o Feature Fusion) ----
        if use_feat_fusion:
            self.feat_fc = nn.Sequential(
                nn.Linear(feat_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout)
            )
            cls_in_dim = seq_dim + 64
        else:
            cls_in_dim = seq_dim

        # ---- Classification Head ----
        self.classifier = nn.Sequential(
            nn.Linear(cls_in_dim, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 2)
        )

    def forward(self, x, f):
        """
        Args:
          x: (B, seq_len, in_c) raw sensor sequence
          f: (B, feat_dim) hand-crafted rich features
        Returns:
          (B, 2) logits
        """
        xt = x.transpose(1, 2)  # (B, in_c, seq_len)

        # CNN branch
        if self.use_cnn:
            cnn = torch.cat([self.branch3(xt), self.branch5(xt)], dim=1)
            cnn = self.merge_cnn(cnn)  # (B, H, L)
        else:
            cnn = self.cnn_simple(xt)

        # TCN branch
        if self.use_tcn:
            tcn = self.tcn(xt)  # (B, H, L)
        else:
            tcn = self.tcn_simple(xt)

        # BiLSTM
        if self.use_lstm:
            fused = torch.cat([cnn, tcn], dim=1).transpose(1, 2)  # (B, L, 2H)
            lstm_out, _ = self.lstm(fused)  # (B, L, seq_dim)
        else:
            fused = torch.cat([cnn, tcn], dim=1)  # (B, 2H, L)
            lstm_out = self.fusion_proj(fused).transpose(1, 2)   # (B, L, H)
            lstm_out = F.gelu(lstm_out)

        # SE Channel Attention
        if self.use_se:
            se_out = self.se(lstm_out)   # (B, L, dim) — channel reweighted
        else:
            se_out = lstm_out

        # Multi-head Self-Attention
        if self.use_mha and self.mha is not None:
            mh_out, _ = self.mha(lstm_out, lstm_out, lstm_out)  # (B, L, dim)
        else:
            mh_out = lstm_out

        # ---- Attention Feature Fusion (Experiment B core) ----
        if self.fusion is not None:
            # 4 strategies: Additive / ConcatLinear / Gated / SoftmaxAttn
            lstm_out = self.fusion(se_out, mh_out)
        elif self.use_se and self.use_mha:
            # Fallback: simple additive fusion (SE→MH with residual)
            lstm_out = se_out + mh_out
        else:
            # Only one branch active — use it directly
            lstm_out = se_out if self.use_se else mh_out

        # Attention pooling
        ctx = self.attn_pool(lstm_out)

        # Hand-crafted features
        if self.use_feat_fusion:
            feat_emb = self.feat_fc(f)
            ctx = torch.cat([ctx, feat_emb], dim=1)

        return self.classifier(ctx)


# ============================================================
# Training and Evaluation
# ============================================================

def train_and_eval(model, X_tr, y_tr, X_te, y_te, feat_tr, feat_te):
    """
    Train a deep learning model and evaluate on test set.
    Training: 50 epochs, early stopping (patience=8), batch_size=64.
    """
    EPOCHS = 50
    PATIENCE = 8
    BATCH_SIZE = 64

    model = model.to(DEVICE)

    # Class weight to handle imbalance
    pos_count = int(np.sum(y_tr == 1))
    neg_count = int(np.sum(y_tr == 0))
    pos_weight = neg_count / (pos_count + 1e-6)
    class_weight = torch.FloatTensor([1.0, pos_weight]).to(DEVICE)

    train_ds = TensorDataset(
        torch.FloatTensor(X_tr),
        torch.LongTensor(y_tr),
        torch.FloatTensor(feat_tr))
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    ce_loss = nn.CrossEntropyLoss(weight=class_weight)
    focal = FocalLoss(alpha=0.75, gamma=2.0)

    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=20, T_mult=2, eta_min=1e-5)

    best_loss = float('inf')
    best_state = None
    no_improve = 0

    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        for xb, yb, fb in train_dl:
            xb, yb, fb = xb.to(DEVICE), yb.to(DEVICE), fb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb, fb)
            loss = 0.7 * ce_loss(out, yb) + 0.3 * focal(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        avg_loss = epoch_loss / len(train_dl)
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        # Log every 2 epochs or on early stop
        if epoch % 2 == 0 or no_improve >= PATIENCE:
            print(f"      Epoch {epoch+1:3d}: loss={avg_loss:.4f}, best={best_loss:.4f}, "
                  f"lr={optimizer.param_groups[0]['lr']:.6f}, no_improve={no_improve}", flush=True)
        if no_improve >= PATIENCE:
            print(f"      Early stopping at epoch {epoch+1} (no_improve={no_improve})", flush=True)
            break

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        all_preds = []
        X_te_t = torch.FloatTensor(X_te)
        feat_te_t = torch.FloatTensor(feat_te)
        for i in range(0, len(X_te_t), 256):
            xb = X_te_t[i:i+256].to(DEVICE)
            fb = feat_te_t[i:i+256].to(DEVICE)
            preds = model(xb, fb).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
        preds = np.array(all_preds)

    return _calc_metrics(y_te, preds)


def _calc_metrics(y_true, y_pred):
    """Compute Accuracy, F1 (macro), Recall, Specificity, Precision."""
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average='macro', zero_division=0)
    rec  = recall_score(y_true, y_pred, average='macro', zero_division=0)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        spec = 0.0
    return acc, f1, rec, spec, prec


# ============================================================
# 3-Fold Cross-Validation
# ============================================================

def run_kfold(model_config, X, y, feat, desc=''):
    """Run StratifiedKFold(n_splits=3, random_state=42) and return mean/std metrics."""
    kf = StratifiedKFold(n_splits=3, random_state=42, shuffle=True)
    fold_results = []

    for fold, (tr_idx, te_idx) in enumerate(kf.split(X, y)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        feat_tr, feat_te = feat[tr_idx], feat[te_idx]

        # Create fresh model instance per fold (avoid state pollution)
        fresh_model = FullModelBuilder(**model_config)
        t0 = time.time()
        acc, f1, rec, spec, prec = train_and_eval(
            fresh_model, X_tr, y_tr, X_te, y_te, feat_tr, feat_te)
        elapsed = time.time() - t0

        fold_results.append({'acc': acc, 'f1': f1, 'rec': rec, 'spec': spec, 'prec': prec})
        log(f"    Fold {fold+1}: Acc={acc:.4f}, F1={f1:.4f}, Rec={rec:.4f}, "
            f"Spec={spec:.4f} ({elapsed:.1f}s)")

    mean = {k: np.mean([r[k] for r in fold_results]) for k in fold_results[0]}
    std  = {k: np.std ([r[k] for r in fold_results]) for k in fold_results[0]}
    log(f"    Mean: Acc={mean['acc']:.4f}±{std['acc']:.4f}, "
        f"F1={mean['f1']:.4f}±{std['f1']:.4f}")
    return mean, std


# ============================================================
# Dataset Loading
# ============================================================

def load_dataset(name):
    """Load dataset by name; supports MobiFall and UniMiB-SHAR."""
    from dataset_loaders import (
        load_mobifall_dataset, load_unimib_dataset
    )
    candidates = {
        'MobiFall':    ['MobiFall_Dataset_v2.0', 'MobiFall'],
        'UniMiB-SHAR': ['UniMiB SHAR', 'UniMiB-SHAR', 'UniMiB_SHAR'],
    }
    dirs = candidates.get(name, [name])
    data_dir = next(
        (os.path.join(DATASETS_ROOT, d) for d in dirs
         if os.path.exists(os.path.join(DATASETS_ROOT, d))),
        os.path.join(DATASETS_ROOT, dirs[-1])
    )
    log(f"  Data directory: {data_dir}")

    if name == 'MobiFall':
        return load_mobifall_dataset(data_dir)
    elif name == 'UniMiB-SHAR':
        return load_unimib_dataset(data_dir, use_two_class=True)
    else:
        raise ValueError(f"Unknown dataset: {name}")


# ============================================================
# Ablation Experiment Configurations
# ============================================================

def get_ablation_configs():
    """
    Define all ablation experiment configurations.
    Each config: name, category, model kwargs, description.
    """

    # ---- A. TCN Expansion Factor (all others fixed at optimal) ----
    expansion_configs = [
        {'name': 'TCN_expansion_3', 'category': 'A_Expansion',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 3, 'attn_fusion': 'SoftmaxAttn',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'expansion=3'},

        {'name': 'TCN_expansion_4', 'category': 'A_Expansion',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 4, 'attn_fusion': 'SoftmaxAttn',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'expansion=4'},

        {'name': 'TCN_expansion_5', 'category': 'A_Expansion',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 5, 'attn_fusion': 'SoftmaxAttn',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'expansion=5 (baseline)'},

        {'name': 'TCN_expansion_6', 'category': 'A_Expansion',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 6, 'attn_fusion': 'SoftmaxAttn',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'expansion=6'},
    ]

    # ---- B. Attention Feature Fusion Strategy (fixed: expansion=5, SE+MH(8-head)) ----
    # 4 fusion strategies:
    #   SoftmaxAttn  — cross-attention weighted fusion (current FullModel baseline)
    #   Additive     — SE_out + MH_out, equal weight sum
    #   ConcatLinear — [SE_out, MH_out] concat then project to dim
    #   Gated        — learnable gate: gate⊙SE + (1-gate)⊙MH
    attention_configs = [
        {'name': 'Fusion_SoftmaxAttn', 'category': 'B_Attention',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 5, 'attn_fusion': 'SoftmaxAttn',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'Softmax Attention fusion (FullModel baseline)'},

        {'name': 'Fusion_Additive', 'category': 'B_Attention',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 5, 'attn_fusion': 'Additive',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'Additive: SE_out + MH_out, equal weight'},

        {'name': 'Fusion_ConcatLinear', 'category': 'B_Attention',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 5, 'attn_fusion': 'ConcatLinear',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'Concat + Linear: [SE, MH] @ W'},

        {'name': 'Fusion_Gated', 'category': 'B_Attention',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 5, 'attn_fusion': 'Gated',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'Gated: g⊙SE + (1-g)⊙MH'},
    ]

    # ---- C. Module Contribution (fixed: expansion=5, attn_fusion=SoftmaxAttn) ----
    module_configs = [
        {'name': 'FullModel', 'category': 'C_Module',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 5, 'attn_fusion': 'SoftmaxAttn',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'Full model (baseline: SE+MH+SoftmaxAttn fusion)'},

        {'name': 'Module_w/o_CNN', 'category': 'C_Module',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 5, 'attn_fusion': 'SoftmaxAttn',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': False, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'Remove Multi-Scale CNN branch'},

        {'name': 'Module_w/o_TCN', 'category': 'C_Module',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 5, 'attn_fusion': 'SoftmaxAttn',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': False, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'Remove weight_norm TCN branch'},

        {'name': 'Module_w/o_BiLSTM', 'category': 'C_Module',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 5, 'attn_fusion': 'SoftmaxAttn',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': False, 'use_feat_fusion': True},
         'desc': 'Remove BiLSTM'},

        {'name': 'Module_w/o_Attention', 'category': 'C_Module',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 5, 'attn_fusion': 'none',
                    'use_se': False, 'use_mha': False, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'Remove SE + MH entirely (no attention)'},

        {'name': 'Module_w/o_SE', 'category': 'C_Module',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 5, 'attn_fusion': 'none',
                    'use_se': False, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': True},
         'desc': 'Remove SE Channel Attention (MH only)'},

        {'name': 'Module_w/o_FeatFusion', 'category': 'C_Module',
         'config': {'in_c': 0, 'seq_len': 0, 'feat_dim': 0,
                    'expansion': 5, 'attn_fusion': 'SoftmaxAttn',
                    'use_se': True, 'use_mha': True, 'mha_heads': 8,
                    'use_cnn': True, 'use_tcn': True, 'use_lstm': True, 'use_feat_fusion': False},
         'desc': 'Remove hand-crafted feature fusion branch'},
    ]

    all_configs = expansion_configs + attention_configs + module_configs
    return all_configs


# ============================================================
# Run Ablation Experiments on One Dataset
# ============================================================

def run_on_dataset(ds_name):
    log("\n" + "=" * 70)
    log(f"Dataset: {ds_name}")
    log("=" * 70)

    try:
        X, y = load_dataset(ds_name)
    except Exception as e:
        log(f"  [ERROR] Load failed: {e}")
        traceback.print_exc()
        return []

    if X is None or len(X) == 0:
        log("  [ERROR] Empty data, skipping")
        return []

    log(f"  Samples: {len(X)}, Seq length: {X.shape[1]}, Channels: {X.shape[2]}")
    log(f"  Class distribution: Fall={np.sum(y==1)}, Non-fall={np.sum(y==0)}")

    log("\n  Extracting rich features (200+ dims)...")
    feat_raw = extract_rich_features(X)
    scaler = RobustScaler()
    feat = scaler.fit_transform(feat_raw)
    log(f"  Hand-crafted feature dim: {feat.shape[1]}")

    all_configs = get_ablation_configs()
    all_rows = []

    # Run by category for clean logging
    categories = ['A_Expansion', 'B_Attention', 'C_Module']
    category_names = {
        'A_Expansion': 'A. TCN Expansion Factor',
        'B_Attention': 'B. Attention Fusion Strategy',
        'C_Module':     'C. Module Contribution',
    }

    for cat in categories:
        cat_configs = [c for c in all_configs if c['category'] == cat]
        log(f"\n  [{category_names[cat]}] — {len(cat_configs)} configs")

        for cfg in cat_configs:
            model_name = cfg['name']
            log(f"\n  [{model_name}] {cfg['desc']}")

            # Fill in dynamic dimension parameters
            model_config = cfg['config'].copy()
            model_config['in_c'] = X.shape[2]
            model_config['seq_len'] = X.shape[1]
            model_config['feat_dim'] = feat.shape[1]

            try:
                mean, std = run_kfold(model_config, X, y, feat, model_name)
                all_rows.append({
                    'dataset': ds_name,
                    'category': cat,
                    'model': model_name,
                    'description': cfg['desc'],
                    'accuracy': round(mean['acc'], 4),
                    'acc_std': round(std['acc'], 4),
                    'f1': round(mean['f1'], 4),
                    'f1_std': round(std['f1'], 4),
                    'recall': round(mean['rec'], 4),
                    'specificity': round(mean['spec'], 4),
                    'precision': round(mean['prec'], 4),
                })
            except Exception as e:
                log(f"    [ERROR] {model_name}: {e}")
                traceback.print_exc()

        # Per-category summary (live)
        cat_rows = [r for r in all_rows if r['category'] == cat]
        if cat_rows:
            log(f"\n  [{category_names[cat]} Summary (sorted by Accuracy)]")
            log(f"  {'Model':<26} {'Accuracy':>10} {'F1':>10} {'Recall':>10} {'Spec':>10}")
            log(f"  {'-'*60}")
            for row in sorted(cat_rows, key=lambda r: -r['accuracy']):
                log(f"  {row['model']:<26} "
                    f"{row['accuracy']:>10.4f} {row['f1']:>10.4f} "
                    f"{row['recall']:>10.4f} {row['specificity']:>10.4f}")

    # Save results
    df = pd.DataFrame(all_rows)
    save_path = os.path.join(
        RESULTS_DIR,
        f'ablation_v3_{ds_name.lower().replace("-","_").replace(" ","_")}.csv')
    df.to_csv(save_path, index=False)
    log(f"\n  Results saved: {save_path}")

    # Full summary
    log(f"\n  [{ds_name} All Experiments Summary (sorted)]")
    log(f"  {'Category':<12} {'Model':<26} {'Accuracy':>10} {'F1':>10}")
    log(f"  {'-'*62}")
    cat_order = {'A_Expansion': 0, 'B_Attention': 1, 'C_Module': 2}
    for row in sorted(all_rows, key=lambda r: (cat_order[r['category']], -r['accuracy'])):
        cat_label = {'A_Expansion': 'Expansion', 'B_Attention': 'Attention', 'C_Module': 'Module'}[row['category']]
        log(f"  {cat_label:<12} {row['model']:<26} "
            f"{row['accuracy']:>10.4f} {row['f1']:>10.4f}")

    return all_rows


# ============================================================
# Main Entry Point
# ============================================================

def main():
    total_start = time.time()
    all_rows = []

    for ds_name in RUN_DATASETS:
        rows = run_on_dataset(ds_name)
        all_rows.extend(rows)

        if all_rows:
            pd.DataFrame(all_rows).to_csv(
                os.path.join(RESULTS_DIR, 'ablation_v3_all.csv'), index=False)

    total_elapsed = time.time() - total_start
    log("\n" + "=" * 70)
    log("All experiments completed")
    log(f"Total time: {total_elapsed/60:.1f} minutes")
    log(f"Results directory: {RESULTS_DIR}")
    log("=" * 70)

    if all_rows:
        log("\n[Global Best Results (sorted by Accuracy)]")
        df = pd.DataFrame(all_rows)
        log(f"{'Dataset':<14} {'Model':<26} {'Accuracy':>10} {'F1':>10} {'Recall':>10} {'Spec':>10}")
        log("-" * 70)
        for _, row in df.sort_values(['dataset', 'accuracy'], ascending=[True, False]).iterrows():
            log(f"{row['dataset']:<14} {row['model']:<26} "
                f"{row['accuracy']:>10.4f} {row['f1']:>10.4f} "
                f"{row['recall']:>10.4f} {row['specificity']:>10.4f}")

    log(f"\nEnd time: {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == '__main__':
    main()
