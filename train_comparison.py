"""
SOTA Comparison Script v2 — FastFallNet vs. Baselines
======================================================

Ablation study optimal configuration (fixed):
  - TCN Expansion Factor = 5
  - Attention Strategy   = SoftmaxAttn

FastFallNet-aligned improvements:
  1. weight_norm TCN (replaces BatchNorm, from FastFallNet)
  2. SE Channel Attention (channel re-calibration)
  3. Multi-head Attention (8-head, residual connection)
  4. Loss: 0.7 × CrossEntropy + 0.3 × FocalLoss (class imbalance)
  5. LR schedule: CosineAnnealingWarmRestarts (T_0=20, T_mult=2)
  6. Gradient clipping (clip_grad_norm)
  7. Training: 80 epochs + early stopping (patience=15)
  8. batch_size: 64
  9. Feature extraction: 200+ rich hand-crafted features
  10. Class-weighted CrossEntropy (class imbalance)

Comparison methods:
  1. Traditional ML: SVM, Random Forest, KNN, Gradient Boosting, MLP
  2. Our model: FastFallNet (full model, optimal config)

Evaluation (aligned with ablation study):
  - StratifiedKFold(n_splits=3, random_state=42)
  - RobustScaler
  - Metrics: Accuracy, F1-Score, Recall, Specificity, Precision

Supported datasets: MobiFall, SisFall, UMAFall, UniMiB-SHAR

Usage:
  python train_comparison.py MobiFall
  python train_comparison.py SisFall
  python train_comparison.py UMAFall
  python train_comparison.py UniMiB-SHAR
  python train_comparison.py all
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
ALL_DATASETS = ['MobiFall', 'UniMiB-SHAR', 'UMAFall', 'SisFall']
RUN_DATASETS = ALL_DATASETS if TARGET.lower() == 'all' else [TARGET]

# ====================== Logging (tee to file + stdout) ======================
LOG_FILE = os.path.join(LOG_DIR, f'comparison_final_{TARGET.lower()}.txt')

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
log("SOTA Comparison v2 — FastFallNet Fall Detection")
log(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
log(f"Target dataset(s): {RUN_DATASETS}")
log("=" * 70)
log("\n[Ablation Study Optimal Config (fixed)]")
log("  TCN Expansion Factor = 5")
log("  Attention Strategy   = SoftmaxAttn")
log("\n[FastFallNet-aligned Improvements]")
log("  weight_norm TCN | SE Channel Attention | Multi-head Attention (8-head)")
log("  FocalLoss hybrid | CosineAnnealingWarmRestarts | Early stopping (patience=15)")
log("  batch_size=64 | 80 epochs | 200+ rich features | class-weighted loss")
log("\n[Evaluation Strategy]")
log("  StratifiedKFold(n_splits=3, random_state=42)")
log("  Metrics: Accuracy, F1-Score, Recall, Specificity, Precision")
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
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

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

def _zero_crossing_rate(sig):
    """Zero Crossing Rate."""
    return float(np.sum(np.abs(np.diff(np.sign(sig)))) / (2 * max(len(sig), 1)))

def _peak_count(sig):
    """Peak count above adaptive threshold."""
    threshold = np.std(sig) * 0.5
    peaks = 0
    for i in range(1, len(sig) - 1):
        if sig[i] > sig[i-1] and sig[i] > sig[i+1] and sig[i] > threshold:
            peaks += 1
    return float(peaks)

def _waveform_length(sig):
    """Waveform Length — sum of absolute first differences."""
    return float(np.sum(np.abs(np.diff(sig))))

def _slope_sign_changes(sig):
    """Slope Sign Changes."""
    diff = np.diff(sig)
    return float(np.sum(np.abs(np.diff(np.sign(diff)))))

def _skewness(sig):
    """Skewness."""
    mu, s = np.mean(sig), np.std(sig)
    return 0.0 if s < 1e-10 else float(np.mean(((sig - mu) / s) ** 3))

def _kurtosis(sig):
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
            sig = sample[:, ch]
            feat.extend([
                np.mean(sig), np.std(sig), np.var(sig),
                np.max(sig), np.min(sig),
                np.max(sig) - np.min(sig),                  # peak-to-peak
                float(np.sqrt(np.mean(sig ** 2))),           # RMS
                float(np.percentile(sig, 25)),                # Q1
                float(np.median(sig)),
                float(np.percentile(sig, 75)),                # Q3
                float(np.percentile(sig, 75) - np.percentile(sig, 25)),  # IQR
                float(np.sum(np.abs(np.diff(sig)))),           # total variation
                float(np.argmax(sig)) / len(sig),
                float(np.argmin(sig)) / len(sig),
                float(np.sum(np.abs(sig))),
                float(np.mean(np.abs(sig - np.mean(sig)))),    # MAD
                _zero_crossing_rate(sig),
                _peak_count(sig),
                _waveform_length(sig),
                _slope_sign_changes(sig),
                _skewness(sig),
                _kurtosis(sig),
            ])

        # ---- Frequency-domain features (8 per channel) ----
        for ch in range(C):
            sig = sample[:, ch]
            if HAS_SCIPY and len(sig) >= 8:
                freqs, psd = sp_signal.periodogram(sig, fs=50.0)
                total_power = np.sum(psd) + 1e-12
                feat.extend([
                    np.sum(psd[freqs < 1]) / total_power,
                    np.sum(psd[(freqs >= 0.5) & (freqs < 3)]) / total_power,
                    np.sum(psd[(freqs >= 3) & (freqs < 8)]) / total_power,
                    np.sum(psd[(freqs >= 8) & (freqs < 15)]) / total_power,
                    np.sum(psd[freqs >= 15]) / total_power,
                ])
                dom_idx = np.argmax(psd)
                feat.append(float(freqs[dom_idx]) if len(freqs) > 0 else 0.0)  # dominant freq
                feat.append(float(np.sum(freqs * psd) / total_power))             # spectral centroid
                psd_norm = psd / (total_power + 1e-12)
                psd_norm = psd_norm[psd_norm > 0]
                feat.append(float(-np.sum(psd_norm * np.log2(psd_norm + 1e-12))))  # spectral entropy
            else:
                fft_v = np.abs(np.fft.rfft(sig))
                fft_s = np.sum(fft_v) + 1e-12
                H = len(fft_v)
                feat.extend([
                    fft_v[0] / fft_s,
                    np.sum(fft_v[:max(1, H//4)]) / fft_s,
                    np.sum(fft_v[H//4:H//2]) / fft_s,
                    np.sum(fft_v[H//2:3*H//4]) / fft_s,
                    np.sum(fft_v[3*H//4:]) / fft_s,
                    float(np.argmax(fft_v)) / (H + 1),
                    0.0, 0.0,
                ])

        # ---- Magnitude vector features (acc + gyro) ----
        if C >= 3:
            acc_norm = np.sqrt(np.sum(sample[:, :3] ** 2, axis=1))
            feat.extend([
                np.mean(acc_norm), np.std(acc_norm),
                np.max(acc_norm), np.min(acc_norm),
                np.max(acc_norm) - np.min(acc_norm),
                float(np.sqrt(np.mean(acc_norm ** 2))),
                float(np.argmax(acc_norm)) / W,
                _zero_crossing_rate(acc_norm - np.mean(acc_norm)),
                _peak_count(acc_norm),
            ])
        if C >= 6:
            gyro_norm = np.sqrt(np.sum(sample[:, 3:6] ** 2, axis=1))
            feat.extend([
                np.mean(gyro_norm), np.std(gyro_norm),
                np.max(gyro_norm), np.min(gyro_norm),
                np.max(gyro_norm) - np.min(gyro_norm),
                float(np.argmax(gyro_norm)) / W,
            ])

        # ---- Inter-channel correlation ----
        for ci in range(C):
            for cj in range(ci + 1, min(C, 4)):
                corr = np.corrcoef(sample[:, ci], sample[:, cj])[0, 1]
                feat.append(0.0 if np.isnan(corr) else float(corr))

        # ---- Segmented RMS (4 segments x min(3, C) channels) ----
        seg_len = W // 4
        for ch in range(min(C, 3)):
            for seg in range(4):
                s_data = sample[seg*seg_len:(seg+1)*seg_len, ch]
                feat.append(float(np.sqrt(np.mean(s_data ** 2))))

        all_feats.append(feat)

    arr = np.array(all_feats, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)


# ============================================================
# Model Components
# ============================================================

class FocalLoss(nn.Module):
    """Focal Loss for class imbalance: FL(pt) = -alpha * (1-pt)^gamma * CE(pt)."""
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()


class LightResBlk(nn.Module):
    """Lightweight residual block: Conv-BN-GELU-Conv-BN + skip connection."""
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
        self.expand    = weight_norm(nn.Conv1d(in_c, mid_c, 1))
        self.depthwise = weight_norm(nn.Conv1d(mid_c, mid_c, kernel, padding=pad, dilation=dilation))
        self.contract  = weight_norm(nn.Conv1d(mid_c, hidden_c, 1))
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
    """Squeeze-and-Excitation Channel Attention (from FastFallNet)."""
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
        # x: (B, seq_len, dim) -> (B, dim) -> broadcast
        w = self.se(x.transpose(1, 2))
        return x * w.unsqueeze(1)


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
# Full Model — FastFallNet (optimal config)
# ============================================================
class FastFallNet(nn.Module):
    """
    FastFallNet: Multi-Branch CNN + WeightNorm-TCN + BiLSTM + SE + MHA + Softmax-Attn
    - TCN expansion = 5 (ablation study optimal)
    - Attention = SoftmaxAttn (ablation study optimal)
    - SE Channel Attention + Multi-head Attention
    - weight_norm TCN
    """
    def __init__(self, in_c, seq_len, feat_dim, dropout=0.3):
        super().__init__()
        H = 64
        # Multi-branch CNN (kernel 3 + kernel 5)
        self.branch3 = LightResBlk(in_c, 32, 3)
        self.branch5 = LightResBlk(in_c, 32, 5)
        self.merge_cnn = LightResBlk(64, H)
        # WeightNorm-TCN branch (2 layers, expansion=5)
        self.tcn = nn.Sequential(
            WeightNormTCNBlock(in_c, H, expansion=5, kernel=3, dilation=1, dropout=dropout),
            WeightNormTCNBlock(H,    H, expansion=5, kernel=3, dilation=2, dropout=dropout)
        )
        # BiLSTM
        self.lstm = nn.LSTM(H * 2, H, 1, batch_first=True, bidirectional=True)
        seq_dim = H * 2  # 128
        # SE Channel Attention
        self.se = SEAttention(seq_dim, reduction=4)
        # Multi-head Attention (8-head)
        self.mha = nn.MultiheadAttention(seq_dim, num_heads=8, dropout=dropout, batch_first=True)
        self.mha_norm = nn.LayerNorm(seq_dim)
        # Attention pooling
        self.attn_pool = SoftmaxAttentionPool(seq_dim)
        # Hand-crafted feature branch
        self.feat_fc = nn.Sequential(
            nn.Linear(feat_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout)
        )
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(seq_dim + 64, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 2)
        )

    def forward(self, x, f):
        xt = x.transpose(1, 2)                          # (B, C, L)
        # CNN branch
        cnn = self.merge_cnn(torch.cat([self.branch3(xt), self.branch5(xt)], dim=1))  # (B, H, L)
        # TCN branch
        tcn = self.tcn(xt)                               # (B, H, L)
        # Fuse -> BiLSTM
        fused = torch.cat([cnn, tcn], dim=1).transpose(1, 2)   # (B, L, 2H)
        lstm_out, _ = self.lstm(fused)                   # (B, L, seq_dim)
        # SE Channel Attention
        lstm_out = self.se(lstm_out)
        # Multi-head Attention + residual
        attn_out, _ = self.mha(lstm_out, lstm_out, lstm_out)
        lstm_out = self.mha_norm(lstm_out + attn_out)
        # Attention pooling
        ctx = self.attn_pool(lstm_out)                   # (B, seq_dim)
        # Hand-crafted features
        feat_emb = self.feat_fc(f)                        # (B, 64)
        return self.classifier(torch.cat([ctx, feat_emb], dim=1))




# ============================================================
# Training and Evaluation Functions
# ============================================================

def train_and_eval_dl(model, X_tr, y_tr, X_te, y_te, feat_tr, feat_te):
    """
    Train deep learning model and evaluate.
    Strategy (aligned with FastFallNet):
      - 80 epochs + early stopping (patience=15)
      - batch_size=64
      - 0.7*CrossEntropy + 0.3*FocalLoss
      - CosineAnnealingWarmRestarts (T_0=20, T_mult=2)
      - Gradient clipping clip_grad_norm=1.0
      - Class-weighted CrossEntropy
    """
    EPOCHS = 80
    PATIENCE = 15
    BATCH_SIZE = 64

    model = model.to(DEVICE)

    # Class weight to handle imbalance
    pos_count = int(np.sum(y_tr == 1))
    neg_count = int(np.sum(y_tr == 0))
    pos_weight = neg_count / (pos_count + 1e-6)
    class_weight = torch.FloatTensor([1.0, pos_weight]).to(DEVICE)

    train_ds = TensorDataset(
        torch.FloatTensor(X_tr), torch.LongTensor(y_tr), torch.FloatTensor(feat_tr))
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
        if no_improve >= PATIENCE:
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


def train_and_eval_ml(clf, feat_tr, y_tr, feat_te, y_te):
    """Train and evaluate a traditional ML model."""
    clf.fit(feat_tr, y_tr)
    preds = clf.predict(feat_te)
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
# 3-Fold Cross-Validation (unified entry point)
# ============================================================
def run_kfold(model_type, model_factory, X, y, feat, desc=''):
    """Run StratifiedKFold(n_splits=3, random_state=42), return mean/std metrics."""
    kf = StratifiedKFold(n_splits=3, random_state=42, shuffle=True)
    fold_results = []

    for fold, (tr_idx, te_idx) in enumerate(kf.split(X, y)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        feat_tr, feat_te = feat[tr_idx], feat[te_idx]

        t0 = time.time()
        if model_type == 'dl':
            model = model_factory(in_c=X.shape[2], seq_len=X.shape[1], feat_dim=feat.shape[1])
            acc, f1, rec, spec, prec = train_and_eval_dl(
                model, X_tr, y_tr, X_te, y_te, feat_tr, feat_te)
        else:
            clf = model_factory()
            acc, f1, rec, spec, prec = train_and_eval_ml(clf, feat_tr, y_tr, feat_te, y_te)
        elapsed = time.time() - t0

        fold_results.append({'acc': acc, 'f1': f1, 'rec': rec, 'spec': spec, 'prec': prec})
        log(f"    Fold {fold+1}: Acc={acc:.4f}, F1={f1:.4f}, Rec={rec:.4f}, "
            f"Spec={spec:.4f} ({elapsed:.1f}s)")

    mean = {k: np.mean([r[k] for r in fold_results]) for k in fold_results[0]}
    std  = {k: np.std([r[k] for r in fold_results]) for k in fold_results[0]}
    log(f"    Mean: Acc={mean['acc']:.4f}±{std['acc']:.4f}, F1={mean['f1']:.4f}±{std['f1']:.4f}")
    return mean, std


# ============================================================
# Dataset Loading
# ============================================================
def load_dataset(name):
    """Load dataset by name; supports MobiFall, SisFall, UMAFall, UniMiB-SHAR."""
    from dataset_loaders import (
        load_mobifall_dataset, load_sisfall_dataset,
        load_umafall_dataset, load_unimib_dataset
    )
    candidates = {
        'MobiFall':    ['MobiFall_Dataset_v2.0', 'MobiFall'],
        'SisFall':     ['SisFall_dataset', 'SisFall'],
        'UMAFall':     ['UMAFall_dataset', 'UMAFall'],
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
    elif name == 'SisFall':
        return load_sisfall_dataset(data_dir)
    elif name == 'UMAFall':
        return load_umafall_dataset(data_dir)
    elif name == 'UniMiB-SHAR':
        return load_unimib_dataset(data_dir, use_two_class=True)
    else:
        raise ValueError(f"Unknown dataset: {name}")


# ============================================================
# Comparison Model Configurations
# ============================================================
def get_dl_models():
    """Deep learning models for comparison."""
    return {
        'FastFallNet': lambda **kw: FastFallNet(**kw),
    }

def get_ml_models():
    """Traditional ML models for comparison."""
    return {
        'SVM':               lambda: SVC(kernel='rbf', C=10, gamma='scale',
                                         probability=True, random_state=42),
        'Random Forest':     lambda: RandomForestClassifier(
                                         n_estimators=300, max_depth=20,
                                         min_samples_split=3, class_weight='balanced',
                                         random_state=42, n_jobs=-1),
        'KNN':               lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        'Gradient Boosting': lambda: GradientBoostingClassifier(
                                         n_estimators=300, learning_rate=0.05,
                                         max_depth=5, subsample=0.8,
                                         min_samples_split=4, random_state=42),
        'MLP':               lambda: MLPClassifier(
                                         hidden_layer_sizes=(512, 256, 128, 64),
                                         activation='relu', solver='adam', alpha=1e-4,
                                         batch_size=64, max_iter=200, random_state=42,
                                         early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=15),
    }


# ============================================================
# Run All Comparison Experiments on One Dataset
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

    all_rows = []

    # ---- Proposed Method ----
    log("\n  [Proposed Method]")
    for model_name, model_factory in get_dl_models().items():
        log(f"\n  [{model_name}]")
        try:
            mean, std = run_kfold('dl', model_factory, X, y, feat, model_name)
            all_rows.append({
                'dataset': ds_name, 'model': model_name, 'type': 'DL',
                'accuracy': round(mean['acc'], 4), 'acc_std': round(std['acc'], 4),
                'f1': round(mean['f1'], 4), 'f1_std': round(std['f1'], 4),
                'recall': round(mean['rec'], 4),
                'specificity': round(mean['spec'], 4),
                'precision': round(mean['prec'], 4),
            })
        except Exception as e:
            log(f"    [ERROR] {model_name}: {e}")
            traceback.print_exc()

    # ---- Traditional ML Baselines ----
    log("\n  [Traditional ML Baselines]")
    for model_name, model_factory in get_ml_models().items():
        log(f"\n  [{model_name}]")
        try:
            mean, std = run_kfold('ml', model_factory, X, y, feat, model_name)
            all_rows.append({
                'dataset': ds_name, 'model': model_name, 'type': 'ML',
                'accuracy': round(mean['acc'], 4), 'acc_std': round(std['acc'], 4),
                'f1': round(mean['f1'], 4), 'f1_std': round(std['f1'], 4),
                'recall': round(mean['rec'], 4),
                'specificity': round(mean['spec'], 4),
                'precision': round(mean['prec'], 4),
            })
        except Exception as e:
            log(f"    [ERROR] {model_name}: {e}")
            traceback.print_exc()

    # Live save
    df = pd.DataFrame(all_rows)
    save_path = os.path.join(
        RESULTS_DIR,
        f'comparison_final_{ds_name.lower().replace("-","_").replace(" ","_")}.csv')
    df.to_csv(save_path, index=False)
    log(f"\n  Results saved: {save_path}")

    # Summary
    log(f"\n  [{ds_name} Comparison Results Summary]")
    log(f"  {'Model':<22} {'Type':<5} {'Accuracy':>10} {'F1':>10} {'Recall':>10} {'Spec':>10}")
    log(f"  {'-'*66}")
    for row in sorted(all_rows, key=lambda r: -r['accuracy']):
        log(f"  {row['model']:<22} {row['type']:<5} "
            f"{row['accuracy']:>10.4f} {row['f1']:>10.4f} "
            f"{row['recall']:>10.4f} {row['specificity']:>10.4f}")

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
                os.path.join(RESULTS_DIR, 'comparison_final_all.csv'), index=False)

    total_elapsed = time.time() - total_start
    log("\n" + "=" * 70)
    log("All experiments completed")
    log(f"Total time: {total_elapsed/60:.1f} minutes")
    log(f"Results directory: {RESULTS_DIR}")
    log("=" * 70)

    if all_rows:
        log("\n[Global Best Results (sorted by Accuracy)]")
        df = pd.DataFrame(all_rows)
        log(f"{'Dataset':<14} {'Model':<22} {'Accuracy':>10} {'F1':>10} {'Recall':>10} {'Spec':>10}")
        log("-" * 70)
        for _, row in df.sort_values(['dataset', 'accuracy'], ascending=[True, False]).iterrows():
            log(f"{row['dataset']:<14} {row['model']:<22} "
                f"{row['accuracy']:>10.4f} {row['f1']:>10.4f} "
                f"{row['recall']:>10.4f} {row['specificity']:>10.4f}")

    log(f"\nEnd time: {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == '__main__':
    main()
