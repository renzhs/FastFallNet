"""
FastFallNet 跌倒检测模型训练脚本（自包含，不依赖 train_comparison.py）
==================================================================
直接在脚本内定义模型和所有组件，训练二分类跌倒检测模型。
训练完成后保存 model.pth + scaler_params.pkl 到 api/ 目录。
"""
import os
import sys
import time
import warnings
import traceback
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils import weight_norm
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# 全局异常捕获，确保能看到完整错误信息
def _excepthook(etype, evalue, tb):
    traceback.print_exception(etype, evalue, tb)
    sys.exit(1)
sys.excepthook = _excepthook

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
API_DIR = os.path.join(BASE_DIR, 'api')
os.makedirs(API_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")
print(f"PyTorch: {torch.__version__}")

# ============================================================
# 模型组件定义（与 train_comparison.py 完全一致）
# ============================================================

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce)
        return (self.alpha * (1 - pt) ** self.gamma * ce).mean()

class LightResBlk(nn.Module):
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
    def __init__(self, in_c, hidden_c, expansion=5, kernel=3, dilation=1, dropout=0.2):
        super().__init__()
        mid_c = int(hidden_c * expansion)
        pad = (kernel - 1) * dilation // 2
        self.expand    = weight_norm(nn.Conv1d(in_c, mid_c, 1))
        self.depthwise = weight_norm(nn.Conv1d(mid_c, mid_c, kernel, padding=pad, dilation=dilation))
        self.contract   = weight_norm(nn.Conv1d(mid_c, hidden_c, 1))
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
    def __init__(self, dim, reduction=4):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(dim, dim // reduction), nn.ReLU(),
            nn.Linear(dim // reduction, dim), nn.Sigmoid())
    def forward(self, x):
        w = self.se(x.transpose(1, 2))
        return x * w.unsqueeze(1)

class SoftmaxAttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Linear(dim, 1)
    def forward(self, x):
        a = torch.softmax(self.attn(x), dim=1)
        return (x * a).sum(dim=1)

class FastFallNet(nn.Module):
    def __init__(self, in_c, seq_len, feat_dim, dropout=0.3):
        super().__init__()
        H = 64
        self.branch3 = LightResBlk(in_c, 32, 3)
        self.branch5 = LightResBlk(in_c, 32, 5)
        self.merge_cnn = LightResBlk(64, H)
        self.tcn = nn.Sequential(
            WeightNormTCNBlock(in_c, H, expansion=5, kernel=3, dilation=1, dropout=dropout),
            WeightNormTCNBlock(H,    H, expansion=5, kernel=3, dilation=2, dropout=dropout))
        self.lstm = nn.LSTM(H * 2, H, 1, batch_first=True, bidirectional=True)
        seq_dim = H * 2
        self.se = SEAttention(seq_dim, reduction=4)
        self.mha = nn.MultiheadAttention(seq_dim, num_heads=8, dropout=dropout, batch_first=True)
        self.mha_norm = nn.LayerNorm(seq_dim)
        self.attn_pool = SoftmaxAttentionPool(seq_dim)
        self.feat_fc = nn.Sequential(
            nn.Linear(feat_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.classifier = nn.Sequential(
            nn.Linear(seq_dim + 64, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 2))
    def forward(self, x, f):
        xt = x.transpose(1, 2)
        cnn = self.merge_cnn(torch.cat([self.branch3(xt), self.branch5(xt)], dim=1))
        tcn = self.tcn(xt)
        fused = torch.cat([cnn, tcn], dim=1).transpose(1, 2)
        lstm_out, _ = self.lstm(fused)
        lstm_out = self.se(lstm_out)
        attn_out, _ = self.mha(lstm_out, lstm_out, lstm_out)
        lstm_out = self.mha_norm(lstm_out + attn_out)
        ctx = self.attn_pool(lstm_out)
        feat_emb = self.feat_fc(f)
        return self.classifier(torch.cat([ctx, feat_emb], dim=1))

# ============================================================
# 特征提取函数（与 train_comparison.py 完全一致）
# ============================================================

def _zcr(sig):
    return float(np.sum(np.abs(np.diff(np.sign(sig)))) / (2 * max(len(sig), 1)))
def _peak_cnt(sig):
    thr = np.std(sig) * 0.5
    p = 0
    for i in range(1, len(sig) - 1):
        if sig[i] > sig[i-1] and sig[i] > sig[i+1] and sig[i] > thr:
            p += 1
    return float(p)
def _wave_len(sig):
    return float(np.sum(np.abs(np.diff(sig))))
def _ssc(sig):
    d = np.diff(sig)
    return float(np.sum(np.abs(np.diff(np.sign(d)))))
def _skew(sig):
    mu, s = np.mean(sig), np.std(sig)
    return 0.0 if s < 1e-10 else float(np.mean(((sig - mu) / s) ** 3))
def _kurt(sig):
    mu, s = np.mean(sig), np.std(sig)
    return 0.0 if s < 1e-10 else float(np.mean(((sig - mu) / s) ** 4) - 3.0)

def extract_rich_features(X):
    N, W, C = X.shape
    all_feats = []
    for i in range(N):
        sample = X[i]
        feat = []
        for ch in range(C):
            s = sample[:, ch]
            feat.extend([
                np.mean(s), np.std(s), np.var(s), np.max(s), np.min(s),
                np.max(s) - np.min(s), float(np.sqrt(np.mean(s**2))),
                float(np.percentile(s, 25)), float(np.median(s)),
                float(np.percentile(s, 75)),
                float(np.percentile(s, 75) - np.percentile(s, 25)),
                float(np.sum(np.abs(np.diff(s)))),
                float(np.argmax(s))/len(s), float(np.argmin(s))/len(s),
                float(np.sum(np.abs(s))),
                float(np.mean(np.abs(s - np.mean(s)))),
                _zcr(s), _peak_cnt(s), _wave_len(s), _ssc(s), _skew(s), _kurt(s),
            ])
        # 频域
        for ch in range(C):
            s = sample[:, ch]
            fft_v = np.abs(np.fft.rfft(s))
            fft_s = np.sum(fft_v) + 1e-12
            H = len(fft_v)
            feat.extend([
                fft_v[0]/fft_s, np.sum(fft_v[:max(1,H//4)])/fft_s,
                np.sum(fft_v[H//4:H//2])/fft_s, np.sum(fft_v[H//2:3*H//4])/fft_s,
                np.sum(fft_v[3*H//4:])/fft_s, float(np.argmax(fft_v))/(H+1),
                0.0, 0.0,
            ])
        # 幅值向量
        if C >= 3:
            an = np.sqrt(np.sum(sample[:,:3]**2, axis=1))
            feat.extend([
                np.mean(an), np.std(an), np.max(an), np.min(an),
                np.max(an)-np.min(an), float(np.sqrt(np.mean(an**2))),
                float(np.argmax(an))/W, _zcr(an-np.mean(an)), _peak_cnt(an),
            ])
        # 相关性
        for ci in range(C):
            for cj in range(ci+1, min(C,4)):
                corr = np.corrcoef(sample[:,ci], sample[:,cj])[0,1]
                feat.append(0.0 if np.isnan(corr) else float(corr))
        # 分段 RMS
        sl = W // 4
        for ch in range(min(C,3)):
            for seg in range(4):
                sd = sample[seg*sl:(seg+1)*sl, ch]
                feat.append(float(np.sqrt(np.mean(sd**2))))
        all_feats.append(feat)
    arr = np.array(all_feats, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)

# ============================================================
# 数据加载
# ============================================================

from dataset_loaders import load_mobifall_dataset

MOBIFALL_ROOT = os.path.join(BASE_DIR, '..', 'datasets', 'MobiFall')
if not os.path.exists(MOBIFALL_ROOT):
    MOBIFALL_ROOT = os.path.join(os.path.dirname(BASE_DIR), 'datasets', 'MobiFall')
# 论文数据集路径（备选）
if not os.path.exists(MOBIFALL_ROOT):
    MOBIFALL_ROOT = r'E:\个人资料\论文\再出发\Fall-Detection\datasets\MobiFall'

print(f"Loading dataset: {MOBIFALL_ROOT}")
X, y = load_mobifall_dataset(MOBIFALL_ROOT, window_size=150, stride=75, target_freq=50)
print(f"Dataset: {X.shape}, Fall={np.sum(y==1)}, Non-fall={np.sum(y==0)}")

# ============================================================
# 特征提取 + 归一化
# ============================================================

print("Extracting rich features...")
feat_raw = extract_rich_features(X)
scaler = RobustScaler()
feat_norm = scaler.fit_transform(feat_raw)
print(f"Feature dim: {feat_norm.shape[1]}")

# 保存 scaler
SCALER_PATH = os.path.join(API_DIR, 'scaler_params.pkl')
with open(SCALER_PATH, 'wb') as f:
    pickle.dump({'center_': scaler.center_, 'scale_': scaler.scale_}, f)
print(f"Scaler saved: {SCALER_PATH}")

# ============================================================
# 训练/验证 划分
# ============================================================

X_tr, X_val, y_tr, y_val, f_tr, f_val = train_test_split(
    X, y, feat_norm, test_size=0.2, random_state=42, stratify=y)

pos = np.sum(y_tr == 1)
neg = np.sum(y_tr == 0)
pos_weight = float(neg) / (pos + 1e-6)
class_weight = torch.FloatTensor([1.0, pos_weight]).to(DEVICE)
print(f"Train: Fall={pos}, Non-fall={neg}, pos_weight={pos_weight:.2f}")
print(f"Val: Fall={np.sum(y_val==1)}, Non-fall={np.sum(y_val==0)}")

train_ds = TensorDataset(torch.FloatTensor(X_tr), torch.LongTensor(y_tr), torch.FloatTensor(f_tr))
val_ds = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val), torch.FloatTensor(f_val))
train_dl = DataLoader(train_ds, batch_size=64, shuffle=True, drop_last=False)
val_dl = DataLoader(val_ds, batch_size=256, shuffle=False)

# ============================================================
# 训练
# ============================================================

model = FastFallNet(in_c=3, seq_len=150, feat_dim=feat_norm.shape[1], dropout=0.3).to(DEVICE)
print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
ce_loss = nn.CrossEntropyLoss(weight=class_weight)
focal = FocalLoss(alpha=0.75, gamma=2.0)
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2, eta_min=1e-5)

EPOCHS = 80
PATIENCE = 15
best_val_loss = float('inf')
best_state = None
no_improve = 0

print("\n" + "=" * 60)
print("Training FastFallNet (binary fall detection)")
print("=" * 60)
t0 = time.time()

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for xb, yb, fb in train_dl:
        xb, yb, fb = xb.to(DEVICE), yb.to(DEVICE), fb.to(DEVICE)
        optimizer.zero_grad()
        out = model(xb, fb)
        loss = 0.7 * ce_loss(out, yb) + 0.3 * focal(out, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item()
    scheduler.step()

    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb, fb in val_dl:
            xb, yb, fb = xb.to(DEVICE), yb.to(DEVICE), fb.to(DEVICE)
            out = model(xb, fb)
            val_loss += ce_loss(out, yb).item()
            correct += (out.argmax(dim=1) == yb).sum().item()
            total += yb.size(0)

    avg_tl = train_loss / len(train_dl)
    avg_vl = val_loss / len(val_dl)
    val_acc = correct / total

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d}/{EPOCHS} | "
              f"TrainLoss: {avg_tl:.4f} | ValLoss: {avg_vl:.4f} | ValAcc: {val_acc:.4f}")

    if avg_vl < best_val_loss:
        best_val_loss = avg_vl
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        no_improve = 0
    else:
        no_improve += 1
        if no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

if best_state:
    model.load_state_dict(best_state)

elapsed = time.time() - t0
print(f"\nTraining done in {elapsed/60:.1f} min | Best ValLoss: {best_val_loss:.4f}")

# ============================================================
# 验证集评估
# ============================================================

from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix

model.eval()
all_preds = []
with torch.no_grad():
    for xb, yb, fb in val_dl:
        xb, fb = xb.to(DEVICE), fb.to(DEVICE)
        preds = model(xb, fb).argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)

acc = accuracy_score(y_val, all_preds)
f1 = f1_score(y_val, all_preds, average='macro')
rec = recall_score(y_val, all_preds, average='macro')
prec = precision_score(y_val, all_preds, average='macro')
cm = confusion_matrix(y_val, all_preds)
tn, fp, fn, tp = cm.ravel()
spec = tn / (tn + fp) if (tn + fp) > 0 else 0

print("\n[Validation Results]")
print(f"  Accuracy:     {acc:.4f}")
print(f"  F1-Score:     {f1:.4f}")
print(f"  Recall:       {rec:.4f}")
print(f"  Specificity:  {spec:.4f}")
print(f"  Precision:    {prec:.4f}")
print(f"  Confusion:    TP={tp}  FN={fn}  TN={tn}  FP={fp}")

# ============================================================
# 保存模型
# ============================================================

MODEL_PATH = os.path.join(API_DIR, 'model.pth')
torch.save(best_state, MODEL_PATH)
print(f"\nModel saved: {MODEL_PATH}")
print("\nAll done! You can now start the API: cd api && python app.py")
