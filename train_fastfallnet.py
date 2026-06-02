"""
train_fastfallnet.py — 训练 FastFallNet 二分类跌倒检测模型

用法:
    python train_fastfallnet.py --data_dir E:/个人资料/论文/再出发/Fall-Detection/datasets/MobiFall
"""
import os, sys, argparse, time, warnings, pickle, traceback
warnings.filterwarnings('ignore')
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# ── 路径设置 ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
API_DIR    = os.path.join(SCRIPT_DIR, 'api')
FALL_DIR   = SCRIPT_DIR

sys.path.insert(0, API_DIR)
sys.path.insert(0, FALL_DIR)

from dataset_loaders   import load_mobifall_dataset
from api.inference    import extract_rich_features
from api.model_components import FastFallNet, FocalLoss
from torch.utils.data      import DataLoader, TensorDataset
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics       import (accuracy_score, f1_score,
                                  recall_score, precision_score, confusion_matrix)
import torch, numpy as np

# ── 超参数 ──────────────────────────────────────────────────────────────────────
WINDOW_SIZE = 150
STRIDE      = 75
TARGET_FREQ  = 50
BATCH_SIZE   = 64
EPOCHS       = 80
LR            = 3e-4
WEIGHT_DECAY = 1e-3
PATIENCE     = 15
FOCAL_ALPHA  = 0.75
FOCAL_GAMMA  = 2.0
CE_WEIGHT     = 0.7
FOCAL_WEIGHT  = 0.3
T0            = 20
T_MULT        = 2
ETA_MIN       = 1e-5
DROPOUT       = 0.3
DEVICE        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── 日志 ────────────────────────────────────────────────────────────────────────
def log(msg, f=None):
    print(msg, flush=True)
    if f:
        f.write(msg + '\n')
        f.flush()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True,
                        help='MobiFall 数据集根目录')
    parser.add_argument('--epochs',    type=int, default=EPOCHS)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--lr',         type=float, default=LR)
    parser.add_argument('--no_cuda',    action='store_true')
    args = parser.parse_args()

    if args.no_cuda:
        global DEVICE
        DEVICE = torch.device('cpu')

    timestamp = time.strftime('%Y%m%d_%H%M%S')
    log_path  = os.path.join(SCRIPT_DIR, f'training_{timestamp}.log')
    log_f     = open(log_path, 'w', encoding='utf-8')

    log('=' * 70, log_f)
    log(f'FastFallNet Training — {timestamp}', log_f)
    log(f'Device: {DEVICE}', log_f)
    log('=' * 70, log_f)

    # ── 1. 加载数据 ───────────────────────────────────────────────────────────
    log('\n[1/5] Loading MobiFall dataset...', log_f)
    try:
        X, y = load_mobifall_dataset(
            args.data_dir, window_size=WINDOW_SIZE,
            stride=STRIDE, target_freq=TARGET_FREQ)
    except Exception as e:
        log(f'ERROR loading dataset: {e}', log_f)
        sys.exit(1)

    n_fall   = int(np.sum(y == 1))
    n_nofall = int(np.sum(y == 0))
    log(f'  Samples: {len(X)}  Fall={n_fall}  Non-fall={n_nofall}', log_f)
    log(f'  X shape: {X.shape}', log_f)

    # ── 2. 提取手工特征 ────────────────────────────────────────────────────────
    log('\n[2/5] Extracting handcrafted features...', log_f)
    t0 = time.time()
    feat_raw = extract_rich_features(X)  # (N, feat_dim)
    log(f'  Feature shape: {feat_raw.shape}  ({time.time()-t0:.1f}s)', log_f)

    # ── 3. 标准化特征 + 保存 scaler ──────────────────────────────────────────
    log('\n[3/5] Fitting RobustScaler...', log_f)
    scaler = RobustScaler()
    feat_norm = scaler.fit_transform(feat_raw)
    SCALER_PATH = os.path.join(API_DIR, 'scaler_params.pkl')
    with open(SCALER_PATH, 'wb') as f:
        pickle.dump({'center_': scaler.center_, 'scale_': scaler.scale_}, f)
    log(f'  Scaler saved: {SCALER_PATH}', log_f)

    # ── 4. 划分训练/验证集 ────────────────────────────────────────────────────
    log('\n[4/5] Splitting train/val (80/20)...', log_f)
    X_tr, X_val, y_tr, y_val, f_tr, f_val = train_test_split(
        X, y, feat_norm, test_size=0.2, random_state=42, stratify=y)
    pos = int(np.sum(y_tr == 1))
    neg = int(np.sum(y_tr == 0))
    pos_weight = float(neg) / (pos + 1e-6)
    log(f'  Train: Fall={pos}  Non-fall={neg}', log_f)
    log(f'  Val:   Fall={int(np.sum(y_val==1))}  Non-fall={int(np.sum(y_val==0))}', log_f)
    log(f'  pos_weight={pos_weight:.2f}', log_f)

    # DataLoader
    train_ds = TensorDataset(torch.FloatTensor(X_tr),
                            torch.LongTensor(y_tr),
                            torch.FloatTensor(f_tr))
    val_ds   = TensorDataset(torch.FloatTensor(X_val),
                            torch.LongTensor(y_val),
                            torch.FloatTensor(f_val))
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size * 2, shuffle=False)

    # ── 5. 构建模型 ────────────────────────────────────────────────────────────
    log('\n[5/5] Building FastFallNet...', log_f)
    feat_dim = feat_norm.shape[1]
    model = FastFallNet(in_c=3, seq_len=WINDOW_SIZE,
                         feat_dim=feat_dim, dropout=DROPOUT).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    log(f'  Params: {n_params:,}', log_f)
    log(f'  feat_dim={feat_dim}  dropout={DROPOUT}', log_f)

    # 优化器 / 损失 / 调度器
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=args.lr, weight_decay=WEIGHT_DECAY)
    ce_loss  = torch.nn.CrossEntropyLoss(
        weight=torch.FloatTensor([1.0, pos_weight]).to(DEVICE))
    focal    = FocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=T0, T_mult=T_MULT, eta_min=ETA_MIN)

    # ── 训练循环 ────────────────────────────────────────────────────────────────
    log('\n' + '=' * 70, log_f)
    log('Training start', log_f)
    log(f'  Epochs={args.epochs}  LR={args.lr}  Patience={PATIENCE}', log_f)
    log(f'  Loss = {CE_WEIGHT}*CE + {FOCAL_WEIGHT}*Focal', log_f)
    log('=' * 70, log_f)

    best_val_loss = float('inf')
    best_state    = None
    no_improve    = 0
    t_start       = time.time()

    for epoch in range(args.epochs):
        # — Train —
        model.train()
        train_loss = 0.0
        for xb, yb, fb in train_dl:
            xb, yb, fb = xb.to(DEVICE), yb.to(DEVICE), fb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb, fb)
            loss = CE_WEIGHT * ce_loss(out, yb) + FOCAL_WEIGHT * focal(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()

        # — Val —
        model.eval()
        val_loss = 0.0
        correct  = 0
        total    = 0
        with torch.no_grad():
            for xb, yb, fb in val_dl:
                xb, yb, fb = xb.to(DEVICE), yb.to(DEVICE), fb.to(DEVICE)
                out = model(xb, fb)
                val_loss += ce_loss(out, yb).item()
                correct  += (out.argmax(dim=1) == yb).sum().item()
                total    += yb.size(0)

        avg_tl = train_loss / len(train_dl)
        avg_vl = val_loss   / len(val_dl)
        val_acc = correct / total

        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == args.epochs - 1:
            lr_now = optimizer.param_groups[0]['lr']
            log(f'Epoch {epoch+1:3d}/{args.epochs}  '
                f'TL={avg_tl:.4f}  VL={avg_vl:.4f}  '
                f'VA={val_acc:.4f}  LR={lr_now:.6f}', log_f)

        # Early stopping
        if avg_vl < best_val_loss:
            best_val_loss = avg_vl
            best_state    = {k: v.cpu().clone()
                             for k, v in model.state_dict().items()}
            no_improve   = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                log(f'\nEarly stopping at epoch {epoch+1}  (best VL={best_val_loss:.4f})', log_f)
                break

    # ── 加载最佳权重 ────────────────────────────────────────────────────────────
    if best_state:
        model.load_state_dict(best_state)
    elapsed = time.time() - t_start
    log(f'\nTraining done in {elapsed/60:.1f} min  (best VL={best_val_loss:.4f})', log_f)

    # ── 验证集评估 ────────────────────────────────────────────────────────────
    log('\n' + '=' * 70, log_f)
    log('Validation set evaluation', log_f)
    log('=' * 70, log_f)

    model.eval()
    all_preds = []
    all_probs = []
    with torch.no_grad():
        for xb, yb, fb in val_dl:
            xb, yb, fb = xb.to(DEVICE), yb.to(DEVICE), fb.to(DEVICE)
            out  = model(xb, fb)
            prob = torch.softmax(out, dim=1)
            pred = out.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_probs.extend(prob.cpu().numpy())

    acc  = accuracy_score(y_val, all_preds)
    f1   = f1_score(y_val, all_preds, average='macro')
    rec  = recall_score(y_val, all_preds, average='macro')
    prec = precision_score(y_val, all_preds, average='macro')
    cm   = confusion_matrix(y_val, all_preds)
    tn, fp, _fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    log(f'  Accuracy:    {acc:.4f}', log_f)
    log(f'  F1-Score:   {f1:.4f}', log_f)
    log(f'  Recall:     {rec:.4f}', log_f)
    log(f'  Precision:  {prec:.4f}', log_f)
    log(f'  Specificity:{spec:.4f}', log_f)
    log(f'  Confusion:  TP={tp}  FN={_fn}  TN={tn}  FP={fp}', log_f)

    # ── 保存模型 ────────────────────────────────────────────────────────────────
    MODEL_PATH = os.path.join(API_DIR, 'model.pth')
    torch.save(best_state, MODEL_PATH)
    log(f'\nModel saved: {MODEL_PATH}', log_f)

    # 同时保存训练配置以便复现
    config_path = os.path.join(API_DIR, 'training_config.pkl')
    with open(config_path, 'wb') as f:
        pickle.dump({
            'window_size': WINDOW_SIZE,
            'stride': STRIDE,
            'target_freq': TARGET_FREQ,
            'feat_dim': feat_dim,
            'dropout': DROPOUT,
            'lr': args.lr,
            'batch_size': args.batch_size,
            'epochs_trained': epoch + 1,
            'best_val_loss': best_val_loss,
            'val_metrics': {
                'accuracy': acc, 'f1': f1, 'recall': rec,
                'precision': prec, 'specificity': spec,
                'confusion': cm.tolist(),
            },
            'timestamp': timestamp,
        }, f)
    log(f'Config saved: {config_path}', log_f)

    log('\nAll done!', log_f)
    log_f.close()

if __name__ == '__main__':
    main()
