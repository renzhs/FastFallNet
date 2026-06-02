"""
FallDetector 推理引擎 — 基于 FastFallNet 二分类模型

模型架构: CNN + TCN + BiLSTM + SE-Attention + Multi-head Attention
输入: 原始3通道加速度 (150, 3) + 手工特征 (114维)
输出: 2 类 softmax 概率 [non-fall, fall]

推理流程:
  1. 接收原始加速度数据 (x, y, z)
  2. 重采样/填充到 150 个样本
  3. extract_rich_features() 提取 114 维手工特征
  4. RobustScaler 标准化特征
  5. FastFallNet forward → 2类概率
"""

import os
import pickle
import numpy as np
import torch

from model_components import FastFallNet

# 获取本文件所在目录
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 默认路径
DEFAULT_MODEL_PATH = os.path.join(_BASE_DIR, 'model.pth')
DEFAULT_SCALER_PATH = os.path.join(_BASE_DIR, 'scaler_params.pkl')

# 模型配置（与 train_fast.py 一致）
WINDOW_SIZE = 150          # 3秒 × 50Hz
INPUT_CHANNELS = 3          # 仅加速度 (x, y, z)
NUM_CLASSES = 2             # 二分类: 0=non-fall, 1=fall
DEFAULT_THRESHOLD = 0.5

# 类别标签映射
CLASS_NAMES = {
    0: '正常活动',
    1: '跌倒'
}

# 兼容旧代码的接口
DEFAULT_FALL_INDICES = [1]  # 跌倒类别索引


# ============================================================
# 手工特征提取（与 train_fast.py 完全一致）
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
    """
    从原始加速度数据提取丰富的手工特征（与 train_fast.py 完全一致）。

    Args:
        X: (N, W, C) numpy array — N个窗口，W个时间步，C个通道

    Returns:
        (N, feat_dim) numpy array — 手工特征矩阵
    """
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
        # 频域特征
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
        # 幅值向量特征
        if C >= 3:
            an = np.sqrt(np.sum(sample[:,:3]**2, axis=1))
            feat.extend([
                np.mean(an), np.std(an), np.max(an), np.min(an),
                np.max(an)-np.min(an), float(np.sqrt(np.mean(an**2))),
                float(np.argmax(an))/W, _zcr(an-np.mean(an)), _peak_cnt(an),
            ])
        # 相关性特征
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


class FallDetector:
    """
    跌倒检测推理器 (FastFallNet 二分类)。

    输入原始3通道加速度数据，输出 fall/non-fall 概率。
    """

    def __init__(
        self,
        model_path: str = None,
        scaler_path: str = None,
        device: str = None,
        fall_class_indices: list = None,
    ):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.scaler_path = scaler_path or DEFAULT_SCALER_PATH
        self.fall_class_indices = fall_class_indices if fall_class_indices is not None else DEFAULT_FALL_INDICES
        self._load_scaler()
        self._load_model()

    def _load_model(self):
        """加载 FastFallNet 模型"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")

        print(f"[FallDetector] Loading model: {self.model_path}")
        print(f"[FallDetector] Device: {self.device}")

        # feat_dim 从 scaler_params 推断
        feat_dim = 114
        if hasattr(self, 'scaler') and self.scaler is not None:
            if isinstance(self.scaler, dict):
                feat_dim = len(self.scaler.get('center_', self.scaler.get('scale_', [])))
            else:
                feat_dim = len(self.scaler.scale_) if hasattr(self.scaler, 'scale_') else 114

        self.model = FastFallNet(
            in_c=INPUT_CHANNELS,
            seq_len=WINDOW_SIZE,
            feat_dim=feat_dim,
            dropout=0.3,
        )

        state_dict = torch.load(self.model_path, map_location=self.device, weights_only=False)

        # 过滤掉非模型参数（如 thop 计算产生的 total_ops/total_params）
        model_keys = set(self.model.state_dict().keys())
        filtered_sd = {k: v for k, v in state_dict.items() if k in model_keys}

        missing = model_keys - set(filtered_sd.keys())
        if missing:
            raise RuntimeError(f"模型权重缺少以下键: {missing}")

        self.model.load_state_dict(filtered_sd)
        self.model.to(self.device)
        self.model.eval()

        params = sum(p.numel() for p in self.model.parameters())
        print(f"[FallDetector] Model loaded ({params:,} params)")
        print(f"[FallDetector] Input: ({WINDOW_SIZE}, {INPUT_CHANNELS}) acc data + {feat_dim} handcrafted features")
        print(f"[FallDetector] Output: {NUM_CLASSES} classes = {CLASS_NAMES}")

    def _load_scaler(self):
        """加载 RobustScaler 参数"""
        if not os.path.exists(self.scaler_path):
            self.scaler = None
            print(f"[FallDetector] WARNING: Scaler not found at {self.scaler_path}")
            return

        with open(self.scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)

        if isinstance(self.scaler, dict):
            # train_fast.py 保存格式: {'center_': ..., 'scale_': ...}
            print(f"[FallDetector] Scaler loaded: {self.scaler_path} (dict format, feat_dim={len(self.scaler['center_'])})")
        elif hasattr(self.scaler, 'transform'):
            print(f"[FallDetector] Scaler loaded: {self.scaler_path} (sklearn format)")
        else:
            print(f"[FallDetector] WARNING: Unknown scaler format in {self.scaler_path}")

    def _normalize_features(self, feat: np.ndarray) -> np.ndarray:
        """用 RobustScaler 标准化手工特征"""
        if self.scaler is None:
            return feat

        if isinstance(self.scaler, dict):
            center = self.scaler.get('center_', np.zeros(feat.shape[1]))
            scale = self.scaler.get('scale_', np.ones(feat.shape[1]))
            # 防止除零
            scale = np.where(np.abs(scale) < 1e-10, 1.0, scale)
            return (feat - center) / scale
        else:
            return self.scaler.transform(feat)

    def predict(self, acc_data: np.ndarray) -> dict:
        """
        对单段加速度数据进行跌倒检测。

        Args:
            acc_data: (150, 3) numpy array — 3通道加速度 [x, y, z] (m/s^2)

        Returns:
            {
                'probabilities': [float, float],     # [non-fall_prob, fall_prob]
                'predicted_class': int,               # 0 or 1
                'predicted_name': str,                # '正常活动' or '跌倒'
                'fall_probability': float,
                'is_fall': bool,
                'threshold': float,
                'class_names': dict,
            }
        """
        # 提取手工特征
        X = acc_data.reshape(1, WINDOW_SIZE, INPUT_CHANNELS)
        feat_raw = extract_rich_features(X)  # (1, feat_dim)
        feat_norm = self._normalize_features(feat_raw)

        # 转为 tensor
        x = torch.from_numpy(X).float().to(self.device)
        f = torch.from_numpy(feat_norm).float().to(self.device)

        with torch.no_grad():
            logits = self.model(x, f)                       # (1, 2)
            probs = torch.softmax(logits, dim=1)            # (1, 2)

        probs_np = probs.cpu().numpy()[0]
        pred_class = int(np.argmax(probs_np))
        fall_prob = float(probs_np[1])

        return {
            'probabilities': [round(float(p), 6) for p in probs_np],
            'predicted_class': pred_class,
            'predicted_name': CLASS_NAMES.get(pred_class, f'Class_{pred_class}'),
            'fall_probability': round(fall_prob, 6),
            'is_fall': fall_prob >= DEFAULT_THRESHOLD,
            'threshold': DEFAULT_THRESHOLD,
            'fall_class_indices': self.fall_class_indices,
            'class_names': CLASS_NAMES,
        }

    def predict_from_samples(self, samples: list) -> dict:
        """
        从 API 传入的 samples 列表直接推理。

        Args:
            samples: [{"x": ..., "y": ..., "z": ...}, ...]
                     每个样本只需 x, y, z (加速度)
                     接受任意数量，自动重采样到 150
        """
        n = len(samples)

        # 提取3通道加速度数据
        raw_data = np.zeros((n, 3), dtype=np.float32)
        for i in range(min(n, WINDOW_SIZE)):
            s = samples[i]
            raw_data[i, 0] = float(s.get('x') or 0)
            raw_data[i, 1] = float(s.get('y') or 0)
            raw_data[i, 2] = float(s.get('z') or 0)

        # 重采样/填充到 WINDOW_SIZE
        if n < WINDOW_SIZE:
            # 重复填充（比补零更合理，保持统计特性）
            if n > 0:
                indices = np.linspace(0, n - 1, WINDOW_SIZE).astype(int)
                acc_data = raw_data[indices]
            else:
                acc_data = np.zeros((WINDOW_SIZE, 3), dtype=np.float32)
            print(f"[FallDetector] Padded {n} → {WINDOW_SIZE} samples (interpolation)")
        elif n > WINDOW_SIZE:
            # 均匀下采样
            indices = np.linspace(0, n - 1, WINDOW_SIZE).astype(int)
            acc_data = raw_data[indices]
            print(f"[FallDetector] Downsampled {n} → {WINDOW_SIZE} samples")
        else:
            acc_data = raw_data

        return self.predict(acc_data)


# ── 自检 ────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    detector = FallDetector()

    # 模拟静止数据（acc_z ≈ 9.8 m/s^2）
    still_data = np.zeros((WINDOW_SIZE, 3), dtype=np.float32)
    still_data[:, 2] = 9.8  # z轴重力
    result = detector.predict(still_data)
    print("\n静止数据测试:")
    print(f"  预测: {result['predicted_class']} ({result['predicted_name']})")
    print(f"  概率: {result['probabilities']}")
    print(f"  跌倒概率: {result['fall_probability']:.4f}")
    print(f"  是否跌倒: {result['is_fall']}")

    # 模拟跌倒数据（大幅度突变）
    fall_data = np.zeros((WINDOW_SIZE, 3), dtype=np.float32)
    fall_data[:50, 2] = 9.8
    fall_data[50:55, 2] = -3.0   # 突变
    fall_data[55:80, 2] = 2.0
    fall_data[80:, 2] = 9.8
    fall_data[48:52, 0] = 5.0    # x轴冲击
    result2 = detector.predict(fall_data)
    print("\n模拟跌倒数据测试:")
    print(f"  预测: {result2['predicted_class']} ({result2['predicted_name']})")
    print(f"  概率: {result2['probabilities']}")
    print(f"  跌倒概率: {result2['fall_probability']:.4f}")
    print(f"  是否跌倒: {result2['is_fall']}")
