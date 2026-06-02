"""
FastFallNet 模型定义 — 用于 API 推理

模型架构: CNN + TCN + BiLSTM + SE-Attention + Multi-head Attention
输入: 原始3通道加速度 (batch, 150, 3) + 手工特征 (batch, feat_dim)
输出: 2 类 logits (non-fall, fall)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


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
        self.expand = weight_norm(nn.Conv1d(in_c, mid_c, 1))
        self.depthwise = weight_norm(nn.Conv1d(mid_c, mid_c, kernel, padding=pad, dilation=dilation))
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
    """
    FastFallNet 跌倒检测模型

    多分支 CNN + TCN + BiLSTM + SE-Attention + Multi-head Attention + SoftmaxAttentionPool
    输入:
        x: (batch, seq_len, 3)  — 原始3通道加速度
        f: (batch, feat_dim)    — 手工特征向量
    输出:
        logits: (batch, 2)      — [non-fall, fall]
    """

    def __init__(self, in_c=3, seq_len=150, feat_dim=114, dropout=0.3):
        super().__init__()
        H = 64
        self.branch3 = LightResBlk(in_c, 32, 3)
        self.branch5 = LightResBlk(in_c, 32, 5)
        self.merge_cnn = LightResBlk(64, H)
        self.tcn = nn.Sequential(
            WeightNormTCNBlock(in_c, H, expansion=5, kernel=3, dilation=1, dropout=dropout),
            WeightNormTCNBlock(H, H, expansion=5, kernel=3, dilation=2, dropout=dropout))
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
