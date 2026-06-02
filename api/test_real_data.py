"""用真实训练数据验证模型"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import FallDetector
import numpy as np
import pandas as pd
import glob

detector = FallDetector()

data_dir = r'C:\neil\东软信息学院\竞赛\26年\摔倒检测\projects\falldetection-train\data'
feature_cols = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z', 'heartbeat']

# 每种活动取一个文件测试
test_files = {
    '走路': 'walking',
    '上楼': 'upstairs',
    '下楼': 'downstairs',
    '慢跑': 'running',
    '前倾摔': 'forward_fall',
    '后倾摔': 'backward_fall',
    '左侧摔': 'left_fall',
    '右侧摔': 'right_fall',
}

print("=" * 80)
print(f"{'活动':<8} {'文件':<40} {'预测':<10} {'真实':<8} {'概率分布'}")
print("=" * 80)

for label_name, keyword in test_files.items():
    csv_files = sorted(glob.glob(os.path.join(data_dir, f'{keyword}_sample_*.csv')))
    if not csv_files:
        print(f"{label_name:<8} 未找到文件")
        continue

    # 取第一个文件
    df = pd.read_csv(csv_files[0])
    features = df[feature_cols].values.astype(np.float32)
    label = int(df['label'].iloc[len(df)//2])
    fname = os.path.basename(csv_files[0])

    if len(features) >= 300:
        # 取中间300个样本
        start = (len(features) - 300) // 2
        window = features[start:start+300]
    else:
        # 填充
        padding = np.tile(features[-1:], (300 - len(features), 1))
        window = np.vstack([features, padding])

    result = detector.predict(window)
    probs = result['probabilities']
    prob_str = ', '.join([f'{p:.3f}' for p in probs])
    correct = '✓' if result['predicted_class'] == label else '✗'
    print(f"{label_name:<8} {fname:<40} {result['predicted_name']:<10} {correct}  [{prob_str}]")

print("=" * 80)
