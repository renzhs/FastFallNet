"""
从训练数据计算StandardScaler参数并保存为scaler.pkl
"""
import os, pickle, glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

data_dir = r'C:\neil\东软信息学院\竞赛\26年\摔倒检测\projects\falldetection-train\data'
out_dir = r'C:\neil\东软信息学院\竞赛\26年\摔倒检测\projects\falldetect\api'
feature_cols = ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z', 'heartbeat']

all_data = []
csv_files = sorted(glob.glob(os.path.join(data_dir, '*.csv')))
print(f'Found {len(csv_files)} CSV files')

for fpath in csv_files:
    df = pd.read_csv(fpath)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        continue
    features = df[feature_cols].values.astype(np.float32)
    all_data.append(features)

all_data = np.concatenate(all_data, axis=0)
print(f'Total samples: {all_data.shape}')
print(f'Per-channel stats:')
for i, col in enumerate(feature_cols):
    print(f'  {col}: mean={all_data[:, i].mean():.6f}, std={all_data[:, i].std():.6f}')

scaler = StandardScaler()
scaler.fit(all_data)
print(f'\nScaler mean_: {scaler.mean_}')
print(f'Scaler scale_: {scaler.scale_}')

out_path = os.path.join(out_dir, 'scaler.pkl')
with open(out_path, 'wb') as f:
    pickle.dump(scaler, f)
print(f'\nScaler saved to {out_path}')
