"""
Public Dataset Loaders
Supports: MobiFall, SisFall, UMAFall, UniMiB SHAR
Outputs unified binary (fall/non-fall) format.
"""
import os
import re
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.signal import resample


# ============================================================
# Utility Functions
# ============================================================

def sliding_window(data, window_size, stride):
    """Split a 1D/2D array into overlapping windows."""
    segments = []
    for start in range(0, len(data) - window_size + 1, stride):
        segments.append(data[start:start + window_size])
    return np.array(segments)


def resample_signal(data, original_freq, target_freq, window_size_seconds=3):
    """Resample signal to target frequency."""
    original_len = int(window_size_seconds * original_freq)
    target_len = int(window_size_seconds * target_freq)
    if len(data) < original_len:
        padding = np.zeros((original_len - len(data), data.shape[1]))
        data = np.vstack([data, padding])
    elif len(data) > original_len:
        data = data[:original_len]
    resampled = resample(data, target_len, axis=0)
    return resampled


# ============================================================
# MobiFall Dataset Loader
# ============================================================

# ADL activity codes
MOBIFALL_ADL_CODES = ['STD', 'WAL', 'JOG', 'JUM', 'STU', 'STN', 'SCH', 'CSI', 'CSO']
# Fall activity codes
MOBIFALL_FALL_CODES = ['FOL', 'FKL', 'BSC', 'SDL']

def load_mobifall_file(filepath):
    """Parse a single MobiFall txt file, extracting data rows (skip comments)."""
    data = []
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        in_data = False
        for line in f:
            line = line.strip()
            if line == '@DATA':
                in_data = True
                continue
            if in_data and line and not line.startswith('#'):
                parts = line.split(',')
                if len(parts) >= 4:
                    try:
                        # timestamp, x, y, z
                        row = [float(p) for p in parts[:4]]
                        data.append(row[1:])  # drop timestamp, keep x, y, z
                    except ValueError:
                        pass
    return np.array(data) if data else None


def load_mobifall_subject(subject_dir):
    """Load all data for a single subject."""
    all_data = []
    all_labels = []

    # Find ADL (activities of daily living)
    adl_dir = os.path.join(subject_dir, 'ADL')
    if os.path.exists(adl_dir):
        for code in MOBIFALL_ADL_CODES:
            pattern = os.path.join(adl_dir, code, f'{code}_acc_*_*.txt')
            files = glob.glob(pattern)
            for fpath in files:
                data = load_mobifall_file(fpath)
                if data is not None and len(data) > 0:
                    all_data.append(data)
                    all_labels.append(0)  # non-fall

    # Find Falls
    fall_dir = os.path.join(subject_dir, 'FALLS')
    if os.path.exists(fall_dir):
        for code in MOBIFALL_FALL_CODES:
            pattern = os.path.join(fall_dir, code, f'{code}_acc_*_*.txt')
            files = glob.glob(pattern)
            for fpath in files:
                data = load_mobifall_file(fpath)
                if data is not None and len(data) > 0:
                    all_data.append(data)
                    all_labels.append(1)  # fall

    return all_data, all_labels


def load_mobifall_dataset(root_dir, window_size=150, stride=75, target_freq=50):
    """
    Load the entire MobiFall dataset.
    MobiFall native sampling rate: ~50 Hz.
    window_size: number of samples per window (default 150 = 3s * 50Hz)
    Returns: X (N, window_size, 3), y (N,) binary labels
    """
    print(f"[MobiFall] Loading dataset: {root_dir}")
    all_X = []
    all_y = []

    # Iterate over all subject directories
    for entry in os.listdir(root_dir):
        sub_dir = os.path.join(root_dir, entry)
        if os.path.isdir(sub_dir) and entry.startswith('sub'):
            data_list, labels = load_mobifall_subject(sub_dir)

            for data, label in zip(data_list, labels):
                if len(data) < 10:
                    continue
                # Extract accelerometer x, y, z (first 3 columns)
                acc_data = data[:, :3] if data.shape[1] >= 3 else data
                # Sliding window
                windows = sliding_window(acc_data, window_size, stride)
                for w in windows:
                    all_X.append(w)
                    all_y.append(label)

    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.int32)
    print(f"[MobiFall] Samples: {len(X)}, Fall: {np.sum(y==1)}, Non-fall: {np.sum(y==0)}")
    return X, y


# ============================================================
# SisFall Dataset Loader
# ============================================================

def convert_sisfall_to_physical(raw_data):
    """
    Convert SisFall raw integer values to physical units.
    Columns 1-3: ADXL345 accelerometer (13-bit, +-16g)
    Columns 4-6: ITG3200 gyroscope (16-bit, +-2000dps)
    Columns 7-9: MMA8451Q accelerometer (14-bit, +-8g)
    """
    data = raw_data.copy().astype(np.float64)
    # ADXL345: acc_x, acc_y, acc_z -> g
    data[:, 0] = data[:, 0] * (2 * 16) / (2 ** 13)
    data[:, 1] = data[:, 1] * (2 * 16) / (2 ** 13)
    data[:, 2] = data[:, 2] * (2 * 16) / (2 ** 13)
    # ITG3200: gyro_x, gyro_y, gyro_z -> dps
    data[:, 3] = data[:, 3] * (2 * 2000) / (2 ** 16)
    data[:, 4] = data[:, 4] * (2 * 2000) / (2 ** 16)
    data[:, 5] = data[:, 5] * (2 * 2000) / (2 ** 16)
    # MMA8451Q: acc2_x, acc2_y, acc2_z -> g
    data[:, 6] = data[:, 6] * (2 * 8) / (2 ** 14)
    data[:, 7] = data[:, 7] * (2 * 8) / (2 ** 14)
    data[:, 8] = data[:, 8] * (2 * 8) / (2 ** 14)
    return data


def load_sisfall_file(filepath):
    """Parse a single SisFall txt file, 9 columns of raw sensor data."""
    data = []
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Format: "  -9,-257, -25,  84, 247,  27,-120,-987,  63;"
            line = line.rstrip(';')
            parts = line.split(',')
            if len(parts) == 9:
                try:
                    row = [float(p.strip()) for p in parts]
                    data.append(row)
                except ValueError:
                    pass
    return np.array(data) if data else None


def load_sisfall_dataset(root_dir, window_size=600, stride=300, target_cols='acc1',
                          use_physical_units=True):
    """
    Load the SisFall dataset.
    SisFall native sampling rate: 200 Hz.
    window_size: default 600 = 3s * 200Hz
    target_cols: 'acc1' (ADXL345, 3 cols), 'gyro' (ITG3200, 3 cols),
                 'acc2' (MMA8451Q, 3 cols), 'all' (9 cols)
    Returns: X (N, window_size, n_cols), y (N,) binary labels
    """
    print(f"[SisFall] Loading dataset: {root_dir}")
    all_X = []
    all_y = []

    col_map = {
        'acc1': (0, 3),
        'gyro': (3, 6),
        'acc2': (6, 9),
        'acc_gyro': None,  # acc1 + gyro
        'all': (0, 9)
    }

    for entry in os.listdir(root_dir):
        sub_dir = os.path.join(root_dir, entry)
        if not os.path.isdir(sub_dir):
            continue
        if not (entry.startswith('SA') or entry.startswith('SE')):
            continue

        for fname in os.listdir(sub_dir):
            if not fname.endswith('.txt'):
                continue
            code = fname.split('_')[0]
            is_fall = code.startswith('F')
            label = 1 if is_fall else 0

            fpath = os.path.join(sub_dir, fname)
            data = load_sisfall_file(fpath)
            if data is None or len(data) < window_size // 4:
                continue

            if use_physical_units:
                data = convert_sisfall_to_physical(data)

            # Select columns
            if target_cols == 'acc_gyro':
                data = np.hstack([data[:, 0:3], data[:, 3:6]])
            elif target_cols in col_map and col_map[target_cols] is not None:
                s, e = col_map[target_cols]
                data = data[:, s:e]

            # Sliding window
            windows = sliding_window(data, window_size, stride)
            for w in windows:
                all_X.append(w)
                all_y.append(label)

    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.int32)
    print(f"[SisFall] Samples: {len(X)}, Fall: {np.sum(y==1)}, Non-fall: {np.sum(y==0)}")
    return X, y


# ============================================================
# UMAFall Dataset Loader
# ============================================================

def load_umafall_file(filepath):
    """
    Parse a single UMAFall CSV file.
    Format: lines starting with % are comments.
    Data line format: TimeStamp; Sample No; X-Axis; Y-Axis; Z-Axis; Sensor Type; Sensor ID
    Sensor Type: 0=Accelerometer, 1=Gyroscope, 2=Magnetometer
    """
    acc_data = []
    gyro_data = []

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('%'):
                continue
            parts = line.split(';')
            if len(parts) >= 7:
                try:
                    sensor_type = int(float(parts[5].strip()))
                    x = float(parts[2].strip())
                    y = float(parts[3].strip())
                    z = float(parts[4].strip())
                    if sensor_type == 0:  # Accelerometer
                        acc_data.append([x, y, z])
                    elif sensor_type == 1:  # Gyroscope
                        gyro_data.append([x, y, z])
                except (ValueError, IndexError):
                    pass

    return (np.array(acc_data) if acc_data else None,
            np.array(gyro_data) if gyro_data else None)


def load_umafall_dataset(root_dir, window_size=250, stride=125, use_gyro=False):
    """
    Load the UMAFall dataset.
    UMAFall smartphone sensors: ~20 Hz, SensorTag: ~20 Hz.
    This implementation uses the main accelerometer data (Smartphone Accelerometer).

    File naming: UMAFall_Subject_XX_ADL/Fall_ActivityName_Trial_Date.csv
    window_size: window size in samples
    Returns: X (N, window_size, 3), y (N,) binary labels
    """
    print(f"[UMAFall] Loading dataset: {root_dir}")
    all_X = []
    all_y = []

    for fname in os.listdir(root_dir):
        if not fname.endswith('.csv'):
            continue

        # Determine fall/ADL from filename
        fname_lower = fname.lower()
        if '_fall_' in fname_lower:
            label = 1
        elif '_adl_' in fname_lower:
            label = 0
        else:
            continue

        fpath = os.path.join(root_dir, fname)
        acc_data, gyro_data = load_umafall_file(fpath)

        if acc_data is None or len(acc_data) < 20:
            continue

        if use_gyro and gyro_data is not None and len(gyro_data) >= 20:
            # Align acc and gyro by truncating to the shorter length
            min_len = min(len(acc_data), len(gyro_data))
            data = np.hstack([acc_data[:min_len], gyro_data[:min_len]])
        else:
            data = acc_data

        # Sliding window
        if len(data) < window_size:
            padding = np.tile(data[-1:], (window_size - len(data), 1))
            data = np.vstack([data, padding])
            all_X.append(data[:window_size])
            all_y.append(label)
        else:
            windows = sliding_window(data, window_size, stride)
            for w in windows:
                all_X.append(w)
                all_y.append(label)

    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.int32)
    print(f"[UMAFall] Samples: {len(X)}, Fall: {np.sum(y==1)}, Non-fall: {np.sum(y==0)}")
    return X, y


# ============================================================
# UniMiB SHAR Dataset Loader
# ============================================================

def load_unimib_dataset(root_dir, use_two_class=True):
    """
    Load the UniMiB SHAR dataset (preprocessed .npy files).
    File description:
        two_classes_data.npy: (N, 453) flattened data, each sample = 151*3=453
        two_classes_labels.npy: (N, 3) one-hot or (subject, label, trial) format
        The second column (index=1) is the activity class ID.
        Binary: label<=2 is fall (FOL, FKL etc.), label>2 is ADL
    Returns: X (N, 151, 3), y (N,) binary labels (0=non-fall, 1=fall)
    """
    print(f"[UniMiB SHAR] Loading dataset: {root_dir}")

    if use_two_class:
        data_file = os.path.join(root_dir, 'two_classes_data.npy')
        label_file = os.path.join(root_dir, 'two_classes_labels.npy')
    else:
        data_file = os.path.join(root_dir, 'acc_data.npy')
        label_file = os.path.join(root_dir, 'acc_labels.npy')

    if not os.path.exists(data_file):
        print(f"[UniMiB SHAR] File not found: {data_file}")
        return None, None

    X = np.load(data_file, allow_pickle=True)
    y_raw = np.load(label_file, allow_pickle=True)

    print(f"[UniMiB SHAR] Raw data shape: {X.shape}, label shape: {y_raw.shape}")

    # Parse labels: y_raw may be (N, 3) format: (subject_id, activity_label, trial_id)
    if y_raw.ndim == 2:
        y_labels = y_raw[:, 1].astype(int)
    else:
        y_labels = y_raw.astype(int)

    unique_labels = np.unique(y_labels)
    print(f"[UniMiB SHAR] Unique activity labels: {unique_labels}")

    # Binary classification: Falls (class 1-8), ADLs (class 9-30)
    # In two_classes file: typically 1=Fall, 2=ADL
    if use_two_class and len(unique_labels) <= 2:
        y = np.where(y_labels == min(unique_labels), 1, 0).astype(np.int32)
    else:
        y = np.where(y_labels <= 8, 1, 0).astype(np.int32)

    # Handle data dimensions
    if X.ndim == 2:
        n_samples = X.shape[0]
        n_total = X.shape[1]
        if n_total == 453:
            X = X.reshape(n_samples, 151, 3)
        elif n_total % 3 == 0:
            X = X.reshape(n_samples, n_total // 3, 3)
        else:
            X = X.reshape(n_samples, n_total, 1)
    elif X.ndim == 3:
        pass

    X = X.astype(np.float32)

    print(f"[UniMiB SHAR] Final data: {X.shape}, Fall: {np.sum(y==1)}, Non-fall: {np.sum(y==0)}")
    return X, y


# ============================================================
# Feature Extraction (for ML baseline methods)
# ============================================================

def extract_features(X):
    """
    Extract statistical features from time-series windows.
    X: (N, window_size, n_features)
    Returns: (N, n_features * n_stats) feature matrix
    """
    features = []
    for sample in X:
        feat = []
        for ch in range(sample.shape[1]):
            sig = sample[:, ch]
            feat.extend([
                np.mean(sig),
                np.std(sig),
                np.max(sig),
                np.min(sig),
                np.max(sig) - np.min(sig),         # range
                np.sqrt(np.mean(sig ** 2)),          # RMS
                np.percentile(sig, 25),
                np.percentile(sig, 75),
                np.percentile(sig, 75) - np.percentile(sig, 25),  # IQR
                np.sum(np.abs(np.diff(sig))),          # total variation
            ])
        # Magnitude vector features
        norms = np.sqrt(np.sum(sample ** 2, axis=1))
        feat.extend([
            np.mean(norms),
            np.std(norms),
            np.max(norms),
            np.min(norms),
        ])
        features.append(feat)
    return np.array(features, dtype=np.float32)


if __name__ == '__main__':
    # Quick test — update paths to point to your dataset directories
    print("Usage: datasets are loaded automatically when running train_ablation.py")
    print("Update paths below for standalone testing:")
    print("  MOBIFALL_ROOT = 'path/to/MobiFall_Dataset_v2.0'")
    print("  SISFALL_ROOT  = 'path/to/SisFall_dataset'")
    print("  UMAFALL_ROOT  = 'path/to/UMAFall_dataset'")
    print("  UNIMIB_ROOT   = 'path/to/UniMiB SHAR'")
