"""模拟测试：验证标准化后推理是否合理"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import FallDetector
import numpy as np

detector = FallDetector()

print("=" * 60)

# 场景1: 静止不动（坐着）— acc_z≈9.8, 其他≈0
print("\n场景1: 静止坐着 (acc_z≈9.8, 其余≈0, heart≈72)")
data_still = np.zeros((300, 7), dtype=np.float32)
data_still[:, 0] = 0.01   # acc_x ≈ 0
data_still[:, 1] = 0.01   # acc_y ≈ 0
data_still[:, 2] = 9.8    # acc_z ≈ g
data_still[:, 3] = 0.0    # gyro_x ≈ 0
data_still[:, 4] = 0.0    # gyro_y ≈ 0
data_still[:, 5] = 0.0    # gyro_z ≈ 0
data_still[:, 6] = 72.0   # heart ≈ 72
result = detector.predict(data_still)
print(f"  预测: class={result['predicted_class']} ({result['predicted_name']})")
print(f"  概率: {result['probabilities']}")
print(f"  跌倒概率: {result['fall_probability']:.4f}")

# 场景2: 走路 — 有周期性加速度变化
print("\n场景2: 走路 (周期性加速度波动)")
data_walk = np.zeros((300, 7), dtype=np.float32)
t = np.linspace(0, 6, 300)
data_walk[:, 0] = 0.3 * np.sin(2 * np.pi * 1.5 * t)     # acc_x 波动
data_walk[:, 1] = 0.2 * np.sin(2 * np.pi * 1.5 * t + 0.5)  # acc_y 波动
data_walk[:, 2] = 9.8 + 0.5 * np.sin(2 * np.pi * 3.0 * t)   # acc_z 微小波动
data_walk[:, 3] = 0.5 * np.sin(2 * np.pi * 1.5 * t)     # gyro_x
data_walk[:, 4] = 0.3 * np.cos(2 * np.pi * 1.5 * t)     # gyro_y
data_walk[:, 5] = 0.1 * np.sin(2 * np.pi * 0.5 * t)     # gyro_z
data_walk[:, 6] = 80.0 + 5 * np.sin(2 * np.pi * 0.3 * t)   # heart
result = detector.predict(data_walk)
print(f"  预测: class={result['predicted_class']} ({result['predicted_name']})")
print(f"  概率: {result['probabilities']}")
print(f"  跌倒概率: {result['fall_probability']:.4f}")

# 场景3: 跌倒 — 大幅加速度冲击
print("\n场景3: 前倾摔 (大幅加速度冲击)")
data_fall = np.zeros((300, 7), dtype=np.float32)
# 前200步正常走路
for i in range(200):
    data_fall[i, 0] = 0.3 * np.sin(2 * np.pi * 1.5 * i / 50)
    data_fall[i, 1] = 0.2
    data_fall[i, 2] = 9.8 + 0.3 * np.sin(2 * np.pi * 3 * i / 50)
    data_fall[i, 6] = 75.0
# 200-230步: 跌倒冲击
for i in range(200, 230):
    impact = np.exp(-(i - 215) ** 2 / 50) * 15  # 高斯冲击
    data_fall[i, 0] = impact
    data_fall[i, 1] = -impact * 0.5
    data_fall[i, 2] = 9.8 - impact * 0.8
    data_fall[i, 3] = 5.0 * np.exp(-(i - 215) ** 2 / 30)
    data_fall[i, 6] = 75.0
# 230-300步: 倒地静止
for i in range(230, 300):
    data_fall[i, 0] = 0.1
    data_fall[i, 1] = 0.1
    data_fall[i, 2] = 0.5  # 不再是竖直方向
    data_fall[i, 6] = 85.0  # 心率上升
result = detector.predict(data_fall)
print(f"  预测: class={result['predicted_class']} ({result['predicted_name']})")
print(f"  概率: {result['probabilities']}")
print(f"  跌倒概率: {result['fall_probability']:.4f}")

print("\n" + "=" * 60)
print("测试完成")
