# FastFallNet 跌倒检测 RESTful API 使用说明

## 一、概述

本服务基于 **最优训练模型**（CNN + 双层双向 LSTM），接收六轴 IMU 传感器数据，实时判断是否发生跌倒。

- **模型文件**: `models/best_model.pth`（755K 参数，46层）
- **输入**: 六轴 IMU 数据 (ax, ay, az, gx, gy, gz)，50Hz，150 采样点（3秒）
- **输入通道**: 7 通道 = ax, ay, az, gx, gy, gz, am（am 由服务端自动计算）
- **输出**: 8 类 softmax 概率，默认类别 1 为"跌倒"
- **服务框架**: Flask RESTful API

---

## 二、环境依赖

```bash
pip install flask torch numpy
```

---

## 三、启动服务

```bash
cd FastFallNet/api
python app.py
```

可选参数：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--host` | 绑定地址 | 0.0.0.0 |
| `--port` | 端口号 | 5000 |
| `--fall-classes` | 跌倒类别索引（逗号分隔） | 1 |
| `--threshold` | 跌倒判定阈值 | 0.5 |

示例：

```bash
# 自定义跌倒类别（类别 1/2/3 都算跌倒）
python app.py --fall-classes "1,2,3" --threshold 0.6 --port 8080
```

---

## 四、API 端点

### 4.1 健康检查

```
GET /health
```

响应：
```json
{"status": "ok", "model_loaded": true}
```

### 4.2 模型信息

```
GET /info
```

响应（关键字段）：
```json
{
    "input_shape": [150, 7],
    "channels": {
        "ax": "accelerometer X (m/s²)",
        "ay": "accelerometer Y (m/s²)",
        "az": "accelerometer Z (m/s²)",
        "gx": "gyroscope X (deg/s)",
        "gy": "gyroscope Y (deg/s)",
        "gz": "gyroscope Z (deg/s)",
        "am": "acceleration magnitude = sqrt(ax²+ay²+az²)"
    },
    "num_classes": 8,
    "fall_class_indices": [1],
    "threshold": 0.5
}
```

### 4.3 单次跌倒检测

```
POST /detect
Content-Type: application/json
```

**输入格式**（6 轴数据，am 由服务端自动计算）：

```json
{
  "samples": [
    {"x": 0.12, "y": 9.81, "z": 0.05, "gx": 0.1, "gy": 0.2, "gz": 0.0},
    {"x": 0.15, "y": 9.79, "z": 0.02, "gx": 0.1, "gy": 0.1, "gz": -0.1},
    ...共 150 个（50Hz × 3 秒）
  ]
}
```

> **兼容性**：如果 `gx/gy/gz` 缺失，自动补 0（适用于仅含加速度计的传感器）。

**输出格式**：

```json
{
  "is_fall": false,
  "fall_probability": 0.0144,
  "predicted_class": 6,
  "probabilities": [0.0, 0.0144, 0.0, 0.0, 0.0, 0.0, 0.9856, 0.0],
  "fall_class_indices": [1],
  "threshold": 0.5,
  "num_samples": 150
}
```

| 字段 | 说明 |
|------|------|
| `is_fall` | 是否判定为跌倒（fall_probability ≥ threshold） |
| `fall_probability` | 跌倒总概率（fall_class_indices 所有类别概率之和） |
| `predicted_class` | 最大概率对应的类别索引（0-7） |
| `probabilities` | 8 个类别的 softmax 概率 |
| `fall_class_indices` | 判定为跌倒的类别索引列表 |
| `threshold` | 判定阈值 |

### 4.4 批量跌倒检测

```
POST /detect/batch
Content-Type: application/json
```

```json
{
  "windows": [
    [{...150个采样点...}],
    [{...150个采样点...}]
  ]
}
```

---

## 五、ESP32 MicroPython 客户端示例

ESP32 端已集成在 `sensor-data` 项目中：

```python
# sensor/ImuSensor.py - collect_accel_window()
# 自动采集 150 个六轴样本 @ 50Hz
window = imuSensor.collect_accel_window()
# → [{"x","y","z","gx","gy","gz"}, ...] × 150

# main.py - 每 5 秒采集并上传
fall_payload = {"samples": window}
fallUploader.upload(fall_payload)  # POST → /detect
```

---

## 六、cURL 测试

```bash
# 生成测试数据（Python 辅助生成150个采样点）
python -c "
import json
samples = [{'x':0.0,'y':9.8,'z':0.0,'gx':0,'gy':0,'gz':0} for _ in range(150)]
with open('test.json','w') as f:
    json.dump({'samples':samples}, f)
"

# 调用 API
curl -X POST http://localhost:5000/detect \
  -H "Content-Type: application/json" \
  -d @test.json

# 预期输出
# {"is_fall":false,"fall_probability":0.0,"predicted_class":6,...}
```

---

## 七、注意事项

1. **类别映射**：默认类别 `[1]` 为"跌倒"，可通过 `--fall-classes` 调整
2. **采样率**：必须 50Hz（20ms 间隔），窗口固定 150 采样点（3 秒）
3. **物理单位**：加速度 m/s²，角速度 deg/s
4. **缺少 gyro**：如果传感器仅有加速度计，`gx/gy/gz` 会自动补 0
5. **amp第7通道**：`am = sqrt(ax²+ay²+az²)` 由服务端自动计算，客户端无需传
