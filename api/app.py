"""
跌倒检测 RESTful API 服务

基于 falldetect 训练的 FastFallNet 二分类模型

启动: python app.py --model model.pth
端点:
  GET  /health          — 健康检查
  GET  /info            — 模型信息
  POST /detect          — 单次跌倒检测

输入格式 (单次):
  {
    "samples": [
      {"x": 0.12, "y": 9.81, "z": 0.05},
      ... 任意数量的采样点 (自动重采样到150)
    ]
  }
  注: x/y/z 为三轴加速度 (m/s^2)

输出格式:
  {
    "is_fall": false,
    "fall_probability": 0.0144,
    "predicted_class": 0,
    "predicted_name": "正常活动",
    "probabilities": [0.9856, 0.0144],
    "threshold": 0.5,
    "class_names": {"0": "正常活动", "1": "跌倒"},
    "num_samples": 150
  }

二分类:
  0=正常活动  1=跌倒
"""

import os
import sys
import argparse

from flask import Flask, request, jsonify

# 确保能找到同目录下的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inference import FallDetector, CLASS_NAMES, DEFAULT_FALL_INDICES

app = Flask(__name__)

# ── 配置 ────────────────────────────────────────────────────────────────────────

FALL_CLASS_INDICES = list(DEFAULT_FALL_INDICES)
FALL_THRESHOLD = 0.5
MIN_SAMPLES = 1

# ── 初始化模型 ──────────────────────────────────────────────────────────────────

detector = None


def get_detector():
    global detector
    if detector is None:
        model_path = os.environ.get(
            'FALL_MODEL_PATH',
            os.path.join(os.path.dirname(__file__), 'model.pth')
        )
        detector = FallDetector(
            model_path=model_path,
            fall_class_indices=FALL_CLASS_INDICES,
        )
    return detector


# ── API 端点 ────────────────────────────────────────────────────────────────────


@app.route('/health', methods=['GET'])
def health():
    """服务健康检查"""
    return jsonify({
        'status': 'ok',
        'model_loaded': detector is not None,
    })


@app.route('/info', methods=['GET'])
def info():
    """返回模型信息"""
    det = get_detector()
    return jsonify({
        'model_path': det.model_path,
        'device': det.device,
        'model': 'FastFallNet',
        'input_shape': [150, 3],
        'input_description': '3 channels: [acc_x, acc_y, acc_z] (m/s^2)',
        'channels': {
            'acc_x': 'accelerometer X (m/s^2)',
            'acc_y': 'accelerometer Y (m/s^2)',
            'acc_z': 'accelerometer Z (m/s^2)',
        },
        'num_classes': 2,
        'class_names': CLASS_NAMES,
        'fall_class_indices': det.fall_class_indices,
        'threshold': FALL_THRESHOLD,
        'num_params': sum(p.numel() for p in det.model.parameters()),
    })


@app.route('/detect', methods=['POST'])
def detect():
    """
    单次跌倒检测。

    输入: {"samples": [{"x", "y", "z"}, ...]}
    接受任意数量的采样点，自动重采样到150。
    """
    try:
        data = request.get_json(force=True)
    except Exception:
        return jsonify({'error': 'Invalid JSON body'}), 400

    if not data or 'samples' not in data:
        return jsonify({
            'error': 'Missing "samples" field. Expected: {"samples": [...]}'
        }), 400

    samples = data['samples']

    if not isinstance(samples, list) or len(samples) < MIN_SAMPLES:
        return jsonify({
            'error': f'Expected at least {MIN_SAMPLES} sample(s), got {len(samples) if isinstance(samples, list) else "non-list"}'
        }), 400

    # 验证每个采样点有必填字段
    required_fields = ['x', 'y', 'z']
    for i, s in enumerate(samples):
        if not isinstance(s, dict):
            return jsonify({'error': f'sample[{i}] is not an object'}), 400
        for f in required_fields:
            if f not in s:
                return jsonify({
                    'error': f'Missing field "{f}" in sample[{i}]'
                }), 400

    try:
        det = get_detector()
        result = det.predict_from_samples(samples)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Inference failed: {str(e)}'}), 500

    result['num_samples'] = len(samples)
    return jsonify(result)


# ── 错误处理 ────────────────────────────────────────────────────────────────────


@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Internal server error'}), 500


# ── 启动 ────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fall Detection API (FastFallNet)')
    parser.add_argument('--host', default='0.0.0.0', help='绑定地址')
    parser.add_argument('--port', type=int, default=5000, help='端口号')
    parser.add_argument('--debug', action='store_true', help='调试模式')
    parser.add_argument('--model', default=None, help='模型路径（覆盖默认）')
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.5,
        help='跌倒判定阈值 (默认 0.5)',
    )
    args = parser.parse_args()

    FALL_THRESHOLD = args.threshold

    if args.model:
        detector = FallDetector(
            model_path=args.model,
            fall_class_indices=FALL_CLASS_INDICES,
        )
    else:
        detector = get_detector()

    print(f"Starting API server on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)
