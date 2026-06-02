"""
test_api_e2e.py — FastFallNet Flask API 端到端测试

用法: python test_api_e2e.py [--host 127.0.0.1] [--port 5050]
"""
import json
import sys
import argparse
import urllib.request
import urllib.error
import numpy as np


def post_detect(base_url, samples):
    body = json.dumps({'samples': samples}).encode()
    req = urllib.request.Request(
        f'{base_url}/detect',
        data=body,
        headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=5050)
    args = parser.parse_args()
    BASE = f'http://{args.host}:{args.port}'

    passed = 0
    failed = 0

    def check(name, cond, result):
        nonlocal passed, failed
        status = 'PASS' if cond else 'FAIL'
        symbol = '✓' if cond else '✗'
        fp = result.get('fall_probability', 0)
        pred = result.get('predicted_name', '?')
        print(f'  [{symbol}] {status}  is_fall={result["is_fall"]}  '
              f'fall_prob={fp:.4f}  pred={pred}')
        if cond:
            passed += 1
        else:
            failed += 1

    # ── Test 0: health ──────────────────────────────────────────────────────────
    print('Test 0: /health')
    with urllib.request.urlopen(f'{BASE}/health', timeout=5) as r:
        h = json.loads(r.read())
    print(f'  status={h["status"]}  model_loaded={h["model_loaded"]}')
    assert h['status'] == 'ok'

    # ── Test 1: 静止数据 ─────────────────────────────────────────────────────────
    print('\nTest 1: Still data — 150 samples (z≈9.8) → non-fall')
    samples_still = [{'x': 0.05, 'y': 0.02, 'z': 9.80}] * 150
    r1 = post_detect(BASE, samples_still)
    check('still', not r1['is_fall'], r1)

    # ── Test 2: 跌倒模拟 ─────────────────────────────────────────────────────────
    print('\nTest 2: Fall simulation — sudden impact → fall')
    fall_s = []
    for i in range(150):
        if i < 50:
            fall_s.append({'x': 0.1,  'y': 0.1,   'z': 9.8})
        elif i < 55:
            fall_s.append({'x': 15.0, 'y': -10.0, 'z': -25.0})
        elif i < 80:
            fall_s.append({'x': 1.0,  'y': 0.5,   'z': 2.0})
        else:
            fall_s.append({'x': 0.0,  'y': 0.0,   'z': 9.8})
    r2 = post_detect(BASE, fall_s)
    check('fall', r2['is_fall'], r2)

    # ── Test 3: 稀疏样本（自动插值）────────────────────────────────────────────────
    print('\nTest 3: Sparse 20 samples → auto-interpolated to 150 → non-fall')
    sparse_s = [{'x': 0.05, 'y': 0.02, 'z': 9.80}] * 20
    r3 = post_detect(BASE, sparse_s)
    check('sparse', not r3['is_fall'], r3)
    print(f'  num_samples_received={r3["num_samples"]}')

    # ── Test 4: 走路模拟（随机扰动）──────────────────────────────────────────────
    print('\nTest 4: Walking simulation — periodic oscillation → non-fall')
    t = np.linspace(0, 3, 150)
    walk_s = [
        {'x': float(0.5 * np.sin(2 * np.pi * 1.8 * ti) + 0.1),
         'y': float(0.3 * np.cos(2 * np.pi * 1.8 * ti) + 0.05),
         'z': float(9.8 + 0.8 * np.sin(2 * np.pi * 1.8 * ti))}
        for ti in t
    ]
    r4 = post_detect(BASE, walk_s)
    check('walk', not r4['is_fall'], r4)

    # ── Test 5: 极短样本 (1 sample) ──────────────────────────────────────────────
    print('\nTest 5: Single sample → auto-expanded → non-fall')
    r5 = post_detect(BASE, [{'x': 0.0, 'y': 0.0, 'z': 9.8}])
    check('single', not r5['is_fall'], r5)

    # ── 汇总 ────────────────────────────────────────────────────────────────────
    print()
    print('=' * 50)
    print(f'Results: {passed} passed, {failed} failed')
    if failed == 0:
        print('All tests PASSED!')
    else:
        print('Some tests FAILED — check model or threshold.')
    print('=' * 50)

    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
