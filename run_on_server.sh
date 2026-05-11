#!/bin/bash
# ============================================================
# run_ablation_v3_server.sh
# 消融实验 v3 - Linux 服务器启动脚本
# 使用方法: bash run_ablation_v3_server.sh
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs"
RESULTS_DIR="$SCRIPT_DIR/experiment_results"
mkdir -p "$LOG_DIR" "$RESULTS_DIR"

# ---- 1. 检测 Python 路径 ----
if command -v python3 &>/dev/null; then
    PYTHON=python3
elif command -v python &>/dev/null; then
    PYTHON=python
else
    echo "[ERROR] 未找到 Python，请先安装 Python 3.8+"
    exit 1
fi

echo "============================================================"
echo " 消融实验 v3 - 服务器启动脚本"
echo " Python: $($PYTHON --version)"
echo " PyTorch CUDA: $($PYTHON -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count(), "GPU(s)")' 2>/dev/null || echo 'torch 未安装')"
echo "============================================================"

# ---- 2. 检查数据集路径 ----
# 优先查找 ~/paper/datasets，其次当前目录的 ../datasets
DATASETS=""
for candidate in "$HOME/paper/datasets" "$(dirname $SCRIPT_DIR)/datasets" "$SCRIPT_DIR/../datasets"; do
    if [ -d "$candidate/MobiFall" ] && [ -d "$candidate/UniMiB-SHAR" ]; then
        DATASETS="$candidate"
        echo "[INFO] 找到数据集目录: $DATASETS"
        break
    fi
done

if [ -z "$DATASETS" ]; then
    echo "[WARN] 未自动找到数据集，请确认已将数据集放在以下位置之一："
    echo "  - $HOME/paper/datasets/MobiFall/"
    echo "  - $HOME/paper/datasets/UniMiB-SHAR/"
    echo "  - $(dirname $SCRIPT_DIR)/datasets/MobiFall/"
    echo "  - $(dirname $SCRIPT_DIR)/datasets/UniMiB-SHAR/"
    echo ""
    echo "如果路径不同，请修改 run_ablation_v3.py 中的 DATASETS_ROOT_CANDIDATES 变量"
fi

# ---- 3. 运行实验 ----
echo ""
echo "[START] $(date '+%Y-%m-%d %H:%M:%S') 开始运行全部消融实验..."
echo ""

# 先跑 MobiFall
echo ">>> [1/2] MobiFall 数据集 (A+B+C 三类共 15 组实验)"
nohup $PYTHON "$SCRIPT_DIR/run_ablation_v3.py" MobiFall \
    > "$LOG_DIR/ablation_v3_mobifall_stdout.txt" 2>&1
echo "[DONE] MobiFall 完成: $(date '+%Y-%m-%d %H:%M:%S')"

# 再跑 UniMiB-SHAR
echo ""
echo ">>> [2/2] UniMiB-SHAR 数据集 (A+B+C 三类共 15 组实验)"
nohup $PYTHON "$SCRIPT_DIR/run_ablation_v3.py" UniMiB-SHAR \
    > "$LOG_DIR/ablation_v3_unimib_stdout.txt" 2>&1
echo "[DONE] UniMiB-SHAR 完成: $(date '+%Y-%m-%d %H:%M:%S')"

echo ""
echo "============================================================"
echo " 全部实验结束: $(date '+%Y-%m-%d %H:%M:%S')"
echo " 结果文件:"
ls -lh "$RESULTS_DIR"/ablation_v3_*.csv 2>/dev/null || echo "  (CSV 文件将在实验结束后生成)"
echo "============================================================"
