#!/usr/bin/env bash
set -euo pipefail

# 用法示例：
#   1) 仅跑 seed=0 的 4 个基线（默认）：
#      GPU=7 bash run.sh
#   2) 跑全量 3 个种子（4 个基线）：
#      GPU=7 SEEDS="0 1 2" bash run.sh
#   3) 单跑某一个方法（适合多卡并行，每张卡开一个 screen）：
#      GPU=6 METHODS="rat_wp" SEEDS="0 1 2" bash run.sh

GPU=${GPU:-0}
SEEDS=${SEEDS:-"0"}
METHODS=${METHODS:-"at awp rat_wp uniform_awp"}
EPOCHS=${EPOCHS:-200}
EVAL_BS=${EVAL_BS:-512}

export CUDA_VISIBLE_DEVICES=${GPU}

# 若尚未生成物理隔离划分文件，先自动生成
if [ ! -f "splits/cifar10_split.json" ]; then
    python scripts/make_split.py --data-dir ./data --output ./splits/cifar10_split.json --seed 42
fi

for seed in ${SEEDS}; do
    for method in ${METHODS}; do
        exp_name="${method}_seed${seed}"
        exp_dir="outputs/${exp_name}"
        echo "============================================================"
        echo "[Run] method=${method} | seed=${seed} | GPU=${GPU}"
        echo "============================================================"

        if [ ! -f "${exp_dir}/last.pth" ]; then
            python main.py \
                --method "${method}" \
                --seed "${seed}" \
                --epochs "${EPOCHS}" \
                --exp-name "${exp_name}"
        else
            echo "[Skip Train] ${exp_dir}/last.pth 已存在，直接进入评测"
        fi

        if [ ! -f "${exp_dir}/eval_results.json" ]; then
            python eval.py \
                --exp-dir "${exp_dir}" \
                --batch-size "${EVAL_BS}" \
                --seed "${seed}"
        else
            echo "[Skip Eval] ${exp_dir}/eval_results.json 已存在"
        fi
    done
done
