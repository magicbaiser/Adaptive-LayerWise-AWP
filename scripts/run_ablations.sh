#!/usr/bin/env bash
# The seed-0 run with EMA beta=0.9 and start=0 is already a main experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
names=(no_ema beta05 beta099 start100)
summary=outputs/ablation_summary.csv

# main.py appends logs. Never train over a previous or partially completed run.
for variant in "${names[@]}"; do
    dir="outputs/adaptive_awp_seed0_$variant"
    if [[ -e "$dir" ]]; then
        echo "Existing experiment $dir. Use a fresh checkout or preserve it elsewhere first." >&2
        exit 1
    fi
done
if [[ -e "$summary" ]]; then
    echo "Existing $summary. Preserve the original before starting a new sweep." >&2
    exit 1
fi

run_variant() {
    local exp="adaptive_awp_seed0_$1"
    shift
    echo "[Train] $exp $*"
    python main.py --method adaptive_awp --seed 0 --epochs 200 --exp-name "$exp" "$@"
    echo "[Eval] $exp"
    python eval.py --exp-dir "outputs/$exp" --seed 0 --batch-size 512 --summary-csv "$summary"
}

run_variant no_ema --disable-ema
run_variant beta05 --ema-beta 0.5
run_variant beta099 --ema-beta 0.99
run_variant start100 --adaptive-start-epoch 100
