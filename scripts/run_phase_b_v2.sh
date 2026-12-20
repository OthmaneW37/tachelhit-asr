#!/usr/bin/env bash
# Phase B v2 on WSL: semi-supervised MMS adapter training (gold + Souss pseudo-labels + aug),
# followed by greedy and KenLM evaluation on held-out test sets.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
limit_memory "scripts/$(basename "$0")" "$@"
guard_disk &

echo "== Phase B v2 training $(date)"
python -W ignore -m tachelhit_asr.train_ctc --config configs/mms-shi-latin-v2.yaml

echo "== Phase B v2 evaluation (greedy) $(date)"
python -W ignore -m tachelhit_asr.evaluate --model outputs/mms-shi-latin-v2 --batch-size 8 \
    --sources aitdihim_latin tosd --split test --out results/phase_b/mms-shi-latin-v2-greedy

echo "== Phase B v2 KenLM tuning + evaluation $(date)"
python -W ignore scripts/tune_lm.py --model outputs/mms-shi-latin-v2 \
    --lm outputs/lm/tachelhit_3gram.arpa --out results/phase_b/mms-shi-latin-v2-lm-tuning.json
echo "== done $(date)"
