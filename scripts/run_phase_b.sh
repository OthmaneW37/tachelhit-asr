#!/usr/bin/env bash
# Phase B on WSL: stock MMS baseline, adapter fine-tuning, evaluation on held-out sentences.
# Run as root in the ROCm distro:  wsl -d Ubuntu-24.04 -u root -- bash scripts/run_phase_b.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
limit_memory "scripts/$(basename "$0")" "$@"
guard_disk &

evaluate() {  # evaluate <model> <output name>
    if [ ! -f "results/phase_b/$2/metrics.json" ]; then
        python -W ignore -m tachelhit_asr.evaluate --model "$1" --batch-size 8 \
            --sources aitdihim_latin tosd --split test --out "results/phase_b/$2"
    fi
}

echo "== stock MMS $(date)"
evaluate facebook/mms-1b-all mms-1b-all-zeroshot
echo "== adapter fine-tuning $(date)"
if [ ! -f outputs/mms-shi-latin/done ]; then
    python -W ignore -m tachelhit_asr.train_ctc --config configs/mms-shi-latin.yaml
    touch outputs/mms-shi-latin/done
fi
echo "== fine-tuned evaluation $(date)"
evaluate outputs/mms-shi-latin mms-shi-latin
echo "== done $(date)"
