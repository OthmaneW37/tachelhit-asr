#!/usr/bin/env bash
# Phase A end to end on WSL: zero-shot baseline, then Whisper-small fine-tuning, then evaluation.
# Run as root in the ROCm distro:  wsl -d Ubuntu-24.04 -u root -- bash scripts/run_phase_a.sh
# Re-running resumes: finished evaluations are skipped and training continues from its last checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
source /opt/tachelhit-venv/bin/activate
export HSA_ENABLE_DXG_DETECTION=1
# Reuse files already downloaded on Windows.
export HF_HUB_CACHE=${HF_HUB_CACHE:-/mnt/c/Users/othma/.cache/huggingface/hub}
RUN=outputs/whisper-small-shi2ar
mkdir -p outputs

# Full test sets, plus the 6 dahimi films that training never sees.
evaluate() {  # evaluate <model> <output name>
    if [ ! -f "outputs/eval/$2/test/metrics.json" ]; then
        python -W ignore -m tachelhit_asr.evaluate --model "$1" \
            --sources dahimi tutlait_souss --split test --out "outputs/eval/$2/test"
    fi
    if [ ! -f "outputs/eval/$2/test_unseen/metrics.json" ]; then
        python -W ignore -m tachelhit_asr.evaluate --model "$1" \
            --sources dahimi --split test_unseen --out "outputs/eval/$2/test_unseen"
    fi
}

echo "== zero-shot baseline $(date)"
evaluate openai/whisper-small whisper-small-zeroshot

echo "== fine-tuning $(date)"
if [ ! -f "$RUN/eval_metrics.json" ]; then
    resume=()
    if compgen -G "$RUN/checkpoint-*" > /dev/null; then resume=(--resume); fi
    python -W ignore -m tachelhit_asr.train --config configs/whisper-small-shi2ar.yaml "${resume[@]}"
fi

echo "== fine-tuned evaluation $(date)"
evaluate "$RUN" whisper-small-shi2ar
echo "== done $(date)"
