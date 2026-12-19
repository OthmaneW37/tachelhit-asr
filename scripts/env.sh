# Sourced by the other scripts: venv, ROCm flag and Hugging Face cache for WSL.
source "${VENV:-/opt/tachelhit-venv}/bin/activate"
export HSA_ENABLE_DXG_DETECTION=1
export PYTHONUNBUFFERED=1
# Reuse files already downloaded on Windows, if any, instead of a second copy inside WSL.
if [ -z "${HF_HUB_CACHE:-}" ]; then
    for dir in /mnt/c/Users/*/.cache/huggingface/hub; do
        if [ -d "$dir" ]; then export HF_HUB_CACHE="$dir"; break; fi
    done
fi
