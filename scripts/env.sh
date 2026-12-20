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
if [ -z "${HF_TOKEN_PATH:-}" ] && [ -z "${HF_TOKEN:-}" ]; then
    for tok in /mnt/c/Users/*/.cache/huggingface/token; do
        if [ -f "$tok" ]; then export HF_TOKEN_PATH="$tok"; break; fi
    done
fi

# On WSL, Linux's file cache and the GPU memory both grow the Windows page file. On a nearly full C:
# drive that can stop everything, so long runs cap the former and stop before the disk is full.
limit_memory() {  # limit_memory "$0" "$@": re-run the calling script in a memory-capped scope
    if [ -z "${TACHELHIT_SCOPE:-}" ] && [ "$(ps -p 1 -o comm=)" = systemd ]; then
        export TACHELHIT_SCOPE=1
        exec systemd-run --scope -q -p "MemoryHigh=${MEMORY_HIGH:-3500M}" bash "$@"
    fi
}
guard_disk() {  # stops the training started by this script when less than 1 GB is left on C:
    [ -d /mnt/c ] || return 0
    local parent=$$
    while kill -0 "$parent" 2>/dev/null; do
        if [ "$(df --output=avail -k /mnt/c | tail -1)" -lt 1000000 ]; then
            echo "ERROR: less than 1 GB free on C:, stopping. Free some space and run again."
            pkill -P "$parent" python || true
            return 0
        fi
        sleep 5
    done
}
