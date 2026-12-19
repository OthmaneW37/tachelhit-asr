"""Device selection, with the attention setting AMD GPUs need."""

import torch


def setup_device() -> tuple[str, torch.dtype]:
    """Return (device, dtype) for inference and configure attention for the current GPU.

    PyTorch's ROCm build for RDNA4 ships no flash / memory-efficient attention kernel, so attention
    falls back to the "math" implementation, which silently computes in float32. Keeping it in bf16
    makes it ~5x faster with half the memory (measured on an RX 9060 XT), and changes nothing on
    GPUs that have the optimised kernels.
    """
    if not torch.cuda.is_available():  # ROCm builds also report "cuda"
        return "cpu", torch.float32
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
    return "cuda", torch.bfloat16
