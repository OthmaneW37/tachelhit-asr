"""Device selection, with the settings AMD GPUs need."""

import torch


def setup_device() -> tuple[str, torch.dtype]:
    """Return (device, dtype) for inference and configure attention for the current GPU.

    PyTorch's ROCm build for RDNA4 ships no flash / memory-efficient attention kernel, so attention
    falls back to the "math" implementation, which silently computes in float32. Keeping it in bf16
    makes it ~5x faster with half the memory (measured on an RX 9060 XT), and changes nothing on
    GPUs that have the optimised kernels.

    MIOpen (AMD's cuDNN) compiles its convolution kernels again for every new input length: 10 s per
    audio clip for MMS inference, 70 s per training step, against 0.1 s and 0.7 s without it.
    """
    if not torch.cuda.is_available():  # ROCm builds also report "cuda"
        return "cpu", torch.float32
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(True)
    if torch.version.hip:
        torch.backends.cudnn.enabled = False  # on ROCm this switch controls MIOpen
    return "cuda", torch.bfloat16
