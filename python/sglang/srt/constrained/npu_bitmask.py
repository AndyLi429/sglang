import logging

import torch

from sglang.srt.hardware_backend.npu.tilelang_dispatch import get_tilelang_kernel

logger = logging.getLogger(__name__)


def apply_token_bitmask(logits, bitmask):
    if (
        logits.ndim == 2
        and logits.dtype == torch.float32
        and logits.is_contiguous()
        and logits.shape[0]
        and logits.shape[1]
        and logits.shape[1] % 64 == 0
        and bitmask.shape == (logits.shape[0], logits.shape[1] // 32)
        and bitmask.dtype == torch.int32
        and bitmask.is_contiguous()
        and logits.device == bitmask.device
    ):
        kernel = get_tilelang_kernel(
            logits.device,
            "grammar.npu_tilelang_bitmask.apply_token_bitmask_tl",
            logits.shape[1],
        )
        if kernel is not None:
            try:
                kernel(logits, bitmask)
                return logits
            except RuntimeError as exc:
                # 207001 can be left by a CANN allocation which PyTorch retried
                # successfully. Applying the same bitmask again is idempotent.
                if (
                    not str(exc).endswith("aclError 207001")
                    or torch.npu.is_current_stream_capturing()
                ):
                    raise
                logger.warning(
                    "TileLang bitmask launch reported an allocation error. "
                    "Retrying with the SGLang NPU kernel."
                )

    from sgl_kernel_npu.operators.sampler import apply_token_bitmask as baseline

    return baseline(logits, bitmask)
