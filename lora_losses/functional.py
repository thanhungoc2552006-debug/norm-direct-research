"""Masked token L2 means for raw LoRA activation and final-block drift."""
from collections.abc import Iterable

import torch
from torch import Tensor


def _mask(attention_mask: Tensor) -> tuple[Tensor, Tensor]:
    if attention_mask.ndim != 2 or attention_mask.numel() == 0:
        raise ValueError("Expected a nonempty attention_mask of shape [batch, tokens]")
    valid = attention_mask.bool()
    count = valid.sum(dim=-1)
    if (count == 0).any():
        raise ValueError("Each example must have at least one valid token")
    return valid, count


def _mean_l2(x: Tensor, valid: Tensor, count: Tensor, scale: float = 1.0) -> Tensor:
    if x.ndim != 3 or x.shape[:2] != valid.shape or x.shape[-1] == 0:
        raise ValueError("Expected [batch, tokens, features] matching attention_mask")
    if x.device != valid.device or not x.is_floating_point():
        raise ValueError("Expected floating point activations on the mask device")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    lengths = torch.linalg.vector_norm(x, dim=-1, dtype=dtype) * scale
    return (lengths.masked_fill(~valid, 0).sum(-1) / count).mean()


def activation_loss(outputs: Tensor | Iterable[Tensor], attention_mask: Tensor) -> Tensor:
    """Mean L2 of the scaled LoRA branch over valid tokens, examples and adapters.

    Pass one [B,T,D] tensor, a [K,B,T,D] stack or an iterable of [B,T,D_k]
    tensors. Each branch already includes its own LoRA scaling and dropout.
    """
    valid, count = _mask(attention_mask)
    if isinstance(outputs, Tensor):
        if outputs.ndim == 3:
            return _mean_l2(outputs, valid, count)
        if outputs.ndim != 4:
            raise ValueError("Expected [B,T,D] or [K,B,T,D] adapter outputs")
    terms = [_mean_l2(x, valid, count) for x in outputs]
    if not terms:
        raise ValueError("Expected at least one LoRA output")
    return torch.stack(terms).mean()


def drift_loss(student: Tensor, reference: Tensor, attention_mask: Tensor) -> Tensor:
    """Mean L2 distance before final normalization. Only student gets gradients."""
    if student.ndim != 3 or student.shape != reference.shape:
        raise ValueError("Expected matching student and reference shapes [B,T,D]")
    if not student.is_floating_point() or not reference.is_floating_point():
        raise ValueError("Hidden states must be floating point")
    if student.device != reference.device:
        raise ValueError("Hidden states must be on the same device")
    valid, count = _mask(attention_mask)
    dtype = torch.float64 if torch.float64 in (student.dtype, reference.dtype) else torch.float32
    delta = student.to(dtype) - reference.detach().to(dtype)
    return _mean_l2(delta, valid, count)
