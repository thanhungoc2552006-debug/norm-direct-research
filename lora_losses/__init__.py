"""Portable raw LoRA activation and final-block feature drift penalties."""
from .functional import activation_loss, drift_loss
from .peft_utils import LossTerms, peft_loss

__all__ = ["activation_loss", "drift_loss", "peft_loss", "LossTerms"]
