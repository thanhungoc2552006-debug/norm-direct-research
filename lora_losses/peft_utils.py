"""Single-device training helper for ordinary PEFT LoRA on Llama-like models."""
from collections.abc import Collection, Mapping
from contextlib import ExitStack, contextmanager
from math import isfinite
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .functional import _mask, _mean_l2, drift_loss


class LossTerms(NamedTuple):
    """Total loss and the three unweighted components. Disabled terms are zero."""
    loss: Tensor
    task: Tensor
    act: Tensor
    drift: Tensor


def _branches(model, targets):
    found = set()
    if isinstance(targets, str):
        targets = [targets]
    for name, layer in model.named_modules():
        if not hasattr(layer, "lora_A") or not hasattr(layer, "lora_B"):
            continue
        if layer.merged or layer.disable_adapters or len(layer.active_adapters) != 1:
            raise ValueError(f"{name} needs one enabled, unmerged LoRA adapter")
        key = layer.active_adapters[0]
        if key not in layer.lora_B or getattr(layer, "use_dora", {}).get(key, False):
            raise ValueError(f"{name} needs standard linear LoRA")
        leaf = name.rsplit(".", 1)[-1]
        if targets is None or leaf in targets:
            found.add(leaf)
            yield name, layer.lora_B[key], abs(float(layer.scaling[key]))
    if not found:
        raise ValueError("No matching PEFT LoRA projections")
    if targets is not None and set(targets) - found:
        raise ValueError(f"Unknown LoRA projections: {sorted(set(targets) - found)}")


@contextmanager
def _before_norm(norm):
    states = []

    def capture(module, args):
        states.append(args[0])

    handle = norm.register_forward_pre_hook(capture)
    try:
        yield states
        if len(states) != 1:
            raise RuntimeError("Expected a single call to decoder.norm")
    finally:
        handle.remove()


@torch.no_grad()
def _reference(model, decoder, batch):
    # Use only the decoder. Keep no-grad casts out of the training autocast cache.
    device = batch["attention_mask"].device.type
    inputs = {k: batch[k] for k in ("input_ids", "inputs_embeds", "attention_mask", "position_ids")
              if k in batch}
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with model.disable_adapter(), _before_norm(decoder.norm) as states, torch.autocast(
            device, enabled=torch.is_autocast_enabled(device),
            dtype=torch.get_autocast_dtype(device), cache_enabled=False,
        ):
            decoder(**inputs, use_cache=False, output_hidden_states=False, output_attentions=False)
        return states[0].detach()
    finally:
        for module, training in modes:
            module.training = training


def peft_loss(
    model: nn.Module,
    batch: Mapping[str, Tensor],
    *,
    lambda_act: float = 1.0,
    lambda_drift: float = 0.0,
    targets: Collection[str] | None = None,
) -> LossTerms:
    """Compute the task loss and optional penalties on one labeled microbatch.

    Use a frozen backbone, a single active linear LoRA adapter and no checkpointing.
    Drift requires model.get_base_model().model.norm. The targets filter applies
    only to activation. No second forward is needed when lambda_drift is zero.
    """
    if any(not isfinite(w) or w < 0 for w in (lambda_act, lambda_drift)):
        raise ValueError("Loss coefficients must be finite and nonnegative")
    if not (lambda_act or lambda_drift):
        task = model(**batch).loss
        zero = task.new_zeros(())
        return LossTerms(task, task, zero, zero)
    if getattr(model, "is_gradient_checkpointing", False):
        raise ValueError("Disable gradient checkpointing before using peft_loss")
    if "adapter_names" in batch or batch.get("past_key_values") is not None:
        raise ValueError("Use full sequences with one active adapter")
    valid, count = _mask(batch["attention_mask"])
    branches = list(_branches(model, targets if lambda_act else None))
    if lambda_drift:
        decoder = model.get_base_model().model
        reference = _reference(model, decoder, batch)

    terms = {}

    def hook(name, scale):
        def capture(module, args, out):
            if name in terms:
                raise RuntimeError(f"LoRA projection called twice: {name}")
            # B receives A(dropout(h)). PEFT applies scaling after B returns.
            terms[name] = _mean_l2(out, valid, count, scale)
        return capture

    with ExitStack() as hooks:
        if lambda_act:
            for name, module, scale in branches:
                handle = module.register_forward_hook(hook(name, scale))
                hooks.callback(handle.remove)
        if lambda_drift:
            states = hooks.enter_context(_before_norm(decoder.norm))
        task = model(**batch).loss

    if task is None or task.ndim != 0:
        raise ValueError("The model must return a scalar loss. Supply labels in batch.")
    act = drift = task.new_zeros(())
    if lambda_act:
        if len(terms) != len(branches):
            raise RuntimeError("Some selected LoRA projections did not run")
        act = torch.stack(list(terms.values())).mean()
    if lambda_drift:
        drift = drift_loss(states[0], reference, valid)
    return LossTerms(task + lambda_act * act + lambda_drift * drift, task, act, drift)
