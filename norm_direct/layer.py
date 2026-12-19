"""Normalized adapter forward and factorized backward."""
from types import MethodType

import torch
from torch.nn import functional as F

from .frobenius import differentiable_frobenius

NORMALIZED_METHODS = ('norm_direct', 'norm_detach')

class _NormalizedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, b, gamma, direct):
        with torch.autocast(device_type=a.device.type, enabled=False):
            rho = differentiable_frobenius(a, b, gamma)
        ctx.save_for_backward(x, a, b, rho)
        ctx.gamma, ctx.direct = gamma, direct
        output = gamma * F.linear(F.linear(x, a), b)
        ctx.set_materialize_grads(False)
        return (output / rho, output) if direct else (output, None)

    @staticmethod
    def backward(ctx, grad, grad_raw):
        x, a, b, rho = ctx.saved_tensors
        gamma = ctx.gamma
        with torch.autocast(device_type=a.device.type, enabled=False):
            z = x.to(a.dtype).reshape(-1, a.shape[1])
            za = z @ a.T
            g = (grad.to(a.dtype).reshape(-1, b.shape[0]) if grad is not None
                 else z.new_zeros((len(z), b.shape[0])))
            gb_input = g @ b
            radial = gamma**3 * ((za @ b.T) * g).sum() / rho.pow(3)
            grad_a = gamma * (gb_input.T @ z) / rho - radial * ((b.T @ b) @ a)
            grad_b = gamma * (g.T @ za) / rho - radial * (b @ (a @ a.T))
            grad_x = gamma * (gb_input @ a)
            if ctx.direct:
                grad_x = grad_x / rho
            # Raw is a separate output of the original multiplication. Its
            # derivative has neither a 1/rho factor nor a radial correction.
            if grad_raw is not None:
                h = grad_raw.to(a.dtype).reshape(-1, b.shape[0])
                hb = h @ b
                grad_a = grad_a + gamma * (hb.T @ z)
                grad_b = grad_b + gamma * (h.T @ za)
                grad_x = grad_x + gamma * (hb @ a)
        return grad_x.reshape_as(x).to(x.dtype), grad_a, grad_b, None, None


def normalized_linear(x, a, b, gamma, direct):
    return _NormalizedLinear.apply(x, a, b, gamma, direct)[0]


def activation_outputs(x, a, b, gamma):
    """Return pre-division and normalized outputs from one LoRA matmul pair."""
    normalized, raw = _NormalizedLinear.apply(x, a, b, gamma, True)
    return raw, normalized


def install_forward(model, factors, method, active, activation=None):
    modules = dict(model.named_modules())
    direct = method == 'norm_direct'
    for factor in factors:
        module = modules[factor.name]
        adapter, = module.active_adapters
        original = module.forward

        def forward(layer, x, *args, _factor=factor, _adapter=adapter, _original=original, **kwargs):
            enabled = active()
            observe = activation is not None and activation.collecting
            if not enabled and not observe:
                return _original(x, *args, **kwargs)
            if layer.disable_adapters or layer.merged or list(layer.active_adapters) != [_adapter]:
                raise RuntimeError('Expected one active, unmerged LoRA adapter')
            value = layer.get_base_layer()(x, *args, **kwargs)
            dropped = layer.lora_dropout[_adapter](x.to(_factor.A.dtype))
            if observe:
                if enabled:
                    raw, change = activation_outputs(dropped, _factor.A, _factor.B, _factor.gamma)
                else:
                    raw = change = layer.lora_B[_adapter](layer.lora_A[_adapter](dropped)) * _factor.gamma
                activation.record(_factor.name, dropped, raw, change if enabled else None)
            else:
                change = normalized_linear(dropped, _factor.A, _factor.B, _factor.gamma, direct)
            return (value + change).to(value.dtype)

        module.forward = MethodType(forward, module)
