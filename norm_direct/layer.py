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
        return output / rho if direct else output

    @staticmethod
    def backward(ctx, grad):
        x, a, b, rho = ctx.saved_tensors
        gamma = ctx.gamma
        with torch.autocast(device_type=a.device.type, enabled=False):
            z = x.to(a.dtype).reshape(-1, a.shape[1])
            g = grad.to(a.dtype).reshape(-1, b.shape[0])
            za = z @ a.T
            gb_input = g @ b
            radial = gamma**3 * ((za @ b.T) * g).sum() / rho.pow(3)
            grad_a = gamma * (gb_input.T @ z) / rho - radial * ((b.T @ b) @ a)
            grad_b = gamma * (g.T @ za) / rho - radial * (b @ (a @ a.T))
            grad_x = gamma * (gb_input @ a)
            if ctx.direct:
                grad_x = grad_x / rho
        return grad_x.reshape_as(x).to(x.dtype), grad_a, grad_b, None, None


def normalized_linear(x, a, b, gamma, direct):
    return _NormalizedLinear.apply(x, a, b, gamma, direct)


def install_forward(model, factors, method, active):
    modules = dict(model.named_modules())
    direct = method == 'norm_direct'
    for factor in factors:
        module = modules[factor.name]
        adapter, = module.active_adapters
        original = module.forward

        def forward(layer, x, *args, _factor=factor, _adapter=adapter, _original=original, **kwargs):
            if not active():
                return _original(x, *args, **kwargs)
            if layer.disable_adapters or layer.merged or list(layer.active_adapters) != [_adapter]:
                raise RuntimeError('Expected one active, unmerged LoRA adapter')
            value = layer.get_base_layer()(x, *args, **kwargs)
            dropped = layer.lora_dropout[_adapter](x.to(_factor.A.dtype))
            change = normalized_linear(dropped, _factor.A, _factor.B, _factor.gamma, direct)
            return (value + change).to(value.dtype)

        module.forward = MethodType(forward, module)
