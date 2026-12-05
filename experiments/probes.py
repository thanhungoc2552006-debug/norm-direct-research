"""Training diagnostics, including a reversible AdamW learning-rate probe."""
from copy import deepcopy

import torch

from norm_direct.frobenius import factor_norm
from .projection import module_key


def batch_fingerprint(inputs, digest):
    for key, value in sorted(inputs.items()):
        if isinstance(value, torch.Tensor):
            array = value.detach().cpu().contiguous().numpy()
            digest.update(repr((key, array.shape, str(array.dtype))).encode())
            digest.update(array.tobytes())


@torch.no_grad()
def optimizer_probe(optimizer, factors, rates):
    """Use already-unscaled, clipped gradients; restore parameters and moments on exit."""
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError('LR probe requires the underlying torch AdamW optimizer')
    params = [p for group in optimizer.param_groups for p in group['params']]
    if not all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in params):
        return None
    weights = [p.detach().clone() for p in params]
    state = deepcopy(optimizer.state_dict())
    norms = [factor_norm(f.A, f.B, 1.) for f in factors]
    rows = []

    def restore():
        for p, w in zip(params, weights):
            p.copy_(w)
        optimizer.load_state_dict(deepcopy(state))

    try:
        for rate in rates:
            restore()
            for group in optimizer.param_groups:
                group['lr'] = rate
            optimizer.step()
            for factor, before in zip(factors, norms):
                after = factor_norm(factor.A, factor.B, 1.)
                rows.append({
                    'module': module_key(factor.name), 'learning_rate': rate,
                    'norm_before': before, 'norm_after': after,
                    'delta_norm': after - before, 'delta_norm_over_lr2': (after - before) / rate**2,
                    'delta_norm_squared': (after - before) * (after + before),
                })
    finally:
        restore()
    return rows
