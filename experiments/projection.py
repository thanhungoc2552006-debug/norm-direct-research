"""In-place projection baselines kept separate from Norm Direct."""
import math
import re
import time

import torch

from norm_direct.frobenius import factor_norm

def module_key(name):
    match = re.search(r'layers\.(\d+)\.(.+)', name)
    return f'layer{match.group(1)}.{match.group(2)}' if match else name

@torch.no_grad()
def capture_targets(factors, min_frobenius):
    """All targets are taken at the same boundary; never change A or B here."""
    targets = {}
    for factor in factors:
        rho = factor_norm(factor.A, factor.B, factor.gamma)
        if rho <= min_frobenius:
            raise ValueError(f'Cannot freeze near-zero Delta-W: {factor.name}, norm={rho}. '
                             'Choose a later fix_after_updates in a new experiment.')
        targets[factor.name] = rho
    return targets


@torch.no_grad()
def project_to_targets(factors, targets, min_frobenius=1e-6, tolerance=2e-5, *, split_scale=False):
    """Validate all projected factors before copying into the existing parameters."""
    if set(targets) != {factor.name for factor in factors}:
        raise ValueError('Target names must exactly match all selected adapters')
    started = time.perf_counter()
    plans = []
    for factor in factors:
        rho = targets[factor.name]
        if not isinstance(rho, (int, float)) or isinstance(rho, bool) or not math.isfinite(rho) or rho <= min_frobenius:
            raise ValueError('Invalid learned target: ' + factor.name)
        if factor.A.dtype not in (torch.float32, torch.float64) or factor.B.dtype != factor.A.dtype:
            raise ValueError('Projection requires FP32/FP64 A and B')
        before = factor_norm(factor.A, factor.B, factor.gamma)
        if before <= min_frobenius:
            raise FloatingPointError('Frozen adapter collapsed to near zero: ' + factor.name)
        scale = rho / before
        if split_scale:
            factor_scale = math.sqrt(scale)
            candidate_a = (factor.A.double() * factor_scale).to(factor.A.dtype)
            candidate_b = (factor.B.double() * factor_scale).to(factor.B.dtype)
        else:
            candidate_a = factor.A
            candidate_b = (factor.B.double() * scale).to(factor.B.dtype)
        after = factor_norm(candidate_a, candidate_b, factor.gamma)
        error = abs(after / rho - 1)
        if error > tolerance:
            raise FloatingPointError('Rescaled norm misses its learned target: ' + factor.name)
        plans.append((factor, candidate_a, candidate_b, before, after, scale, error))
    metrics = {'projection/modules_total': len(plans), 'projection/modules_projected': len(plans)}
    for factor, candidate_a, candidate_b, before, after, scale, error in plans:
        if split_scale:
            factor.A.copy_(candidate_a)
        factor.B.copy_(candidate_b)
        key = module_key(factor.name)
        metrics[f'projection/{key}/frobenius_pre'] = before
        metrics[f'projection/{key}/frobenius_post'] = after
        metrics[f'projection/{key}/target_relative_error'] = error
    if plans:
        before = [row[3] for row in plans]; after = [row[4] for row in plans]
        metrics.update({'projection/frobenius_pre_mean': sum(before)/len(before),
            'projection/frobenius_post_mean': sum(after)/len(after),
            'projection/frobenius_post_min': min(after), 'projection/frobenius_post_max': max(after),
            'projection/scale_min': min(row[5] for row in plans),
            'projection/scale_max': max(row[5] for row in plans),
            'projection/target_relative_error_max': max(row[6] for row in plans)})
    metrics['projection/compute_seconds'] = time.perf_counter() - started
    return metrics
