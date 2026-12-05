"""Read-only effective-update norms, including LoRA scaling and PoLAR S."""
import math
import re
import torch

from norm_direct.frobenius import factor_norms

TARGETS = {'q_proj', 'k_proj', 'v_proj', 'up_proj', 'down_proj'}


@torch.no_grad()
def model_norm_metrics(model, detail_layers=(5, 15, 25)):
    """Means of per-module norms on the common target pool, never norm(mean W)."""
    groups = {'all': []}
    metrics = {}
    for name, module in model.named_modules():
        target = name.rsplit('.', 1)[-1]
        match = re.search(r'layers\.(\d+)\.(.+)', name)
        if target not in TARGETS or not match or not hasattr(module, 'lora_A') or not hasattr(module, 'lora_B'):
            continue
        active = list(module.active_adapters)
        if len(active) != 1:
            raise ValueError('Norm monitoring requires one active adapter: ' + name)
        adapter = active[0]
        if getattr(module, 'use_dora', {}).get(adapter, False):
            continue  # BA is not the full DoRA update.
        S = module.lora_S[adapter].weight if hasattr(module, 'lora_S') and adapter in module.lora_S else None
        values = factor_norms(module.lora_A[adapter].weight, module.lora_B[adapter].weight,
                             S, float(module.scaling[adapter]))
        groups['all'].append(values)
        groups.setdefault(target, []).append(values)
        if int(match.group(1)) in detail_layers:
            key = f'layer{match.group(1)}.{match.group(2)}'
            metrics['norm_f/' + key] = values['frobenius']
            metrics['norm_2/' + key] = values['spectral']
    for group, rows in groups.items():
        if not rows:
            continue
        suffix = 'mean' if group == 'all' else group + '_mean'
        for prefix, metric in [('norm_f', 'frobenius'), ('norm_2', 'spectral')]:
            metrics[f'{prefix}/{suffix}'] = math.fsum(row[metric] for row in rows) / len(rows)
        metrics['norms/' + group + '_modules'] = len(rows)
    metrics['norms/zero_modules'] = sum(row['spectral'] == 0 for row in groups['all'])
    return metrics
