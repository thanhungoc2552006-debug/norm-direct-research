# Norm Direct

Norm Direct is an experimental LoRA variant for Llama 2-7B, implemented in PyTorch.

## Motivation and method

A LoRA update $\Delta W=(\alpha/r)BA$ can be dominated by a single singular direction. We test whether reducing that dominance improves test accuracy on ARC and OpenBookQA, using LoRA, DoRA, and PoLAR as baselines.

1. **Warm up with LoRA.** The adapter learns from the task loss until every selected update exceeds a small norm threshold.
2. **Normalize the update.** The forward pass uses $\Delta W/\lVert\Delta W\rVert_F$, giving each adapter update unit Frobenius norm.
3. **Penalize the strongest direction.** The `delta-w1` penalty estimates how much of the update's squared norm comes from its strongest direction, using $\widehat{\sigma}_1(\Delta W)^2/\lVert\Delta W\rVert_F^2$. Power iteration estimates $\sigma_1$ from $A$ and $B$ and reuses the previous direction. We average the penalty across adapters and add it to the task loss with weight $\lambda$.

## Llama 2-7B results

Recorded zero-shot test accuracy (`acc_norm`, with answer scores normalized by length). All runs use rank 32, alpha 32, and seed 0.

| Task | Training | LoRA | DoRA | PoLAR | Norm Direct (λ = 0.01) | Best Norm Direct (λ) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ARC-Challenge | 2 epochs | 57.08% | 56.83% | 56.06% | **58.19%** | **58.19%** (0.01) |
| ARC-Easy | 2 epochs | 83.38% | 83.33% | **83.84%** | 83.42% | 83.42% (0.01) |
| ARC-Challenge | 5 epochs | 57.00% | 57.08% | 56.66% | 58.11% | **58.62%** (0.30) |
| ARC-Easy | 5 epochs | 82.32% | 82.03% | 82.49% | 82.49% | **82.66%** (0.30) |
| OpenBookQA | 5 epochs | 57.00% | **58.20%** | 56.40% | 55.40% | 55.40% (0.01) |

At the fixed λ of 0.01, Norm Direct leads on ARC-Challenge in both protocols and trails LoRA on OpenBookQA. The last column is the highest observed Norm Direct test score across the λ values tried. [Full results and protocols](results/README.md)

## Quick start

```bash
python -m checks.check_protocol
python launch.py --stage plan --config configs/obqa_r32_baselines.json
python launch.py --stage plan --config configs/obqa_r32_norm_direct.json
```

To check the math on CPU, install `requirements-core.txt` and run `python -m checks.check_core`.

To train on Modal, install `requirements-modal.txt`, authenticate a Modal profile, and copy a config to `configs/benchmark.local.json`. Set your W&B entity, project and expected username in the config. Use the Modal Secret named by `runtime.secret_name` with `WANDB_API_KEY` and an `HF_TOKEN` that has Llama 2 access. Run `python launch.py --stage train --config configs/benchmark.local.json --profile MY_PROFILE`. The runner writes a comparison table to the Modal Volume after training and evaluation.

The baseline code uses the PoLAR implementation and its PEFT and evaluation forks at commit `7c9eeabe54cf94e2051632829019c86c4198b3df`. [PoLAR code](https://github.com/kcc-lion/polar) · [Paper](https://arxiv.org/abs/2506.03133)
