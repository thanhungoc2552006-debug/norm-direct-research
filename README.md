# Norm Direct

Norm Direct is an experimental LoRA variant. After an initial task-only phase, it uses the Frobenius-normalized adapter update in the forward pass and adds a penalty on the dominant singular value of that update. This repository includes the PyTorch method, the benchmark pipeline, and [recorded Llama 2-7B results on ARC and OpenBookQA](results/README.md). In these single-seed comparisons, Norm Direct scored higher than LoRA on both ARC subsets and lower on OpenBookQA.

For one adapter with $D=(\alpha/r)BA$, the active forward update is $D/\lVert D\rVert_F$. The `delta-w1` auxiliary term is $\widehat{\sigma}_1(D)^2/\lVert D\rVert_F^2$. The trainer averages that term across adapter modules and multiplies it by `spectral_lambda`. Power iteration retains its direction vectors between updates and estimates the numerator through the low-rank factors. The activation check waits until every selected adapter has a nonzero update above the configured threshold.

| Path | Purpose |
| --- | --- |
| `norm_direct/` | Forward and backward, Frobenius norms, activation, and spectral penalty. Imports PyTorch only. |
| `experiments/` | Model and dataset preparation, baseline adapters, training, evaluation, and the Modal worker. |
| `configs/` | Qwen ARC configurations for ranks 8 and 32, and matched Llama 2 OBQA configurations. |
| `checks/` | CPU numerical checks, run planning, and small Trainer integration checks. |
| `results/` | Recorded metrics and the protocol used to obtain them. |

## Check the method on CPU

From the repository root, use a Python environment with PyTorch:

```bash
python -m pip install -r requirements-core.txt
python -m checks.check_core
python -m checks.check_protocol
```

The numerical check compares low-rank outputs and gradients against dense PyTorch references. It also checks activation after a zero-update warmup and the reuse of power-iteration vectors. This does not download a model or dataset.

## Plan or run a benchmark

```bash
python launch.py --stage plan --config configs/obqa_r32_baselines.json
python launch.py --stage plan --config configs/obqa_r32_norm_direct.json
```

The OpenBookQA baseline plan lists LoRA, DoRA, and PoLAR. The Norm Direct plan lists four spectral lambda values. To execute a plan, install `requirements-modal.txt`, authenticate a Modal profile, and copy the chosen JSON to `configs/benchmark.local.json`. Set `runtime.expected_wandb_username`, `training.wandb_entity`, and `training.wandb_project` for your account. In Modal's `main` environment, create the Secret named by `runtime.secret_name` with `WANDB_API_KEY`. Add `HF_TOKEN` with model access when running the Llama 2 configurations. The configs describe one H100 per run, and the worker runs the plan sequentially.

```bash
python launch.py --stage checks --config configs/benchmark.local.json --profile MY_PROFILE
python launch.py --stage setup --config configs/benchmark.local.json --profile MY_PROFILE
python launch.py --stage train --config configs/benchmark.local.json --profile MY_PROFILE
python launch.py --stage status --config configs/benchmark.local.json --profile MY_PROFILE
```

Modal mounts the result Volume named in the JSON. Each experiment records resolved config, dataset IDs, source hashes, and results. Use a new `experiment` ID when changing a configuration or source code that has already been used to set up a run. The plain `train/task_loss` is comparable across methods; `train/total_loss` also includes the Norm Direct penalty.

The next ablation is to compare plain LoRA, Frobenius normalization alone, and normalization plus the spectral penalty under one protocol. The current results table does not include a normalization-only ablation.

## Upstream

The baseline integration uses the [PoLAR repository](https://github.com/kcc-lion/polar) at commit `7c9eeabe54cf94e2051632829019c86c4198b3df`, including its PEFT and lm-evaluation-harness forks. See [PoLAR: Polar-Decomposed Low-Rank Adapter Representation](https://arxiv.org/abs/2506.03133) for the baseline protocol. The Modal image fetches those dependencies from upstream.
