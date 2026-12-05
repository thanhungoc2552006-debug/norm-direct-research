# Recorded Llama 2-7B benchmark results

The tables report historical runs from the original training workspace before the layout refactor. `test_acc_norm` measures accuracy after normalizing choice log-likelihoods by choice length.

## ARC with Llama 2-7B

Both protocols use rank 32, alpha 32, seed 0, and zero-shot evaluation on the official ARC test splits. The tables use the test scores from the original Modal Volume reports. The spectral target and lambda columns describe the Norm Direct penalty.

### Two-epoch protocol

Training uses microbatch 2 and 16 gradient accumulation steps.

| Method | Spectral target | Lambda | ARC-Challenge test acc_norm | ARC-Easy test acc_norm |
| --- | --- | ---: | ---: | ---: |
| LoRA | — | — | 57.08% | 83.38% |
| DoRA | — | — | 56.83% | 83.33% |
| PoLAR | — | — | 56.06% | 83.84% |
| Norm Direct | `delta-w1` | 0.01 | 58.19% | 83.42% |
| Norm Direct | `delta-w1` | 0.09 | 57.94% | 83.42% |
| Norm Direct | `b-normalized` | 0.09 | 57.94% | 83.42% |

### Five-epoch PoLAR Table 2 training protocol

Training uses microbatch 6 and 21 gradient accumulation steps. Scores are from our runs. An em dash in a test column indicates an unreported result.

| Method | Spectral target | Lambda | ARC-Challenge test acc_norm | ARC-Easy test acc_norm |
| --- | --- | ---: | ---: | ---: |
| LoRA | — | — | 57.00% | 82.32% |
| DoRA | — | — | 57.08% | 82.03% |
| PoLAR | — | — | 56.66% | 82.49% |
| Norm Direct | `delta-w1` | 0.01 | 58.11% | 82.49% |
| Norm Direct | `delta-w1` | 0.09 | 58.28% | 82.53% |
| Norm Direct | `delta-w1` | 0.12 | 58.19% | — |
| Norm Direct | `delta-w1` | 0.18 | 58.45% | — |
| Norm Direct | `delta-w1` | 0.25 | 58.45% | — |
| Norm Direct | `delta-w1` | 0.30 | 58.62% | 82.66% |
| Norm Direct | `delta-w1` | 0.50 | 58.45% | — |
| Norm Direct | `delta-w1` | 0.60 | 58.53% | — |
| Norm Direct | `b-normalized` | 0.09 | 57.94% | 82.41% |

Two ARC-Easy runs of `delta-w1` at lambda 0.09 returned the same test score and share one cell. The highest observed Norm Direct scores are at lambda 0.30 on both splits. These results cover a single seed and several lambda values.

## OpenBookQA with Llama 2-7B

All rows use rank 32, alpha 32, seed 0, five epochs, microbatch 6 with 21 accumulation steps, and zero-shot evaluation on the 500 labeled OpenBookQA test examples.

| Method | Spectral lambda | Test acc | Test acc_norm |
| --- | ---: | ---: | ---: |
| LoRA | — | 48.40% | 57.00% |
| DoRA | — | 48.60% | 58.20% |
| PoLAR | — | 47.60% | 56.40% |
| Norm Direct (`delta-w1`) | 0.01 | 49.20% | 55.40% |
| Norm Direct (`delta-w1`) | 0.05 | 49.20% | 54.80% |
| Norm Direct (`delta-w1`) | 0.09 | 48.40% | 54.80% |
| Norm Direct (`delta-w1`) | 0.30 | 48.60% | 54.20% |

The best recorded Norm Direct result in this OBQA comparison is 1.60 percentage points below LoRA. The baseline and Norm Direct configurations are available at [`configs/obqa_r32_baselines.json`](../configs/obqa_r32_baselines.json) and [`configs/obqa_r32_norm_direct.json`](../configs/obqa_r32_norm_direct.json). The latter combines independently completed historical runs into one sweep.
