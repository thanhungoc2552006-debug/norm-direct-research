# Norm Direct on eight commonsense reasoning tasks

**Llama 2 7B · rank 32 · α = 32 · seed 0 · 15 December 2026**

This snapshot covers 47 completed runs and 34,585 optimizer steps from the [Norm Direct W&B project](https://forge.coreweave.com/wandb/minhmit146-hanoi-university-of-science-and-technology/norm-direct). The report is self-contained. Access to W&B is only needed to inspect the original runs.

**[Download the offline report](./norm-direct-r32.zip?raw=true)** · **[View all eight figures as a PDF](./figures.pdf)** · **[Browse the vector figures](./figures/)**

Toàn bộ dashboard dùng tiếng Việt. Tải ZIP, giải nén và mở `comparison.html` trong trình duyệt. Giữ nguyên cấu trúc thư mục để các liên kết giữa các trang hoạt động.

## Main results

Norm Direct at λ = 0.1 averaged **73.61%**, 0.16 percentage points below our PoLAR run average of **73.78%**. Its final median stable rank exceeded PoLAR's on all eight tasks. Its primary score was higher on SIQA, ARC-E and ARC-C.

Scores are percentages. Bold indicates the highest observed score in each row. The eight-task mean gives each task equal weight and uses unrounded scores. **BoolQ at λ = 1 is missing**, so both its score and the corresponding mean are blank.

| Task | Split | Metric | LoRA | DoRA | PoLAR | ND 0.01 | ND 0.1 | ND 1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BoolQ | Validation | acc | 87.80 | **88.04** | 87.92 | 86.97 | 86.79 | |
| PIQA | Validation | acc_norm | 81.50 | 81.45 | **82.70** | 82.32 | 82.37 | 82.59 |
| SIQA | Validation | acc | 59.47 | 59.31 | 59.52 | 60.29 | **60.64** | 60.44 |
| HellaSwag | Validation | acc_norm | 82.36 | 82.22 | **83.33** | 82.52 | 82.76 | 82.08 |
| WinoGrande | Validation | acc | 74.35 | 74.27 | **82.00** | 80.43 | 80.58 | 81.53 |
| ARC-E | Test | acc_norm | 82.32 | 82.03 | 82.49 | 82.28† | 82.74 | **83.08**† |
| ARC-C | Test | acc_norm | 57.00 | 57.08 | 56.66 | 57.17† | **58.02** | 57.68† |
| OpenBookQA | Test | acc_norm | **58.00** | 57.60 | 55.60 | 54.80 | 55.00 | 54.20 |
| **Eight-task mean** | | | 72.85 | 72.75 | **73.78** | 73.35 | 73.61 | |

ND denotes Norm Direct at the indicated λ. † These four ARC runs enabled `norm_direct_raw_forward`. The λ = 0.1 configurations did not record that flag as enabled. The ARC comparison therefore varies both λ and the forward configuration. All runs use one seed.

![Norm Direct score differences by task against reproduced and published PoLAR](./figures/accuracy.svg)

The left panel compares against our PoLAR runs. The right panel uses the authors' rank-32 results from [PoLAR, Table 2](https://arxiv.org/pdf/2506.03133#page=8), where PoLAR averaged 73.71%. A positive difference favors Norm Direct.

The primary `acc_norm` scores use character length. [Appendix G.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/db79b6c50430a52fbab9d63efb8433ca-Paper-Conference.pdf#page=45) describes byte-length normalization. The dashboard shows `acc_norm_bytes` separately wherever available. Missing byte scores prevent an exact eight-task comparison under that convention.

## Explore the report

Extract the ZIP and open [comparison.html](./comparison.html) in a browser. The HTML pages run locally without a server, GPU or API key.

| File | What to inspect |
| --- | --- |
| [comparison.html](./comparison.html) | Task scores, paper comparisons, byte-normalized scores and training time by GPU |
| [training.html](./training.html) | Select a task, toggle methods, adjust smoothing and inspect per-step losses and module percentiles |
| [figures.html](./figures.html) | Eight figures with Vietnamese captions and SVG downloads |
| [figures.pdf](./figures.pdf) | Printable figures with English labels |

The figures cover [accuracy differences](./figures/accuracy.svg), [final module medians](./figures/norms.svg), [task loss](./figures/task-loss.svg), [total loss](./figures/total-loss.svg), [stable rank](./figures/stable-rank.svg), [spectral norm](./figures/spectral.svg), [Frobenius norm](./figures/frobenius.svg) and [runtime](./figures/runtime.svg).

### Measurement limits

- W&B recorded training losses and final evaluation scores. Validation and test losses were unavailable. DoRA had no norm or stable-rank logs.
- P10, median and P90 describe variation across adapter modules at a given step. Stable rank is computed per module before aggregation.
- Compare times **within a panel only**. Each panel matches the task, GPU, platform, microbatch, gradient accumulation and evaluation batch size. Training and evaluation are timed separately.
- PIQA baselines ran on A100 and Norm Direct ran on RTX PRO 6000. On BoolQ, W&B recorded RTX PRO 6000 for LoRA and DoRA and H100 for Norm Direct. BoolQ PoLAR's reported H100 run used a different platform and batch configuration, so its time is listed separately.
- Both ARC tasks used H100. SIQA and WinoGrande use the experimenter's RTX PRO 6000 attribution. OpenBookQA has training-environment metadata. HellaSwag uses the saved RTX PRO 6000 environment, which does not independently verify each resumed session.

## Data files

| File | Contents |
| --- | --- |
| [primary_percent.csv](./primary_percent.csv) | Primary scores on a 0–100 scale and complete eight-task means |
| [differences_pp.csv](./differences_pp.csv) | Differences in percentage points against reproduced and published results |
| [polar_table2.csv](./polar_table2.csv) | Published LoRA, DoRA and PoLAR results at ranks 4, 8, 16 and 32 |
| [runs_8tasks.csv](./runs_8tasks.csv) | Run IDs, W&B links, configuration, split sizes, scores on a 0–1 scale and recorded GPU evidence |
| [training_summary.csv](./training_summary.csv) | Final metrics, last-20-step loss averages, timings and GPU provenance |
| [training_steps.csv](./training_steps.csv) | Loss components, learning rates and module percentiles by optimizer step. Step 0 records initialization where available |

Use `wandb_id` to join the run-level and step-level tables. Empty metric fields indicate unavailable measurements. The ZIP contains the 18 report files and excludes model weights, checkpoints and raw W&B histories.
