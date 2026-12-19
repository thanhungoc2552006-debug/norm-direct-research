# Activation regularization for Norm Direct

Run the examples from the repository root. The loss and adapter operations only require PyTorch.

```bash
python -m pip install -r requirements-core.txt
python -m checks.check_activation
```

## Choose the activation to penalize

Let $D=(\alpha/r)BA$, $\rho=\lVert D\rVert_F$, and $f$ be the adapter input after dropout. Both variants use $D/\rho$ in the model forward pass after warmup and at inference.

| Variant | Activation $z$ for the loss | Gradient path |
| --- | --- | --- |
| `raw` | $Df$ | Through the original multiplication into the input and both factors |
| `normalized` | $Df/\rho$ | Also through the Frobenius norm in the denominator |

For $K$ adapters, $N$ sentences and valid token positions $V_i$, the loss is

$$
L_{\mathrm{act}}=\frac{1}{K}\sum_{k=1}^K\frac{1}{N}\sum_{i=1}^N
\frac{1}{|V_i|}\sum_{j\in V_i}\lVert z^k_{ij}\rVert_2.
$$

Use the attention mask for the full prompt and answer. Each sentence must have at least one valid token. The output tensor may have shape `[N, T, D_out]` or `[K, N, T, D_out]`. The mask has shape `[N, T]`.

## Try both variants on CPU

This example uses nonzero factors. With zero-initialized LoRA B, wait for warmup before calling `activation_outputs` because division by zero is undefined.

```python
import torch
from norm_direct.activation import activation_loss, ActivationLoss
from norm_direct.layer import activation_outputs

torch.manual_seed(0)
x = torch.randn(2, 3, 4, requires_grad=True)
a = torch.randn(2, 4, requires_grad=True)
b = torch.randn(5, 2, requires_grad=True)
mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
raw, normalized = activation_outputs(x, a, b, gamma=1.0)
losses = {name: activation_loss(z, mask)
          for name, z in [('raw', raw), ('normalized', normalized)]}
print({name: loss.item() for name, loss in losses.items()})

variant, lambda_act = 'raw', 0.5
task_loss = normalized[mask.bool()].square().mean()  # Example task
loss = task_loss + lambda_act * losses[variant]
loss.backward()
assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (x, a, b))
```

## Use the training integration

The [project trainer](../experiments/train_eval.py) uses the [PoLAR PEFT fork](../README.md#quick-start). For a single run with method `norm_direct`, set these fields in the training configuration before constructing the controller.

```python
cfg.update(activation_variant="normalized", activation_lambda=0.5,
           spectral_target="delta-w1", spectral_lambda=0.1)
```

Choose `"raw"` or `"normalized"`. Omit both activation fields for the original training path. After a successful optimizer update brings every $\lVert BA\rVert_F$ above `min_frobenius`, the next step uses

$$
L = L_{\mathrm{task}} + \lambda_{\mathrm{spec}}L_{\mathrm{spec}}
    + \lambda_{\mathrm{act}}L_{\mathrm{act}}.
$$

`train/activation_loss` records the unweighted value. `train/activation_penalty` records its contribution to the objective. The trainer already adds this contribution once.

For a custom training loop, reuse the controller's `activation` collector or construct `ActivationLoss(adapter_names, variant)` yourself.

1. Call `begin(attention_mask, active)` before each microbatch forward pass.
2. Call `record(name, inputs, raw, normalized)` once per adapter using the same dropout sample for both outputs. The controller's installed forward already does this. During warmup pass `active=False` and `normalized=None`.
3. Call `end()` after the forward pass. It returns `None` during warmup. Otherwise weight its loss by the microbatch sentence count divided by the actual sentence count in the optimizer step. Account for any automatic gradient scaling by the trainer.
4. Call `finish_step(expected_sentences)` once per optimizer step to retrieve detached per-adapter statistics and reset the collector.
