"""Per-sentence ND-AR objective and detached, adapter-wise step statistics."""
import torch


def _norm(x):
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    return torch.linalg.vector_norm(x, dim=-1, dtype=dtype)


def _sentences(values, valid):
    count = valid.sum(-1)
    return values.masked_fill(~valid, 0).sum(-1) / count.clamp_min(1)


def activation_loss(output, attention_mask):
    """Mean L2 norm over valid tokens, then sentences, then optional adapter axis.

    output is [N,T,D] or [K,N,T,D]. Each sentence must have a valid token.
    """
    if output.ndim not in (3, 4) or output.shape[-3:-1] != attention_mask.shape:
        raise ValueError('Incompatible activation and mask shapes')
    mask = attention_mask.bool()
    if not mask.any(-1).all():
        raise ValueError('Empty sentence')
    return _sentences(_norm(output), mask).mean(-1).mean()


class ActivationLoss:
    """One collector per model. Keep only scalar losses and detached sums between layers."""

    def __init__(self, names, variant):
        self.names = tuple(names)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError('Expected unique adapter names')
        if variant not in ('raw', 'normalized'):
            raise ValueError(variant)
        self.variant = variant
        self.collecting = False
        self.sums = None
        self.n = 0

    def begin(self, attention_mask, active):
        if self.collecting or (self.n and self.active != active):
            raise RuntimeError('Unexpected activation boundary')
        self.mask = attention_mask.bool()
        if self.mask.ndim != 2 or not self.mask.any(-1).all():
            raise ValueError('Expected nonempty sentences with a [batch, time] attention mask')
        self.active = active
        self.collecting = True
        self.rows = {}
        self.terms = []

    def record(self, name, inputs, raw, normalized):
        if (not self.collecting or name in self.rows or self.active != (normalized is not None)
                or inputs.shape[:-1] != self.mask.shape or raw.shape[:-1] != self.mask.shape):
            raise RuntimeError(f'Invalid activation for {name}')
        mask = self.mask
        f = _norm(inputs.detach())
        r = _norm(raw if self.active and self.variant == 'raw' else raw.detach())
        raw_mean = _sentences(r, mask)
        row = [_sentences(f, mask).sum(), raw_mean.detach().sum()]
        if self.active:
            z = _norm(normalized if self.variant == 'normalized' else normalized.detach())
            norm_mean = _sentences(z, mask)
            self.terms.append((raw_mean if self.variant == 'raw' else norm_mean).mean())
            valid = mask & (f > 0)
            gain = z.detach() / f.masked_fill(~valid, 1)
            row.extend([norm_mean.detach().sum(), _sentences(gain, valid).sum(),
                        valid.any(-1).sum()])
        self.rows[name] = torch.stack(row)

    def end(self):
        if not self.collecting or self.rows.keys() != set(self.names):
            raise RuntimeError('Expected one forward per adapter')
        self.collecting = False
        batch = torch.stack([self.rows[name] for name in self.names])
        self.sums = batch if self.sums is None else self.sums + batch
        self.n += len(self.mask)
        loss = torch.stack(self.terms).mean() if self.active else None
        self.rows.clear()
        self.terms.clear()
        self.mask = None
        return loss

    @torch.no_grad()
    def finish_step(self, expected_sentences):
        if self.collecting or not self.n or self.n != expected_sentences:
            raise RuntimeError(f'Accumulated {self.n} sentences, expected {expected_sentences}')
        values = self.sums.cpu()
        if not torch.isfinite(values).all():
            raise FloatingPointError('Nonfinite activation statistics')
        result = {'input_norm': values[:, 0] / self.n, 'raw_output_norm': values[:, 1] / self.n}
        if self.active:
            # Skip zero-input sentences independently for each adapter.
            result['normalized_output_norm'] = values[:, 2] / self.n
            result['directional_gain'] = values[:, 3] / values[:, 4]
        self.sums = None
        self.n = 0
        return result
