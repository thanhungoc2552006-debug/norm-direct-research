"""CPU reference tests for ND-AR. Run python -m checks.check_activation."""
import torch
from torch.nn import functional as F
from norm_direct.activation import activation_loss, ActivationLoss
from norm_direct.layer import activation_outputs, normalized_linear


def check():
    torch.manual_seed(0)
    x, a, b = [torch.randn(shape, dtype=torch.float64, requires_grad=True)
               for shape in ((5, 7, 4), (3, 4), (6, 3))]
    gamma = 1.75
    valid = torch.arange(7)[None] < torch.tensor([1, 5, 2, 7, 4])[:, None]
    dropout = F.dropout(torch.ones_like(x), p=.05)
    dropout[0] = 0
    dropout[1, 0] = 0
    inputs = x * dropout
    w = gamma * b @ a
    ref = inputs @ w.T
    raw, norm = activation_outputs(inputs, a, b, gamma)
    torch.testing.assert_close(raw, ref)
    torch.testing.assert_close(raw, w.norm() * norm)
    torch.testing.assert_close(norm, normalized_linear(inputs, a, b, gamma, True))
    variables = (x, a, b)

    def gradients(y):
        return torch.autograd.grad(y, variables, retain_graph=True)

    for variant, target in [('raw', ref), ('normalized', ref / w.norm())]:
        expected = torch.stack([t[m].norm(dim=-1).mean() for t, m in zip(target, valid)]).mean()
        torch.testing.assert_close(activation_loss(target, valid), expected)
        torch.testing.assert_close(activation_loss(F.pad(target, (0, 0, 0, 3), value=55),
                                                   F.pad(valid, (0, 3))), expected)
        torch.testing.assert_close(activation_loss(torch.stack([target, 2*target]), valid), 1.5*expected)
        collector = ActivationLoss(['one', 'two'], variant)
        total = 0
        for sl in [slice(0, 1), slice(1, 4), slice(4, 5)]:
            collector.begin(valid[sl], True)
            r, n = activation_outputs(inputs[sl], a, b, gamma)
            collector.record('one', inputs[sl], r, n)
            collector.record('two', inputs[sl], 2*r, n)
            total = total + collector.end() * (len(r)/len(x))
        scale = 1.5 if variant == 'raw' else 1.
        torch.testing.assert_close(total, expected*scale)
        for coeff in (0, .1, 1.):
            actual = gradients(norm.square().mean() + coeff*total)
            reference = gradients((ref/w.norm()).square().mean() + coeff*scale*expected)
            for ga, gr in zip(actual, reference):
                torch.testing.assert_close(ga, gr)
        stats = collector.finish_step(5)
        assert all(not v.requires_grad for v in stats.values())
        torch.testing.assert_close(stats['input_norm'][0], activation_loss(inputs, valid))
        gain = []
        for f, z, mask in zip(inputs, norm, valid):
            keep = mask & (f.norm(dim=-1) > 0)
            if keep.any():
                gain.append((z[keep].norm(dim=-1) / f[keep].norm(dim=-1)).mean())
        torch.testing.assert_close(stats['directional_gain'][0], torch.stack(gain).mean())
        collector.begin(valid, False)
        collector.record('one', inputs, raw, None)
        collector.record('two', inputs, raw, None)
        assert collector.end() is None
        assert set(collector.finish_step(5)) == {'input_norm', 'raw_output_norm'}
    print('ND-AR passed: dense reference, x/A/B gradients, masking, uneven batches, zero inputs.')


if __name__ == '__main__':
    check()
