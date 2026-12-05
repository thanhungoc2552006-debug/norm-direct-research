"""CPU checks of the low-rank implementation against dense PyTorch references."""
from types import SimpleNamespace
from unittest.mock import patch

import torch

from norm_direct.controller import NormalizedController
from norm_direct.layer import NORMALIZED_METHODS, normalized_linear
from norm_direct.spectral import spectral_value


torch.set_num_threads(1)
torch.manual_seed(0)
for method in NORMALIZED_METHODS:
    direct = method == 'norm_direct'
    x, a, b = [torch.randn(shape, dtype=torch.float64, requires_grad=True)
               for shape in [(2, 3, 4), (2, 4), (5, 2)]]
    w = 4 * b @ a
    n = w / w.norm()
    expected = x @ (n if direct else n + (w - n).detach()).T
    actual = normalized_linear(x, a, b, 4, direct)
    torch.testing.assert_close(actual, expected)
    weight = torch.randn_like(actual)
    for obtained, reference in zip(torch.autograd.grad((actual * weight).sum(), (x, a, b)),
                                  torch.autograd.grad((expected * weight).sum(), (x, a, b))):
        torch.testing.assert_close(obtained, reference)

    u, v = [torch.randn(d, dtype=torch.float64) for d in (5, 4)]
    w = 4 * b @ a
    n = w / w.norm()
    expected = (u @ (n if direct else n + (w - n).detach()) @ v).square()
    actual = spectral_value(SimpleNamespace(A=a, B=b, gamma=4), u, v, method).square()
    torch.testing.assert_close(actual, expected)
    for obtained, reference in zip(torch.autograd.grad(actual, (a, b)), torch.autograd.grad(expected, (a, b))):
        torch.testing.assert_close(obtained, reference)

cfg = {'seed': 0, 'spectral_target': 'delta-w1', 'min_frobenius': 1e-6,
       'pi_initial': 15, 'pi_next': 1}
a = torch.tensor([[3., 0., 0.], [0., 1., 0.]], requires_grad=True)
b = torch.zeros(3, 2, requires_grad=True)
factor = SimpleNamespace(name='toy', A=a, B=b, gamma=4.)
with patch('norm_direct.controller.install_forward'):
    controller = NormalizedController(None, [factor], cfg, 'norm_direct')
assert controller.penalty(1, 4) is None
controller.after_step(False)
assert not controller.active
with torch.no_grad():
    b.copy_(torch.tensor([[2., 0.], [0., 1.], [0., 0.]]))
controller.after_step(True)
assert not controller.active
controller.after_step(False)
assert controller.active and controller.activation_updates == 2
update = factor.gamma * (b @ a)
exact = torch.linalg.svdvals(update)[0].square() / update.square().sum()
approx = controller.penalty(3, 4)
torch.testing.assert_close(approx, exact)
for actual, expected in zip(torch.autograd.grad(approx, (a, b)), torch.autograd.grad(exact, (a, b))):
    torch.testing.assert_close(actual, expected)
with patch('torch.randn', side_effect=AssertionError('Persistent PI should reuse vectors')):
    torch.testing.assert_close(controller.penalty(4, 4), exact.detach())

print('Dense forward/backward, spectral gradients, activation and persistent PI passed.')
