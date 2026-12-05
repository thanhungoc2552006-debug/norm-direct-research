"""Spectral loss with persistent, factorized power iteration."""
import torch

from .frobenius import differentiable_frobenius, factor_norms

def spectral_value(factor, u, v, method):
    a, b = factor.A, factor.B
    sigma = factor.gamma * (u.detach() @ (b @ (a @ v.detach())))
    normalized = sigma / differentiable_frobenius(a, b, factor.gamma)
    return normalized if method == 'norm_direct' else normalized + (sigma - normalized).detach()

class SpectralPenalty:
    def __init__(self, factors, cfg):
        self.factors = factors
        self.cfg = cfg
        self.successful = 0
        self.vectors = {}
        self.rng = torch.Generator(device='cpu').manual_seed(cfg['seed'])
        self.last_audit = {}

    @property
    def active(self):
        raise NotImplementedError

    def spectral(self, factor, u, v):
        return factor.gamma * (u @ (factor.B.float() @ (factor.A.float() @ v)))

    def exact_spectral(self, factor):
        return factor_norms(factor.A, factor.B, gamma=factor.gamma)['spectral']

    def spectral_factor(self, factor):
        return None

    def penalty(self, step, last_step):
        if not self.active:
            return None
        terms = []
        audit = not self.vectors or step == last_step
        with torch.autocast(device_type=self.factors[0].A.device.type, enabled=False):
            for factor in self.factors:
                matrix = self.spectral_factor(factor)
                if matrix is None:
                    right, left = factor.A.float(), factor.B.float()
                else:
                    right, left = matrix, None
                with torch.no_grad():
                    cached = self.vectors.get(factor.name)
                    if cached is None:
                        v = torch.randn(right.shape[1], generator=self.rng).to(right.device)
                        iterations = self.cfg['pi_initial']
                    else:
                        _, v = cached
                        iterations = self.cfg['pi_next']
                    for _ in range(iterations):
                        u = right @ v
                        if left is not None:
                            u = left @ u
                        u = u / torch.linalg.vector_norm(u)
                        v = right.T @ (u if left is None else left.T @ u)
                        v = v / torch.linalg.vector_norm(v)
                    self.vectors[factor.name] = (u, v)
                sigma = self.spectral(factor, u, v) if matrix is None else u @ (matrix @ v)
                if not torch.isfinite(sigma.detach()).item():
                    raise FloatingPointError(f'PI failed for {factor.name}')
                terms.append(sigma.square())
                if audit:
                    exact = (self.exact_spectral(factor) if matrix is None
                             else torch.linalg.svdvals(matrix.detach())[0].item())
                    self.last_audit[factor.name] = (sigma.detach().item(), exact)
        return torch.stack(terms).mean()

    def state_dict(self):
        return {'successful': self.successful, 'rng': self.rng.get_state(),
                'vectors': {name: (u.cpu(), v.cpu()) for name, (u, v) in self.vectors.items()}}
