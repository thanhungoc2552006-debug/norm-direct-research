"""Activate normalized updates after a nonzero LoRA warmup."""
import torch

from .frobenius import factor_norm
from .activation import ActivationLoss
from .layer import install_forward
from .spectral import SpectralPenalty, spectral_value


class NormalizedController(SpectralPenalty):
    def __init__(self, model, factors, cfg, method):
        super().__init__(factors, cfg)
        self.method = method
        self.factor_target = cfg.get('spectral_target')
        if self.factor_target == 'delta-w1':
            self.factor_target = None
        if self.factor_target is not None:
            if method != 'norm_direct' or self.factor_target not in (
                    'a-raw', 'b-raw', 'a-normalized', 'b-normalized'):
                raise ValueError('Invalid spectral factor target for ' + method)
        self.activation_updates = None
        self.activation = None
        if 'activation_variant' in cfg:
            if method != 'norm_direct' or self.factor_target is not None:
                raise ValueError('Activation loss requires Norm Direct on delta-w1')
            self.activation = ActivationLoss([f.name for f in factors], cfg['activation_variant'])
        install_forward(model, factors, method, lambda: self.active, activation=self.activation)

    @property
    def active(self):
        return self.activation_updates is not None

    def after_step(self, skipped):
        if skipped:
            return {}
        self.successful += 1
        if not self.active and all(factor_norm(f.A, f.B, 1.) > self.cfg['min_frobenius']
                                   for f in self.factors):
            self.activation_updates = self.successful
        return {}

    def spectral(self, factor, u, v):
        return spectral_value(factor, u, v, self.method)

    def spectral_factor(self, factor):
        if self.factor_target is None:
            return None
        name, scale = self.factor_target.split('-')
        matrix = getattr(factor, name.upper()).float()
        if scale == 'normalized':
            matrix = matrix / torch.linalg.vector_norm(matrix)
        return matrix

    def exact_spectral(self, factor):
        exact = super().exact_spectral(factor)
        return exact / factor_norm(factor.A, factor.B, factor.gamma) if self.method == 'norm_direct' else exact

    def state_dict(self):
        return {**super().state_dict(), 'activation_updates': self.activation_updates,
                'method': self.method}
