"""Differentiable Frobenius norm, activation checks and thin-QR audits."""
import math

import torch

def differentiable_frobenius(a, b, gamma):
    energy = ((b.T @ b) * (a @ a.T).T).sum()
    return gamma * energy.sqrt()

@torch.no_grad()
def core_spectrum(A, B, gamma):
    with torch.autocast(device_type=A.device.type, enabled=False):
        rb = torch.linalg.qr(B.double(), mode='reduced').R
        ra = torch.linalg.qr(A.double().T, mode='reduced').R
        singular = torch.linalg.svdvals(float(gamma) * (rb @ ra.T))
        if not torch.isfinite(singular).all().item():
            raise FloatingPointError('Nonfinite adapter spectrum')
        energy = singular.square().sum().item()
        top = singular.max().item()
        return math.sqrt(energy), top, energy/top**2 if top > 0 else None

@torch.no_grad()
def factor_norm(A, B, gamma):
    """FP64 small-Gram trace, with QR fallback for severe cancellation."""
    with torch.autocast(device_type=A.device.type, enabled=False):
        if not math.isfinite(gamma) or gamma <= 0:
            raise ValueError('Expected a positive finite LoRA scaling')
        a, b = A.double(), B.double()
        if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
            raise FloatingPointError('Nonfinite adapter factors')
        terms = (b.T @ b) * (a @ a.T).T
        energy = terms.sum().item() * gamma**2
        magnitude = terms.abs().sum().item() * gamma**2
        if not math.isfinite(energy) or not math.isfinite(magnitude):
            raise FloatingPointError('Nonfinite Gram Frobenius norm')
        if energy <= 64 * torch.finfo(torch.float64).eps * magnitude:
            return core_spectrum(A, B, gamma)[0]
        return math.sqrt(energy)

@torch.no_grad()
def factor_norms(A, B, S=None, gamma=1.):
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError('Expected positive finite adapter scaling')
    with torch.autocast(device_type=A.device.type, enabled=False):
        # Preserve float64 for references; use float32 for native AMP training.
        dtype = torch.float64 if A.dtype == torch.float64 else torch.float32
        a, b = A.to(dtype), B.to(dtype)
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise FloatingPointError('Nonfinite adapter factors')
        rb = torch.linalg.qr(b, mode='reduced').R
        ra = torch.linalg.qr(a.T, mode='reduced').R
        core = rb @ ra.T if S is None else rb @ S.to(dtype) @ ra.T
        singular = torch.linalg.svdvals(core) * gamma
        if not torch.isfinite(singular).all():
            raise FloatingPointError('Nonfinite adapter spectrum')
        spectral = singular.max().item()
        frobenius = torch.linalg.vector_norm(singular).item()
        return {'frobenius': frobenius, 'spectral': spectral,
                'stable_rank': (frobenius / spectral)**2 if spectral else None}
