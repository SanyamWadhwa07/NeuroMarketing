"""
grl.py -- Gradient Reversal Layer for domain-adversarial training.

During the forward pass this is an identity function.
During backpropagation it reverses and scales the gradient by -lam,
forcing the encoder to produce subject-invariant representations.
"""

import torch
import torch.nn as nn
from torch.autograd import Function


class _GRL(Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    return _GRL.apply(x, lam)


class GradientReversalLayer(nn.Module):
    """Wrapper module so GRL can be used inside nn.Sequential if needed."""
    def __init__(self, lam: float = 1.0):
        super().__init__()
        self.lam = lam

    def forward(self, x):
        return grad_reverse(x, self.lam)
