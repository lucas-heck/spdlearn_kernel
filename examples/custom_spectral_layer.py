#!/usr/bin/env python
"""Building a custom spectral SPD layer with exact repeated-eigenvalue derivatives.

When differentiating a matrix function f(X) = U diag(phi(S)) U^T on symmetric matrices
that may have repeated or tightly clustered eigenvalues, use the Loewner matrix
(as in `spd_learn.functional.autograd.modeig_backward`) rather than raw `eigh` autograd.
Raw `eigh` autograd cannot recover off-diagonal Fréchet derivatives at exact ties.
"""

from __future__ import annotations

import torch
from spd_learn.functional.autograd import modeig_backward, modeig_forward

import spdlearn_kernel as kernel


class SoftplusEigFunction(torch.autograd.Function):
    """Smooth SPD eigenvalue activation f(lambda) = softplus(lambda - shift) + eps."""

    @staticmethod
    def forward(ctx, X: torch.Tensor, shift: float, eps: float) -> torch.Tensor:
        def fn(s: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.softplus(s - shift) + eps

        # modeig_forward automatically routes eigh through spdlearn_kernel when active.
        Y, s, U, s_mod = modeig_forward(X, fn)
        ctx.save_for_backward(s, U, s_mod)
        ctx.shift = shift
        return Y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        s, U, s_mod = ctx.saved_tensors
        shift = ctx.shift

        def dfn(lam: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(lam - shift)

        grad_X = modeig_backward(grad_output, s, U, s_mod, dfn)
        return grad_X, None, None


class SoftplusEig(torch.nn.Module):
    def __init__(self, shift: float = 0.0, eps: float = 1e-4) -> None:
        super().__init__()
        self.shift = shift
        self.eps = eps

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return SoftplusEigFunction.apply(X, self.shift, self.eps)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layer = SoftplusEig(shift=0.5, eps=1e-4).to(device)

    # Test on an exact repeated-eigenvalue matrix (2.0 * I): Loewner gives exact derivative
    # f'(2.0) * W across both diagonal AND off-diagonal entries.
    c = 2.0
    X = (c * torch.eye(6, device=device, dtype=torch.float64)).unsqueeze(0).requires_grad_(True)
    W = torch.randn(1, 6, 6, device=device, dtype=torch.float64)
    W = 0.5 * (W + W.mT)

    with kernel.use_backend():
        Y = layer(X)
        (Y * W).sum().backward()

    expected = torch.sigmoid(torch.tensor(c - 0.5, dtype=torch.float64, device=device)) * W
    err = (X.grad - expected).abs().max().item()
    print(f"Custom Loewner layer exact-repeat Fréchet error ({device}): {err:.2e}")
    assert err < 1e-12

    # Demonstrate torch.compile(fullgraph=True) with kernel.cusolver_eigh directly.
    if device == "cuda":
        compiled_eigh = torch.compile(kernel.cusolver_eigh, fullgraph=True)
        A = torch.randn(4, 8, 8, device="cuda")
        S_in = A @ A.mT + torch.eye(8, device="cuda")
        s, u = compiled_eigh(S_in)
        print(
            f"torch.compile(fullgraph=True) cusolver_eigh ok: "
            f"S={tuple(s.shape)}, U={tuple(u.shape)}"
        )


if __name__ == "__main__":
    main()
