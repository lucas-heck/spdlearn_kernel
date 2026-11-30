"""Batched symmetric cuSOLVER eigendecomposition with device-side status."""

from __future__ import annotations

import torch
from torch import Tensor

from . import _ext


def _cusolver_supported(X: Tensor) -> bool:
    return (
        X.is_cuda
        and X.dtype in (torch.float32, torch.float64)
        and X.ndim >= 2
        and X.shape[-1] == X.shape[-2]
        and X.shape[-1] >= 1
    )


@torch.library.custom_op("spdlearn_kernel::eigh_op", mutates_args=())
def _eigh_op(X: Tensor) -> tuple[Tensor, Tensor]:
    n = X.shape[-1]
    S, U, _ = _ext.load().syev_batched(X.reshape(-1, n, n))
    return S.reshape(X.shape[:-1]), U.reshape(X.shape)


@_eigh_op.register_fake
def _(X: Tensor) -> tuple[Tensor, Tensor]:
    n = X.shape[-1]
    flat = X.reshape(-1, n, n)
    U = X.new_empty(flat.shape)
    if flat.shape[0] != 0:
        U = U.mT  # cuSOLVER writes column-major eigenvectors.
    return X.new_empty(X.shape[:-1]), U.reshape(X.shape)


def _eigh_setup(ctx, inputs, output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*output)


def _eigh_backward(ctx, gS, gU):
    S, U = ctx.saved_tensors
    inner = None
    if gU is not None:
        UhgU = U.mT @ gU
        skew = 0.5 * (UhgU - UhgU.mT)
        gaps = S.unsqueeze(-2) - S.unsqueeze(-1)
        repeated = gaps == 0
        inner = torch.where(repeated, 0.0, skew / gaps.masked_fill(repeated, 1.0))
    if gS is not None:
        if inner is None:
            return (U * gS.unsqueeze(-2)) @ U.mT
        inner = inner.clone()
        inner.diagonal(dim1=-2, dim2=-1).add_(gS)
    if inner is None:
        return torch.zeros_like(U)
    return U @ (inner @ U.mT)


_eigh_op.register_autograd(_eigh_backward, setup_context=_eigh_setup)


def cusolver_eigh(X: Tensor) -> tuple[Tensor, Tensor]:
    """Use batched cuSOLVER for real float32/float64 CUDA matrices with n >= 1."""
    if not _cusolver_supported(X):
        return torch.linalg.eigh(X)
    return _eigh_op(X)


def eigh(X: Tensor, *, solver: str = "auto") -> tuple[Tensor, Tensor]:
    """Return ascending eigenvalues and column eigenvectors using the lower triangle.

    The default falls back to PyTorch for inputs outside the cuSOLVER backend.
    """
    if solver not in ("auto", "cusolver"):
        raise ValueError("solver must be 'auto' or 'cusolver'")
    if solver == "cusolver" and not _cusolver_supported(X):
        raise ValueError("cuSOLVER requires square float32/float64 CUDA matrices with n >= 1")
    return cusolver_eigh(X)
