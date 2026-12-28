"""Batched symmetric cuSOLVER eigendecomposition with device-side status."""

from __future__ import annotations

import torch
from torch import Tensor

from . import _ext
from ._hub import active_prebuilt_backend

_AUTOCAST_DTYPES = (torch.float16, torch.bfloat16)


def _cusolver_supported(X: Tensor) -> bool:
    # float16/bfloat16 are accepted only under CUDA autocast, where the ops below are
    # registered to run in float32 (PyTorch has no half-precision eigh kernel).
    dtype_ok = X.dtype in (torch.float32, torch.float64) or (
        X.dtype in _AUTOCAST_DTYPES and torch.is_autocast_enabled("cuda")
    )
    return (
        X.is_cuda and dtype_ok and X.ndim >= 2 and X.shape[-1] == X.shape[-2] and X.shape[-1] >= 1
    )


@torch.library.custom_op("spdlearn_kernel::eigh_op", mutates_args=())
def _eigh_op(X: Tensor) -> tuple[Tensor, Tensor]:
    n = X.shape[-1]
    S, U, _ = _ext.load().syev_batched(X.reshape(-1, n, n))
    # Restore batch dimensions on the row-major view so eager and compiled
    # strides stay column-major across all batch ranks, including empty batches.
    return S.reshape(X.shape[:-1]), U.mT.reshape(X.shape).mT


@_eigh_op.register_fake
def _(X: Tensor) -> tuple[Tensor, Tensor]:
    # cuSOLVER writes column-major eigenvectors; empty batches keep that layout.
    return X.new_empty(X.shape[:-1]), X.new_empty(X.shape).mT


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
        inner.diagonal(dim1=-2, dim2=-1).add_(gS)
    if inner is None:
        return torch.zeros_like(U)
    return U @ (inner @ U.mT)


_eigh_op.register_autograd(_eigh_backward, setup_context=_eigh_setup)


@torch.library.custom_op("spdlearn_kernel::eigvalsh_op", mutates_args=())
def _eigvalsh_op(X: Tensor) -> Tensor:
    n = X.shape[-1]
    S, _ = _ext.load().syev_batched_eigvalsh(X.reshape(-1, n, n))
    return S.reshape(X.shape[:-1])


@_eigvalsh_op.register_fake
def _(X: Tensor) -> Tensor:
    return X.new_empty(X.shape[:-1])


# Under torch.autocast("cuda"), cast reduced-precision inputs to float32 (outputs and
# gradients stay float32), mirroring autocast's float32 op list.
torch.library.register_autocast("spdlearn_kernel::eigh_op", "cuda", torch.float32)
torch.library.register_autocast("spdlearn_kernel::eigvalsh_op", "cuda", torch.float32)


def cusolver_eigh(X: Tensor) -> tuple[Tensor, Tensor]:
    """Use batched cuSOLVER for real float32/float64 CUDA matrices with n >= 1."""
    if not _cusolver_supported(X):
        return torch.linalg.eigh(X)
    if torch.autograd.forward_ad.unpack_dual(X).tangent is not None:
        return torch.linalg.eigh(X.float() if X.dtype in _AUTOCAST_DTYPES else X)
    return _eigh_op(X)


def cusolver_eigvalsh(X: Tensor) -> Tensor:
    """Use batched cuSOLVER eigenvalues-only when gradients are not required."""
    if not _cusolver_supported(X):
        return torch.linalg.eigvalsh(X)
    # Forward AD is independent of no_grad() and requires_grad. Native linalg
    # propagates the tangent, including under torch.func.jvp.
    if torch.autograd.forward_ad.unpack_dual(X).tangent is not None:
        return torch.linalg.eigvalsh(X.float() if X.dtype in _AUTOCAST_DTYPES else X)
    if torch.is_grad_enabled() and X.requires_grad:
        # Backward for eigvalsh requires eigenvectors U: dL/dX = U diag(gS) U^T.
        return _eigh_op(X)[0]
    return _eigvalsh_op(X)


def _validate_solver(X: Tensor, solver: str) -> None:
    if solver not in ("auto", "cusolver"):
        raise ValueError("solver must be 'auto' or 'cusolver'")
    if solver == "cusolver" and not _cusolver_supported(X):
        raise ValueError("cuSOLVER requires square float32/float64 CUDA matrices with n >= 1")


def eigh(X: Tensor, *, solver: str = "auto") -> tuple[Tensor, Tensor]:
    """Return ascending eigenvalues and column eigenvectors using the lower triangle.

    If a prebuilt backend declines the input, "auto" falls back to PyTorch
    and "cusolver" raises ValueError.
    """
    _validate_solver(X, solver)
    backend = active_prebuilt_backend()
    if backend is None:
        return cusolver_eigh(X)
    result = backend.eigh(X, UPLO="L")
    if result is not NotImplemented:
        return result
    if solver == "cusolver":
        raise ValueError("The prebuilt cuSOLVER backend declined eigh for this input")
    return torch.linalg.eigh(X)


def eigvalsh(X: Tensor, *, solver: str = "auto") -> Tensor:
    """Return ascending eigenvalues using the lower triangle.

    Uses ``CUSOLVER_EIG_MODE_NOVECTOR`` when autograd is not active for ``X``,
    falling back to eigenvector computation when gradients are required.
    If the prebuilt backend declines both operations, "auto" uses PyTorch
    and "cusolver" raises ValueError.
    """
    _validate_solver(X, solver)
    backend = active_prebuilt_backend()
    if backend is None:
        return cusolver_eigvalsh(X)
    op = getattr(backend, "eigvalsh", None)
    if op is not None:
        result = op(X, UPLO="L")
        if result is not NotImplemented:
            return result

    # Older artifacts can still supply eigenvalues without invoking local JIT.
    result = backend.eigh(X, UPLO="L")
    if result is not NotImplemented:
        return result[0]
    if solver == "cusolver":
        raise ValueError("The prebuilt cuSOLVER backend declined eigvalsh for this input")
    return torch.linalg.eigvalsh(X)
