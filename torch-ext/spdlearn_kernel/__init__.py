"""Prebuilt CUDA cuSOLVER eigensolver and symmetric packing kernels for SPD Learn."""

import torch

from ._ops import add_op_namespace_prefix
from ._ops import ops as _ops
from ._packing import sym_to_upper, vec_to_sym

__all__ = ["eigh", "eigvalsh", "sym_to_upper", "vec_to_sym"]

_AUTOCAST_DTYPES = (torch.float16, torch.bfloat16)


def _is_supported(X: torch.Tensor, UPLO: str) -> bool:
    dtype_ok = X.dtype in (torch.float32, torch.float64) or (
        X.dtype in _AUTOCAST_DTYPES and torch.is_autocast_enabled("cuda")
    )
    return (
        UPLO == "L"
        and X.is_cuda
        and dtype_ok
        and X.ndim >= 2
        and X.shape[-1] == X.shape[-2]
        and X.shape[-1] >= 1
    )


@torch.library.register_fake(add_op_namespace_prefix("eigh"))
def _fake_eigh(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # cuSOLVER writes column-major eigenvectors; empty batches keep that layout.
    batch, n, _ = X.shape
    return X.new_empty((batch, n)), X.new_empty(X.shape).mT


@torch.library.register_fake(add_op_namespace_prefix("eigvalsh"))
def _fake_eigvalsh(X: torch.Tensor) -> torch.Tensor:
    batch, n, _ = X.shape
    return X.new_empty((batch, n))


def _eigh_setup(ctx, inputs, output) -> None:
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


torch.library.register_autograd(
    add_op_namespace_prefix("eigh"), _eigh_backward, setup_context=_eigh_setup
)
torch.library.register_autocast(add_op_namespace_prefix("eigh"), "cuda", torch.float32)
torch.library.register_autocast(add_op_namespace_prefix("eigvalsh"), "cuda", torch.float32)


def eigh(X: torch.Tensor, UPLO: str = "L") -> tuple[torch.Tensor, torch.Tensor]:
    """Return eigenpairs of real symmetric matrices in ascending eigenvalue order.

    The prebuilt CUDA path supports float32/float64 (and float16/bfloat16 under
    CUDA autocast, computed in float32) using the lower triangle. Other inputs
    and forward-mode AD fall back to PyTorch.
    """
    if not _is_supported(X, UPLO):
        return torch.linalg.eigh(X, UPLO=UPLO)
    if torch.autograd.forward_ad.unpack_dual(X).tangent is not None:
        return torch.linalg.eigh(X.float() if X.dtype in _AUTOCAST_DTYPES else X, UPLO=UPLO)

    n = X.shape[-1]
    values, vectors = _ops.eigh(X.reshape(-1, n, n))
    # Restore batch dimensions on the row-major view so eager and compiled
    # strides agree, including for singleton and empty batches.
    return values.reshape(X.shape[:-1]), vectors.mT.reshape(X.shape).mT


def eigvalsh(X: torch.Tensor, UPLO: str = "L") -> torch.Tensor:
    """Return ascending eigenvalues of real symmetric matrices.

    Uses ``CUSOLVER_EIG_MODE_NOVECTOR`` when autograd is not active for ``X``,
    falling back to eigenvector computation when gradients are required.
    """
    if not _is_supported(X, UPLO):
        return torch.linalg.eigvalsh(X, UPLO=UPLO)
    if torch.autograd.forward_ad.unpack_dual(X).tangent is not None:
        return torch.linalg.eigvalsh(X.float() if X.dtype in _AUTOCAST_DTYPES else X, UPLO=UPLO)

    n = X.shape[-1]
    if torch.is_grad_enabled() and X.requires_grad:
        # Backward for eigvalsh requires eigenvectors U: dL/dX = U diag(gS) U^T.
        return _ops.eigh(X.reshape(-1, n, n))[0].reshape(X.shape[:-1])
    return _ops.eigvalsh(X.reshape(-1, n, n)).reshape(X.shape[:-1])
