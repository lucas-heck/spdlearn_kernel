"""Prebuilt cuSOLVER eigensolver for the SPD Learn spectral backend."""

import torch

from ._ops import add_op_namespace_prefix
from ._ops import ops as _ops

__all__ = ["eigh"]


@torch.library.register_fake(add_op_namespace_prefix("eigh"))
def _fake_eigh(X):
    # cuSOLVER writes column-major eigenvectors; empty batches keep that layout.
    batch, n, _ = X.shape
    return X.new_empty((batch, n)), X.new_empty(X.shape).mT


def eigh(X: torch.Tensor, UPLO: str = "L") -> tuple[torch.Tensor, torch.Tensor]:
    """Return eigenpairs of real symmetric matrices in ascending eigenvalue order.

    The prebuilt CUDA path supports float32/float64 and the lower triangle.
    PyTorch handles other inputs and calls that need autograd through the
    eigensolver itself. SPD Learn's spectral functions compute their own backward.
    """
    if (
        UPLO != "L"
        or not X.is_cuda
        or X.dtype not in (torch.float32, torch.float64)
        or X.ndim < 2
        or X.shape[-1] != X.shape[-2]
        or X.shape[-1] == 0
        or (torch.is_grad_enabled() and X.requires_grad)
        or torch.autograd.forward_ad.unpack_dual(X).tangent is not None
    ):
        return torch.linalg.eigh(X, UPLO=UPLO)

    n = X.shape[-1]
    values, vectors = _ops.eigh(X.reshape(-1, n, n))
    # Restore batch dimensions on the row-major view so eager and compiled
    # strides agree, including for singleton batches.
    return values.reshape(X.shape[:-1]), vectors.mT.reshape(X.shape).mT
