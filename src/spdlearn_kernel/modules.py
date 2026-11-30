from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.utils.parametrizations import _OrthMaps, _Orthogonal


class _SyncFreeCayley(_Orthogonal):
    """PyTorch's Cayley orthogonal parametrization without host synchronization.

    ``torch.linalg.solve`` checks the LU info on the host. ``I - A/2`` is always
    invertible for skew-Hermitian ``A`` (its singular values are >= 1), so the
    check can never fire for finite weights; ``solve_ex`` gives bit-identical
    results for both real and complex tensors and enables CUDA graph capture.
    """

    def forward(self, X: Tensor) -> Tensor:
        if self.orthogonal_map != _OrthMaps.cayley:
            return super().forward(X)
        n, k = X.size(-2), X.size(-1)
        transposed = n < k
        if transposed:
            X = X.mT
            n, k = k, n
        X = X.tril()
        if n != k:
            X = torch.cat([X, X.new_zeros(n, n - k).expand(*X.shape[:-2], -1, -1)], dim=-1)
        A = X - X.mH
        Id = torch.eye(n, dtype=A.dtype, device=A.device)
        lhs = torch.add(Id, A, alpha=-0.5)
        rhs = torch.add(Id, A, alpha=0.5)
        if (
            X.is_cuda
            and not torch.compiler.is_compiling()
            and torch.cuda.is_current_stream_capturing()
        ):
            # PyTorch's heuristic routes some batched LU sizes (e.g. 48 x 36x36 in
            # GraphCSPNet) to MAGMA, which syncs and invalidates CUDA stream capture.
            prev = torch.backends.cuda.preferred_linalg_library()
            torch.backends.cuda.preferred_linalg_library("cusolver")
            try:
                Q, _ = torch.linalg.solve_ex(lhs, rhs)
            finally:
                torch.backends.cuda.preferred_linalg_library(prev)
        else:
            Q, _ = torch.linalg.solve_ex(lhs, rhs)
        if n != k:
            Q = Q[..., :k]
        if hasattr(self, "base"):
            Q = self.base @ Q
        if transposed:
            Q = Q.mT
        return Q


def sync_free_cayley(model: nn.Module) -> nn.Module:
    """Switch every Cayley orthogonal parametrization in ``model`` to ``solve_ex``."""
    for m in model.modules():
        if type(m) is _Orthogonal and m.orthogonal_map == _OrthMaps.cayley:
            m.__class__ = _SyncFreeCayley
    return model


def patch_model(model: nn.Module, fuse: bool = False, sync_free: bool = True) -> nn.Module:
    """Patch Cayley parametrizations in place and return the model."""
    if fuse:
        raise ValueError("Spectral fusion is available in the archived implementation")
    return sync_free_cayley(model) if sync_free else model
