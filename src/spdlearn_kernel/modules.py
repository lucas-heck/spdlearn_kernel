from __future__ import annotations

import threading

import torch
from torch import Tensor, nn
from torch.nn.utils.parametrizations import _OrthMaps, _Orthogonal

_LINALG_PREF_LOCK = threading.Lock()


def _is_stream_capturing(device: torch.device) -> bool:
    if device.type != "cuda" or torch.compiler.is_compiling():
        return False
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


class _SyncFreeCayley(_Orthogonal):
    """PyTorch's Cayley orthogonal parametrization without host synchronization.

    ``torch.linalg.solve`` checks the LU info on the host. ``I - A/2`` is always
    invertible for skew-Hermitian ``A`` (its singular values are >= 1), so the
    check can never fire for finite weights; ``solve_ex`` gives bit-identical
    results for both real and complex tensors and enables CUDA graph capture.

    When ``force_cusolver_lu=True`` (or during CUDA stream capture) and outside
    ``torch.compile`` tracing, PyTorch's process-global ``preferred_linalg_library``
    is temporarily switched to ``"cusolver"`` around ``solve_ex`` under a module
    lock so concurrent Cayley calls cannot clobber each other's saved preference.
    Unrelated PyTorch linalg calls in other threads can still observe the process-
    wide setting while a Cayley solve is in flight; for multi-threaded workloads
    that want cuSOLVER uniformly without toggling, set
    ``torch.backends.cuda.preferred_linalg_library("cusolver")`` once at startup.
    Under ``torch.compile``, ``force_cusolver_lu`` is skipped during tracing to
    avoid Dynamo graph breaks (set ``preferred_linalg_library("cusolver")`` before
    compiling if cuSOLVER LU is required for compiled batched Cayley layers).
    """

    force_cusolver_lu: bool = False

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
        use_cusolver_lu = (
            X.is_cuda
            and not torch.compiler.is_compiling()
            and (getattr(self, "force_cusolver_lu", False) or _is_stream_capturing(X.device))
        )
        if use_cusolver_lu:
            # PyTorch's heuristic routes some batched LU sizes (e.g. 48 x 36x36 in
            # GraphCSPNet) to MAGMA, which syncs and invalidates CUDA stream capture.
            with _LINALG_PREF_LOCK:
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


def sync_free_cayley(model: nn.Module, *, force_cusolver_lu: bool = False) -> nn.Module:
    """Switch every Cayley orthogonal parametrization in ``model`` to ``solve_ex``.

    Parameters
    ----------
    model : nn.Module
        Module to patch in place.
    force_cusolver_lu : bool, default=False
        If True, force cuSOLVER LU during eager execution as well as CUDA graph
        capture (skipped during ``torch.compile`` tracing to prevent graph breaks).
        This avoids MAGMA fallback on batched Cayley layers such as ``GraphCSPNet``
        and keeps eager and graph numerics identical.
    """
    for m in model.modules():
        if type(m) in (_Orthogonal, _SyncFreeCayley) and m.orthogonal_map == _OrthMaps.cayley:
            m.__class__ = _SyncFreeCayley
            setattr(m, "force_cusolver_lu", force_cusolver_lu)
    return model


def patch_model(
    model: nn.Module,
    fuse: bool = False,
    sync_free: bool = True,
    *,
    force_cusolver_lu: bool = False,
) -> nn.Module:
    """Patch Cayley parametrizations in place and return the model."""
    if fuse:
        raise ValueError("Spectral fusion is available in the archived implementation")
    return sync_free_cayley(model, force_cusolver_lu=force_cusolver_lu) if sync_free else model
