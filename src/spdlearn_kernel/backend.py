from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from types import ModuleType

from torch import Tensor

from . import _packing
from .functional import _cusolver_supported, cusolver_eigh, cusolver_eigvalsh


def _packing_dispatch(op, x: Tensor, preserve_norm: bool = True, upper: bool = True):
    # Decline unsupported inputs so SPD Learn runs its fallback without re-entering us.
    if not _packing.supported(x):
        return NotImplemented
    return op(x, preserve_norm=preserve_norm, upper=upper)


class _KernelBackend:
    """Supply CUDA spectral and packing kernels to SPD Learn."""

    def eigh(self, X: Tensor, UPLO: str = "L"):
        if UPLO != "L" or not _cusolver_supported(X):
            return NotImplemented
        return cusolver_eigh(X)

    def eigvalsh(self, X: Tensor, UPLO: str = "L"):
        if UPLO != "L" or not _cusolver_supported(X):
            return NotImplemented
        return cusolver_eigvalsh(X)

    def sym_to_upper(self, X: Tensor, preserve_norm: bool = True, upper: bool = True):
        return _packing_dispatch(_packing.sym_to_upper, X, preserve_norm, upper)

    def vec_to_sym(self, x_vec: Tensor, preserve_norm: bool = True, upper: bool = True):
        return _packing_dispatch(_packing.vec_to_sym, x_vec, preserve_norm, upper)


class _PrebuiltBackend:
    """Expose only allowlisted ops (`eigh`, optional `eigvalsh`/`sym_to_upper`/`vec_to_sym`).

    SPD Learn resolves every spectral op by attribute name on the active backend,
    so activating the loaded module directly would expose its whole namespace.
    """

    def __init__(self, kernel: ModuleType):
        eigh = getattr(kernel, "eigh", None)
        if not callable(eigh):
            raise ValueError("hub_kernel must export a callable eigh(X, UPLO=...)")
        # Store only allowlisted callables so no other attribute is dispatchable.
        self.eigh = eigh
        eigvalsh = getattr(kernel, "eigvalsh", None)
        if callable(eigvalsh):
            self.eigvalsh = eigvalsh
        for op_name in ("sym_to_upper", "vec_to_sym"):
            op = getattr(kernel, op_name, None)
            if callable(op):
                setattr(self, op_name, partial(_packing_dispatch, op))


def _backend(fused: bool, solver: str) -> _KernelBackend:
    if fused or solver not in ("auto", "cusolver"):
        raise ValueError("This backend uses cuSOLVER. Spectral fusion and Jacobi are archived.")
    return _KernelBackend()


def enable(fused: bool = False, solver: str = "cusolver") -> _KernelBackend:
    """Install the cuSOLVER backend for SPD Learn."""
    from spd_learn.functional import set_spectral_backend

    backend = _backend(fused, solver)
    set_spectral_backend(backend)
    return backend


def disable() -> None:
    """Restore SPD Learn's default PyTorch backend."""
    from spd_learn.functional import set_spectral_backend

    set_spectral_backend(None)


@contextmanager
def use_backend(
    fused: bool = False, solver: str = "cusolver", *, hub_kernel: ModuleType | None = None
):
    """Use the cuSOLVER backend for the duration of this context.

    Pass a module from `kernels.get_kernel` or `kernels.get_local_kernel` to use
    its `eigh` and any exported `eigvalsh`, `sym_to_upper` and `vec_to_sym` kernels.
    Enter the context before running or capturing the model.
    """
    from spd_learn.functional import spectral_backend

    backend: _KernelBackend | _PrebuiltBackend = _backend(fused, solver)
    if hub_kernel is not None:
        backend = _PrebuiltBackend(hub_kernel)
    with spectral_backend(backend) as active:
        yield active
