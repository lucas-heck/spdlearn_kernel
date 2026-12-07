from __future__ import annotations

from contextlib import contextmanager
from types import ModuleType

from torch import Tensor

from .functional import _cusolver_supported, cusolver_eigh, cusolver_eigvalsh


class _KernelBackend:
    """Supply symmetric eigendecomposition to SPD Learn's spectral functions."""

    def eigh(self, X: Tensor, UPLO: str = "L"):
        if UPLO != "L" or not _cusolver_supported(X):
            return NotImplemented
        return cusolver_eigh(X)

    def eigvalsh(self, X: Tensor, UPLO: str = "L"):
        if UPLO != "L" or not _cusolver_supported(X):
            return NotImplemented
        return cusolver_eigvalsh(X)


class _PrebuiltBackend:
    """Expose only allowlisted spectral ops (`eigh`, optional `eigvalsh`) from a prebuilt kernel.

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

    Pass a prebuilt module loaded by `kernels.get_kernel` or
    `kernels.get_local_kernel` to use its `eigh` (and `eigvalsh`, when exported)
    instead of the JIT extension; no other attribute of that module is exposed to
    SPD Learn. Enter the context before running or capturing the model.
    """
    from spd_learn.functional import spectral_backend

    backend: _KernelBackend | _PrebuiltBackend = _backend(fused, solver)
    if hub_kernel is not None:
        backend = _PrebuiltBackend(hub_kernel)
    with spectral_backend(backend) as active:
        yield active
