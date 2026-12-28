from __future__ import annotations

from contextlib import contextmanager
from types import ModuleType

from torch import Tensor

from ._hub import _PrebuiltBackend, load_hub_kernel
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


def _backend(
    fused: bool, solver: str, hub_kernel: bool | ModuleType | None
) -> _KernelBackend | _PrebuiltBackend:
    if fused or solver not in ("auto", "cusolver"):
        raise ValueError("This backend uses cuSOLVER. Spectral fusion and Jacobi are archived.")
    if hub_kernel is None or hub_kernel is False:
        return _KernelBackend()
    return _PrebuiltBackend(load_hub_kernel() if hub_kernel is True else hub_kernel)


def enable(
    fused: bool = False, solver: str = "cusolver", *, hub_kernel: bool | ModuleType | None = None
) -> _KernelBackend | _PrebuiltBackend:
    """Set the process default for SPD Learn and standalone eigensolvers.

    As in use_backend, True loads the pinned Hub kernel, a module selects a
    preloaded artifact, and False or None selects local compilation.
    """
    from spd_learn.functional import set_spectral_backend

    backend = _backend(fused, solver, hub_kernel)
    set_spectral_backend(backend)
    return backend


def disable() -> None:
    """Restore SPD Learn's default PyTorch backend."""
    from spd_learn.functional import set_spectral_backend

    set_spectral_backend(None)


@contextmanager
def use_backend(
    fused: bool = False, solver: str = "cusolver", *, hub_kernel: bool | ModuleType | None = None
):
    """Use the cuSOLVER backend for the duration of this context.

    Set hub_kernel=True to download and execute the pinned Hub kernel for
    SPD Learn and standalone eigh/eigvalsh. False or None selects local JIT.
    Alternatively, pass a prebuilt module loaded by `kernels.get_kernel` or
    `kernels.get_local_kernel` to use its `eigh` (and `eigvalsh`, when exported)
    instead of the JIT extension; no other attribute of that module is exposed to
    SPD Learn. Enter the context before running or capturing the model.
    """
    from spd_learn.functional import spectral_backend

    with spectral_backend(_backend(fused, solver, hub_kernel)) as active:
        yield active
