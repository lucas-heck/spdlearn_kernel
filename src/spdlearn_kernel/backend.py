from __future__ import annotations

from contextlib import contextmanager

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


def _require_spd_learn_hooks():
    import spd_learn.functional as sf

    if not hasattr(sf, "set_spectral_backend") or not hasattr(sf, "spectral_backend"):
        raise RuntimeError(
            "spdlearn_kernel requires SPD Learn with spectral backend hooks "
            "(the PyPI release of spd-learn does not yet expose spectral_backend; "
            "see README.md for installing the hook-enabled fork)."
        )
    return sf


def _backend(fused: bool, solver: str) -> _KernelBackend:
    if fused or solver not in ("auto", "cusolver"):
        raise ValueError("This backend uses cuSOLVER. Spectral fusion and Jacobi are archived.")
    return _KernelBackend()


def enable(fused: bool = False, solver: str = "cusolver") -> _KernelBackend:
    """Install the cuSOLVER backend for SPD Learn."""
    backend = _backend(fused, solver)
    _require_spd_learn_hooks().set_spectral_backend(backend)
    return backend


def disable() -> None:
    """Restore SPD Learn's default PyTorch backend."""
    _require_spd_learn_hooks().set_spectral_backend(None)


@contextmanager
def use_backend(fused: bool = False, solver: str = "cusolver"):
    """Use the cuSOLVER backend for the duration of this context."""
    backend = _backend(fused, solver)
    with _require_spd_learn_hooks().spectral_backend(backend) as active:
        yield active
