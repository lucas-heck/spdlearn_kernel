"""Numerical guarantees for repeated, clustered, and extreme eigenvalue spectra."""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
import scipy.linalg
import torch
from spd_learn.functional.core import matrix_power, matrix_sqrt
from spd_learn.modules import ExpEig, LogEig

import spdlearn_kernel as K

CUDA = torch.cuda.is_available()
STRICT_GPU_CI = os.environ.get("SPDLEARN_KERNEL_STRICT_GPU_CI", "").lower() in ("1", "true", "yes")
needs_cuda = pytest.mark.skipif(not CUDA and not STRICT_GPU_CI, reason="needs CUDA")


def _require_cuda() -> None:
    if not CUDA:
        if STRICT_GPU_CI:
            pytest.fail("SPDLEARN_KERNEL_STRICT_GPU_CI=1 requires a CUDA device")
        pytest.skip("needs CUDA")


def _require_hooks():
    import spd_learn.functional as sf

    if not hasattr(sf, "spectral_backend"):
        if STRICT_GPU_CI:
            pytest.fail("SPDLEARN_KERNEL_STRICT_GPU_CI=1 requires spd_learn spectral_backend hooks")
        pytest.skip("requires spd_learn spectral_backend hooks")
    return sf


def _random_orthogonal(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    return Q


def _rotated_from_eigs(eigs: list[float], dtype: torch.dtype, seed: int = 0) -> torch.Tensor:
    Q = _random_orthogonal(len(eigs), seed=seed)
    lam = torch.tensor(eigs, dtype=torch.float64)
    X = (Q * lam.unsqueeze(-2)) @ Q.mT
    X = 0.5 * (X + X.mT)
    return X.to(device="cuda", dtype=dtype)


def _frechet_block_triangular(fn, X_np: np.ndarray, E_np: np.ndarray) -> np.ndarray:
    """Compute the exact Fréchet derivative Df(X)[E] via block-triangular matrix function.

    For analytic matrix functions f, f([[X, E], [0, X]]) has upper-right block Df(X)[E].
    This is completely independent of eigendecomposition gap formulas and finite differences.
    """
    n = X_np.shape[0]
    block = np.zeros((2 * n, 2 * n), dtype=np.float64)
    block[:n, :n] = X_np
    block[:n, n:] = E_np
    block[n:, n:] = X_np
    out = fn(block)
    return np.real(out[:n, n:])


def _sym_residual_tol(X: torch.Tensor, factor: float = 50.0) -> float:
    n = X.shape[-1]
    eps = torch.finfo(X.dtype).eps
    norm = float(torch.linalg.matrix_norm(X, ord="fro").max().item())
    return factor * n * eps * max(norm, 1.0)


def _assert_eigh_accurate(X: torch.Tensor, factor: float = 80.0):
    """Eigenvalues match PyTorch; U is orthonormal; U diag(S) U^T reconstructs X."""
    S, U = K.cusolver_eigh(X)
    assert torch.isfinite(S).all() and torch.isfinite(U).all()
    tol = _sym_residual_tol(X, factor=factor)
    assert (S - torch.linalg.eigvalsh(X)).abs().max().item() <= tol
    eye = torch.eye(X.shape[-1], device="cuda", dtype=X.dtype).expand_as(X)
    orth = torch.linalg.matrix_norm(U.mT @ U - eye, ord="fro").max().item()
    assert orth <= _sym_residual_tol(eye, factor=factor)
    recon = (U * S.unsqueeze(-2)) @ U.mT
    assert torch.linalg.matrix_norm(recon - X, ord="fro").max().item() <= tol
    return S, U


@needs_cuda
@pytest.mark.parametrize(
    "dtype,gap",
    [
        (torch.float32, 0.0),
        (torch.float32, 1e-6),
        (torch.float32, 1e-2),
        (torch.float64, 0.0),
        (torch.float64, 1e-12),
        (torch.float64, 1e-6),
        (torch.float64, 1e-2),
    ],
)
def test_repeated_and_clustered_spectra(dtype, gap):
    _require_cuda()
    # Two clusters: around 1.0 (size 3) and around 4.0 (size 2), plus isolated 9.0.
    eigs = [1.0, 1.0 + gap, 1.0 + 2.0 * gap, 4.0, 4.0 + gap, 9.0]
    if gap == 0.0:
        # Exactly repeated eigenvalues on an already-diagonal matrix.
        _assert_eigh_accurate(torch.diag(torch.tensor(eigs, device="cuda", dtype=dtype))[None])

    X = _rotated_from_eigs(eigs, dtype=dtype, seed=7).unsqueeze(0)
    _, U = _assert_eigh_accurate(X)
    _, U_ref = torch.linalg.eigh(X)
    # Invariant-subspace projectors P_c = U_c U_c^T must match for each isolated cluster.
    for sl in (slice(0, 3), slice(3, 5), slice(5, 6)):
        P = U[..., sl] @ U[..., sl].mT
        P_ref = U_ref[..., sl] @ U_ref[..., sl].mT
        proj_err = torch.linalg.matrix_norm(P - P_ref, ord="fro").max().item()
        assert proj_err <= 200.0 * len(eigs) * torch.finfo(dtype).eps


@needs_cuda
@pytest.mark.parametrize(
    "dtype,cond",
    [
        (torch.float32, 1e4),
        (torch.float64, 1e6),
        (torch.float64, 1e8),
    ],
)
def test_ill_conditioned_spd_spectrum(dtype, cond):
    _require_cuda()
    n = 16
    eigs_spd = torch.exp(torch.linspace(0.0, -math.log(cond), n, dtype=torch.float64)).tolist()
    S, _ = _assert_eigh_accurate(_rotated_from_eigs(eigs_spd, dtype=dtype, seed=13)[None], 100.0)
    smallest = S[..., 0]
    assert (smallest > 0).all()
    # The largest eigenvalue is 1, so rounding at that scale is amplified by cond
    # when expressed relative to the smallest eigenvalue.
    torch.testing.assert_close(
        smallest,
        torch.full_like(smallest, eigs_spd[-1]),
        rtol=20 * torch.finfo(dtype).eps * cond,
        atol=0,
    )


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_indefinite_and_large_spectra(dtype):
    _require_cuda()
    # Indefinite symmetric matrices (negative, zero, near-zero, and positive eigenvalues).
    eigs_indef = [-5.0, -5.0, -1e-5, 0.0, 0.0, 1e-5, 2.0, 2.0]
    _assert_eigh_accurate(_rotated_from_eigs(eigs_indef, dtype=dtype, seed=17)[None], 100.0)

    # Large magnitudes (well above 1, safely below sqrt(finfo.max)) stay finite and accurate.
    scale = 1e15 if dtype == torch.float32 else 1e100
    base = _rotated_from_eigs([1.0, 2.0, 3.0, 4.0], dtype=dtype, seed=3)
    _assert_eigh_accurate((base * scale)[None], 100.0)


@needs_cuda
def test_raw_eigh_backward_conventions_vs_loewner():
    """Verify raw eigh backward matches PyTorch on separated spectra and document exact-tie gap."""
    _require_cuda()
    _require_hooks()

    # 1. Separated & moderately clustered spectra: raw K.eigh backward matches torch.linalg.eigh.
    for gap in (1e-4, 1e-2, 0.5):
        X0 = _rotated_from_eigs([1.0, 1.0 + gap, 2.5, 4.0], dtype=torch.float64, seed=5)
        g = torch.Generator(device="cpu").manual_seed(11)
        W = torch.randn(4, 4, generator=g, dtype=torch.float64).cuda()
        W = 0.5 * (W + W.mT)

        x_pt = X0.clone().requires_grad_(True)
        Sp, Up = torch.linalg.eigh(x_pt)
        (((Up * Sp.log().unsqueeze(-2)) @ Up.mT) * W).sum().backward()

        x_k = X0.clone().requires_grad_(True)
        Sk, Uk = K.eigh(x_k)
        (((Uk * Sk.log().unsqueeze(-2)) @ Uk.mT) * W).sum().backward()
        torch.testing.assert_close(x_k.grad, x_pt.grad, rtol=1e-7, atol=1e-8)

    # 2. Exact repeated diagonal matrix A = c*I for f(A) = A^2:
    # Exact Fréchet derivative is Df(cI)[H] = 2*c*H, so grad w.r.t. symmetric W is 2*c*W.
    c = 2.5
    A0 = (c * torch.eye(4, dtype=torch.float64, device="cuda")).unsqueeze(0)
    g = torch.Generator(device="cpu").manual_seed(21)
    W = torch.randn(1, 4, 4, generator=g, dtype=torch.float64).cuda()
    W = 0.5 * (W + W.mT)
    expected_grad = 2.0 * c * W

    # Raw K.eigh backward zeroes off-diagonal gaps == 0 (finite, unlike torch.linalg.eigh's NaN),
    # so it only recovers the diagonal part of 2*c*W.
    a_raw = A0.clone().requires_grad_(True)
    S, U = K.eigh(a_raw)
    (((U * (S**2).unsqueeze(-2)) @ U.mT) * W).sum().backward()
    assert torch.isfinite(a_raw.grad).all()
    torch.testing.assert_close(
        a_raw.grad.diagonal(dim1=-2, dim2=-1),
        expected_grad.diagonal(dim1=-2, dim2=-1),
    )

    # Loewner path via spd_learn.functional.core.matrix_power recovers the FULL 2*c*W derivative!
    a_loewner = A0.clone().requires_grad_(True)
    with K.use_backend():
        Y = matrix_power.apply(a_loewner, 2.0)
        (Y * W).sum().backward()
    torch.testing.assert_close(a_loewner.grad, expected_grad, rtol=1e-10, atol=1e-10)


@needs_cuda
@pytest.mark.parametrize(
    "op_name,scipy_fn",
    [
        ("log", scipy.linalg.logm),
        ("exp", scipy.linalg.expm),
        ("sqrt", scipy.linalg.sqrtm),
    ],
)
@pytest.mark.parametrize("gap", [0.0, 1e-7])  # exactly repeated, and clustered
def test_loewner_frechet_derivative_oracle_repeated_and_clustered(op_name, scipy_fn, gap):
    """Compare Loewner spectral backward under K.use_backend() to SciPy block-triangular oracle."""
    _require_cuda()
    _require_hooks()

    eigs = [0.8, 0.8 + gap, 0.8 + 2.0 * gap, 2.5, 2.5 + gap, 4.2]
    X0 = _rotated_from_eigs(eigs, dtype=torch.float64, seed=31)

    gen = torch.Generator(device="cpu").manual_seed(41)
    W = torch.randn(6, 6, generator=gen, dtype=torch.float64)
    W = (0.5 * (W + W.mT)).cuda()
    E = torch.randn(6, 6, generator=gen, dtype=torch.float64)
    E = 0.5 * (E + E.mT)

    # Independent block-triangular Fréchet oracle in CPU fp64.
    X_np = X0.cpu().numpy()
    E_np = E.numpy()
    W_np = W.cpu().numpy()
    Df_E = _frechet_block_triangular(scipy_fn, X_np, E_np)
    oracle_dir_deriv = float(np.sum(W_np * Df_E))

    def apply_op(Z):
        if op_name == "log":
            return LogEig(upper=False, flatten=False).cuda()(Z)
        if op_name == "exp":
            return ExpEig().cuda()(Z)
        return matrix_sqrt.apply(Z)

    xk = X0.unsqueeze(0).clone().requires_grad_(True)
    with K.use_backend():
        Yk = apply_op(xk)
        (Yk.squeeze(0) * W).sum().backward()

    # Check independent Fréchet oracle. Just outside the Loewner near-equality threshold,
    # divided-difference cancellation scales as O(eps * |f| / gap).
    kernel_dir_deriv = float((xk.grad.squeeze(0).cpu() * E).sum().item())
    assert math.isfinite(kernel_dir_deriv)
    eps64 = torch.finfo(torch.float64).eps
    cancel_bound = (50.0 * eps64 / gap) if gap >= 1e-13 else 0.0
    fp64_tol = max(1e-6, cancel_bound) * (1.0 + abs(oracle_dir_deriv))
    assert abs(kernel_dir_deriv - oracle_dir_deriv) <= fp64_tol

    # Also verify fp32 remains finite and matches within fp32 precision on the same spectrum.
    xk32 = X0.float().unsqueeze(0).clone().requires_grad_(True)
    with K.use_backend():
        Yk32 = apply_op(xk32)
        (Yk32.squeeze(0) * W.float()).sum().backward()
    assert torch.isfinite(Yk32).all() and torch.isfinite(xk32.grad).all()
    kernel32_dir_deriv = float((xk32.grad.squeeze(0).double().cpu() * E).sum().item())
    assert abs(kernel32_dir_deriv - oracle_dir_deriv) <= 5e-3 * (1.0 + abs(oracle_dir_deriv))
