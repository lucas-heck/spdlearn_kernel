import copy
import math
import os
import subprocess
import sys
from unittest.mock import patch

import pytest
import spd_learn.functional as sf
import torch
from spd_learn.modules import LogEig

import spdlearn_kernel as K
from spdlearn_kernel import _ext
from spdlearn_kernel.backend import _KernelBackend

CUDA = torch.cuda.is_available()
STRICT_GPU_CI = os.environ.get("SPDLEARN_KERNEL_STRICT_GPU_CI", "").lower() in ("1", "true", "yes")
REQUIRE_MULTI_GPU = os.environ.get("SPDLEARN_KERNEL_REQUIRE_MULTI_GPU", "").lower() in (
    "1",
    "true",
    "yes",
)

needs_cuda = pytest.mark.skipif(not CUDA and not STRICT_GPU_CI, reason="needs CUDA")


def _require_cuda_available() -> None:
    if not CUDA:
        if STRICT_GPU_CI:
            pytest.fail("SPDLEARN_KERNEL_STRICT_GPU_CI=1 requires a CUDA device")
        pytest.skip("needs CUDA")


def random_spd(batch, n, dtype=torch.float64, device="cuda", cond=1e3, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(*batch, n, n, generator=g, dtype=torch.float64))
    logs = torch.rand(*batch, n, generator=g, dtype=torch.float64) * math.log(cond)
    s = torch.exp(logs - logs.amax(-1, keepdim=True))
    X = (Q * s.unsqueeze(-2)) @ Q.mT
    return (0.5 * (X + X.mT)).to(device=device, dtype=dtype)


def _grad(fn, X, gseed=1):
    X = X.clone().requires_grad_(True)
    Y = fn(X)
    g = torch.Generator(device="cpu").manual_seed(gseed)
    W = torch.randn(Y.shape, generator=g, dtype=Y.dtype).to(Y.device)
    (Y * W).sum().backward()
    return Y.detach(), X.grad


def _capture_graph(fn, warmup=3, device=None):
    ctx = torch.cuda.device(device) if device is not None else torch.cuda.device(0)
    with ctx:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(warmup):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            fn()
        torch.cuda.current_stream().wait_stream(side)
        return graph


def test_runtime_info_cpu_safe():
    info = K.runtime_info(load_extension=False)
    assert "torch_version" in info
    assert "torch_cuda" in info
    assert isinstance(info["cuda_available"], bool)


def test_nvcc_version_uses_extension_compiler(tmp_path, monkeypatch):
    from torch.utils import cpp_extension

    def compiler(directory, version):
        directory.mkdir(parents=True)
        executable = directory / "nvcc"
        executable.write_text(f"#!/bin/sh\necho 'release {version}, V{version}.1'\n")
        executable.chmod(0o755)
        return executable

    path_nvcc = compiler(tmp_path / "path", "12.6")
    toolkit = tmp_path / "cuda home"
    compiler(toolkit / "bin", "13.1")
    monkeypatch.setenv("PATH", str(path_nvcc.parent))
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", str(toolkit))
    monkeypatch.delenv("PYTORCH_NVCC", raising=False)
    assert _ext._detect_nvcc_version() == "13.1.1"
    monkeypatch.setenv("PYTORCH_NVCC", str(path_nvcc))
    assert _ext._detect_nvcc_version() == "12.6.1"


@needs_cuda
def test_runtime_info_cusolver_version_and_workspace_query():
    _require_cuda_available()
    info = K.runtime_info(load_extension=True)
    assert info["cusolver_version"] is not None
    ext = _ext.load()
    ver = tuple(ext.cusolver_version())
    assert ver >= _ext.MIN_CUSOLVER_VERSION

    for dtype in (torch.float32, torch.float64):
        dev_vec, host_vec = ext.workspace_query(16, 22, dtype, True)
        dev_novec, host_novec = ext.workspace_query(16, 22, dtype, False)
        assert dev_vec > 0 and dev_novec >= 0
        assert host_vec >= 0 and host_novec >= 0
    assert ext.workspace_query(0, 8, torch.float32, True) == (0, 0)
    assert ext.workspace_query(4, 0, torch.float32, False) == (0, 0)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(16, 12, 12), (4, 3, 72, 72), (0, 8, 8)])
def test_cusolver_eigh_sync_free_and_capturable(dtype, shape):
    _require_cuda_available()
    X = (
        random_spd(shape[:-1], shape[-1], dtype=dtype)
        if shape[0]
        else torch.empty(shape, device="cuda", dtype=dtype)
    )
    if shape[0]:
        r, c = torch.triu_indices(shape[-1], shape[-1], 1, device="cuda")
        X = X.clone()
        X[..., r, c] = 77.0
    S_ref = torch.linalg.eigvalsh(X)
    lower = X.tril() + X.tril(-1).mT
    S, U = K.cusolver_eigh(X)
    tol = {"rtol": 1e-4, "atol": 1e-4} if dtype == torch.float32 else {}
    torch.testing.assert_close(S, S_ref, **tol)
    torch.testing.assert_close((U * S.unsqueeze(-2)) @ U.mT, lower, **tol)
    if not shape[0]:
        return

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        K.cusolver_eigh(X)
        Xg = X.clone().requires_grad_(True)
        K.eigh(Xg)[0].sum().backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")

    buf = X.clone()
    out = []

    def body():
        out[:] = list(K.cusolver_eigh(buf))

    g = _capture_graph(body)
    X2 = random_spd(shape[:-1], shape[-1], dtype=dtype, seed=9)
    buf.copy_(X2)
    g.replay()
    torch.cuda.synchronize()
    S2, U2 = out
    torch.testing.assert_close(S2, torch.linalg.eigvalsh(X2), **tol)
    torch.testing.assert_close((U2 * S2.unsqueeze(-2)) @ U2.mT, X2, **tol)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_eigvalsh_novector_and_autograd(dtype):
    _require_cuda_available()
    X = random_spd((12,), 16, dtype=dtype)
    Xg = X.clone().requires_grad_(True)
    S_ref = torch.linalg.eigvalsh(X)

    ext = _ext.load()
    with (
        patch.object(ext, "syev_batched", wraps=ext.syev_batched) as vector,
        patch.object(ext, "syev_batched_eigvalsh", wraps=ext.syev_batched_eigvalsh) as novector,
    ):
        S_novec = K.eigvalsh(X)
        novector.assert_called_once()
        with torch.no_grad():
            S_nograd = K.eigvalsh(Xg)
        assert novector.call_count == 2
        vector.assert_not_called()

        K.eigvalsh(Xg).sin().sum().backward()
        vector.assert_called_once()
        assert novector.call_count == 2

    torch.testing.assert_close(S_novec, S_ref)
    torch.testing.assert_close(S_nograd, S_ref)

    # Exercise sync checks, capture, and compile with the original bindings.
    with torch.no_grad():
        assert torch.allclose(_KernelBackend().eigvalsh(X), S_ref)

        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            K.eigvalsh(X)
        finally:
            torch.cuda.set_sync_debug_mode("default")

        buf = X.clone()
        out = []
        g = _capture_graph(lambda: out.__setitem__(slice(None), [K.eigvalsh(buf)]))
        X2 = random_spd((12,), 16, dtype=dtype, seed=5)
        buf.copy_(X2)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out[0], torch.linalg.eigvalsh(X2))

    Xref = X.clone().requires_grad_(True)
    torch.linalg.eigvalsh(Xref).sin().sum().backward()
    torch.testing.assert_close(Xg.grad, Xref.grad)

    # Fullgraph compile for inference eigvalsh.
    compiled = torch.compile(K.cusolver_eigvalsh, fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(X), S_ref)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float64, torch.float16])
def test_forward_ad_eigenvalues(dtype):
    _require_cuda_available()
    X = torch.diag(torch.tensor([1.0, 3.0], device="cuda", dtype=dtype))
    direction = torch.eye(2, device=X.device, dtype=dtype)
    with torch.no_grad(), torch.autocast("cuda", enabled=dtype == torch.float16):
        for solve in (K.eigvalsh, lambda a: K.eigh(a)[0]):
            values, tangent = torch.func.jvp(solve, (X,), (direction,))
            expected = X.diagonal().float() if dtype == torch.float16 else X.diagonal()
            torch.testing.assert_close(values, expected)
            torch.testing.assert_close(tangent, torch.ones_like(expected))


@needs_cuda
@pytest.mark.parametrize("n", [1, 7])
def test_cusolver_eigh_keeps_input_storage_private(n):
    _require_cuda_available()
    X = random_spd((3,), n).mT
    before = X.clone()
    s, U = K.cusolver_eigh(X)
    assert torch.equal(X, before)
    assert U.untyped_storage().data_ptr() != X.untyped_storage().data_ptr()
    torch.testing.assert_close((U * s.unsqueeze(-2)) @ U.mT, before)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [2, 8, 72])
def test_nonfinite_lower_triangle_masked_upper_ignored(dtype, n):
    """NaN/inf in the lower triangle -> NaN eigenpairs on device; upper triangle ignored."""
    _require_cuda_available()
    bad = [float("nan"), float("inf"), float("-inf")]
    # Transposed (non-contiguous) input; slot 0 clean, 1-3 bad upper, 4-6 bad lower.
    X = random_spd((1 + 2 * len(bad),), n, dtype=dtype).mT
    # Reference at the same batch size (cuSOLVER's algorithm may depend on it).
    s_ref, U_ref = K.cusolver_eigh(X)
    for i, v in enumerate(bad):
        X[1 + i, 0, 1] = v
        X[1 + len(bad) + i, 1, 0] = v

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        s, U = K.cusolver_eigh(X)
        with torch.no_grad():
            s_nv = K.eigvalsh(X)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    keep = slice(0, 1 + len(bad))
    masked = slice(1 + len(bad), None)
    torch.testing.assert_close(s[keep], s_ref[keep], rtol=0, atol=0)
    torch.testing.assert_close(U[keep], U_ref[keep], rtol=0, atol=0)
    assert torch.isnan(s[masked]).all() and torch.isnan(U[masked]).all()
    tol = 1e-4 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(s_nv[keep], s_ref[keep], rtol=tol, atol=tol)
    assert torch.isnan(s_nv[masked]).all()


@needs_cuda
def test_eigh_autograd_gradcheck_and_degenerate_spectrum():
    _require_cuda_available()
    X = random_spd((3,), 6, dtype=torch.float64)

    def f(Z):
        Z = 0.5 * (Z + Z.mT)
        S, U = K.eigh(Z)
        return (U * S.sin().unsqueeze(-2)) @ U.mT

    assert torch.autograd.gradcheck(f, (X.clone().requires_grad_(True),), eps=1e-6, atol=1e-6)

    eye = torch.eye(6, device="cuda", dtype=torch.float64).unsqueeze(0).requires_grad_(True)
    S, U = K.eigh(eye)
    (S.sum() + (U * torch.arange(1, 7, device="cuda", dtype=torch.float64)).sum()).backward()
    assert torch.isfinite(eye.grad).all()

    # Eigenvalue-only backward (e.g. eigvalsh) should not materialize gU.
    X_eig = random_spd((3,), 6, dtype=torch.float64).requires_grad_(True)
    K.eigh(X_eig)[0].sin().sum().backward()
    X_ref = X_eig.detach().clone().requires_grad_(True)
    torch.linalg.eigvalsh(X_ref).sin().sum().backward()
    torch.testing.assert_close(X_eig.grad, X_ref.grad)


@needs_cuda
def test_raw_binding_empty_and_invalid_inputs():
    _require_cuda_available()
    ext = _ext.load()
    values, vectors, status = ext.syev_batched(torch.empty(3, 0, 0, device="cuda"))
    assert values.shape == (3, 0) and vectors.shape == (3, 0, 0)
    assert status.tolist() == [0, 0, 0]
    values_nv, status_nv = ext.syev_batched_eigvalsh(torch.empty(3, 0, 0, device="cuda"))
    assert values_nv.shape == (3, 0) and status_nv.tolist() == [0, 0, 0]
    with pytest.raises(RuntimeError, match="CUDA tensor"):
        ext.syev_batched(torch.empty(1, 3, 3))
    with pytest.raises(RuntimeError, match="float32 or float64"):
        ext.syev_batched(torch.empty(1, 3, 3, device="cuda", dtype=torch.float16))
    with pytest.raises(RuntimeError, match=r"shape"):
        ext.syev_batched(torch.empty(1, 3, 4, device="cuda"))


def test_cpu_fallback_and_archived_options():
    X = torch.eye(3)
    values, vectors = K.eigh(X)
    torch.testing.assert_close(values, torch.ones(3))
    torch.testing.assert_close(vectors, X)
    torch.testing.assert_close(K.eigvalsh(X), torch.ones(3))
    assert _KernelBackend().eigh(X) is NotImplemented
    assert _KernelBackend().eigvalsh(X) is NotImplemented
    with pytest.raises(ValueError, match="float32/float64 CUDA"):
        K.eigh(X, solver="cusolver")
    with pytest.raises(ValueError, match="float32/float64 CUDA"):
        K.eigvalsh(X, solver="cusolver")
    with pytest.raises(ValueError, match="archived"):
        K.enable(fused=True)
    with pytest.raises(ValueError, match="archived"):
        K.patch_model(torch.nn.Identity(), fuse=True)


@needs_cuda
def test_backend_scope_and_spd_learn_backward():
    _require_cuda_available()

    X = random_spd((8,), 12)
    log = LogEig(upper=True)
    Y_ref, g_ref = _grad(log, X)
    assert _KernelBackend().eigh(X, UPLO="U") is NotImplemented

    previous = sf.get_spectral_backend()
    active = K.enable()
    try:
        assert sf.get_spectral_backend() is active
        with K.use_backend(fused=False, solver="cusolver") as scoped:
            assert sf.get_spectral_backend() is scoped
            Y, g = _grad(log, X)
        assert sf.get_spectral_backend() is active
        torch.testing.assert_close(Y, Y_ref, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(g, g_ref, rtol=1e-8, atol=1e-8)
    finally:
        K.disable()
    assert sf.get_spectral_backend() is previous


@needs_cuda
def test_eigh_compile_fullgraph():
    _require_cuda_available()
    X = random_spd((2, 3), 6, dtype=torch.float32).mT
    solve = torch.compile(K.cusolver_eigh, fullgraph=True)
    s, U = solve(X)
    torch.testing.assert_close((U * s.unsqueeze(-2)) @ U.mT, X)
    empty = X[:0]
    s, U = solve(empty)
    ref_s, ref_U = K.cusolver_eigh(empty)
    assert s.shape == ref_s.shape and U.shape == ref_U.shape
    assert U.stride() == ref_U.stride() == empty.new_empty(empty.shape).mT.stride()

    # Data-dependent batch sizes, including zero and 4D batches, must not guard in the fake kernel.
    for Y in (random_spd((3,), 5), random_spd((3, 2), 5)):
        masked = torch.compile(lambda Z, mask: K.cusolver_eigh(Z[mask]), fullgraph=True)
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            for mask in ([False, False, False], [False, True, False], [True, False, True]):
                mask = torch.tensor(mask, device="cuda")
                s, U = masked(Y, mask)
                ref_s, ref_U = K.cusolver_eigh(Y[mask])
                torch.testing.assert_close(s, ref_s)
                assert U.shape == ref_U.shape
                assert U.stride() == ref_U.stride() == ref_U.new_empty(ref_U.shape).mT.stride()
                torch.testing.assert_close((U * s.unsqueeze(-2)) @ U.mT, Y[mask])


def _autocast_inputs(seed=0):
    A = random_spd((6,), 10, dtype=torch.float32, seed=seed)
    g = torch.Generator(device="cpu").manual_seed(seed + 1)
    W = (torch.eye(10) + 0.1 * torch.randn(10, 10, generator=g)).cuda()
    return A, W


def _sign_free(S, U):
    # Eigenvector signs are arbitrary; U f(S) U^T is not.
    return (U * S.clamp_min(1e-6).sqrt().unsqueeze(-2)) @ U.mT


@needs_cuda
@pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
def test_autocast_reduced_precision_runs_in_float32(half):
    _require_cuda_available()
    A, W = _autocast_inputs()
    Xh = A.to(half)

    # Outside autocast, reduced precision keeps PyTorch's behavior (no eigh kernel).
    assert _KernelBackend().eigh(Xh) is NotImplemented
    with pytest.raises(NotImplementedError):
        K.eigh(Xh)

    with torch.autocast("cuda", dtype=half):
        assert _KernelBackend().eigh(Xh) is not NotImplemented
        S, U = K.eigh(Xh)
        with torch.no_grad():
            S_nv = K.eigvalsh(Xh)
        S_vec = K.eigvalsh(Xh.clone().requires_grad_(True))
    assert S.dtype == U.dtype == S_nv.dtype == S_vec.dtype == torch.float32
    S_ref, U_ref = K.eigh(Xh.float())
    torch.testing.assert_close(S, S_ref)
    torch.testing.assert_close(S_nv, S_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(S_vec.detach(), S_ref)
    torch.testing.assert_close(_sign_free(S, U), _sign_free(S_ref, U_ref))

    # Backward through an autocast matmul: gradients reach float32 weights and
    # match the explicit-cast reference; forward and backward stay sync-free.
    R = torch.randn(10, 10, generator=torch.Generator().manual_seed(3)).cuda()

    def loss(Wp, explicit_cast):
        with torch.autocast("cuda", dtype=half):
            Y = Wp @ A @ Wp.mT
            assert Y.dtype == half
            if explicit_cast:
                with torch.autocast("cuda", enabled=False):
                    S, U = K.eigh(Y.float())
            else:
                S, U = K.eigh(Y)
        return (_sign_free(S, U) * R).sum()

    W_ref = W.clone().requires_grad_(True)
    loss(W_ref, True).backward()
    Wp = W.clone().requires_grad_(True)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        loss(Wp, False).backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert Wp.grad.dtype == torch.float32 and torch.isfinite(Wp.grad).all()
    torch.testing.assert_close(Wp.grad, W_ref.grad)

    # CUDA graph capture under autocast.
    buf = Xh.clone()
    out = []

    def body():
        with torch.autocast("cuda", dtype=half):
            out[:] = list(K.cusolver_eigh(buf))

    graph = _capture_graph(body)
    X2 = random_spd((6,), 10, dtype=torch.float32, seed=7).to(half)
    buf.copy_(X2)
    graph.replay()
    torch.cuda.synchronize()
    S2, U2 = out
    S2_ref, U2_ref = K.eigh(X2.float())
    torch.testing.assert_close(S2, S2_ref)
    torch.testing.assert_close(_sign_free(S2, U2), _sign_free(S2_ref, U2_ref))


@needs_cuda
def test_autocast_reduced_precision_compile_and_spd_learn():
    _require_cuda_available()
    A, _ = _autocast_inputs(seed=4)
    Xh = A.half()

    @torch.compile(fullgraph=True)
    def compiled(X):
        with torch.autocast("cuda", dtype=torch.float16):
            return K.cusolver_eigh(X)

    S, U = compiled(Xh)
    S_ref, U_ref = K.eigh(Xh.float())
    assert S.dtype == U.dtype == torch.float32
    torch.testing.assert_close(S, S_ref)
    torch.testing.assert_close(_sign_free(S, U), _sign_free(S_ref, U_ref))

    # SPD Learn layers under autocast route the half-precision eigh to the kernel.
    log = LogEig(upper=True)
    with sf.spectral_backend(None):
        with torch.autocast("cuda", dtype=torch.float16), pytest.raises(NotImplementedError):
            log(Xh)
    Xg = Xh.clone().requires_grad_(True)
    with K.use_backend(), torch.autocast("cuda", dtype=torch.float16):
        Y = log(Xg)
    Y.float().sum().backward()
    assert torch.isfinite(Y).all() and torch.isfinite(Xg.grad).all()
    Y_ref = log(Xh.float())
    torch.testing.assert_close(Y.float(), Y_ref, rtol=1e-2, atol=1e-2)


@needs_cuda
def test_cayley_complex_batched_capture_and_force_cusolver_lu():
    _require_cuda_available()
    from spd_learn.modules import BiMap

    bimap_ref = BiMap(8, 5, dtype=torch.complex64, device="cuda")
    bimap_sf = K.sync_free_cayley(copy.deepcopy(bimap_ref))
    X = torch.randn(4, 8, 8, dtype=torch.complex64, device="cuda")
    X = X @ X.mH + torch.eye(8, dtype=torch.complex64, device="cuda")
    torch.testing.assert_close(bimap_sf(X), bimap_ref(X))
    bimap_sf(X).abs().sum().backward()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        bimap_sf.zero_grad()
        bimap_sf(X).abs().sum().backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")

    # 48 x 36 x 36 batched Cayley (GraphCSPNet regime where MAGMA would fail capture).
    # Verify force_cusolver_lu=True matches graph capture bit-identically in eager mode.
    torch.manual_seed(0)
    bimap_eager = K.sync_free_cayley(
        BiMap(36, 20, depthwise=48, device="cuda"), force_cusolver_lu=True
    )
    bimap_graph = copy.deepcopy(bimap_eager)
    Xb = torch.eye(36, device="cuda").expand(4, 48, 36, 36).clone()

    # Sync-free in eager mode when force_cusolver_lu=True.
    bimap_eager(Xb)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        y_eager = bimap_eager(Xb)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    out_graph = []
    with torch.no_grad():
        g = _capture_graph(lambda: out_graph.__setitem__(slice(None), [bimap_graph(Xb)]))
        g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y_eager, out_graph[0], rtol=0, atol=0)

    # Full optimizer step capture.
    opt = torch.optim.AdamW(
        bimap_graph.parameters(),
        lr=torch.tensor(1e-4, device="cuda"),
        capturable=True,
        foreach=True,
        fused=False,
    )

    def bstep():
        opt.zero_grad(set_to_none=False)
        bimap_graph(Xb).sum().backward()
        opt.step()

    g2 = _capture_graph(bstep)
    g2.replay()
    torch.cuda.synchronize()


def _build_test_model(name: str):
    import spd_learn.models as sm

    if name == "SPDNet":
        return sm.SPDNet(input_type="raw", n_chans=6, subspacedim=4, n_outputs=3), (4, 6, 64)
    if name == "SPDNet_fused":
        return (
            sm.SPDNet(input_type="raw", n_chans=6, subspacedim=4, n_outputs=3, fused_spectral=True),
            (4, 6, 64),
        )
    if name == "EEGSPDNet":
        return sm.EEGSPDNet(
            n_chans=6, n_outputs=3, n_filters=2, bimap_sizes=(2, 2), filter_time_length=5
        ), (4, 6, 64)
    if name == "PhaseSPDNet":
        return sm.PhaseSPDNet(n_chans=4, n_outputs=3, order=2, lag=1, subspacedim=5), (4, 4, 64)
    if name == "MAtt":
        return sm.MAtt(
            n_chans=6,
            n_outputs=3,
            n_patches=2,
            temporal_out_channels=6,
            attention_in_features=6,
            attention_out_features=4,
        ), (4, 6, 64)
    if name == "SPDTransNet":
        return sm.SPDTransNet(n_chans=6, n_outputs=3, dropout=0.0), (4, 6, 64)
    if name == "CorNet":
        return sm.CorNet(n_chans=6, n_outputs=3), (4, 6, 64)
    if name == "TSMNet":
        return sm.TSMNet(n_chans=6, n_outputs=3), (4, 6, 64)
    if name == "Green":
        return sm.Green(n_chans=6, n_outputs=3, sfreq=64, dropout=0.0), (4, 6, 64)
    raise ValueError(name)


@needs_cuda
@pytest.mark.parametrize(
    "model_name",
    [
        "SPDNet",
        "SPDNet_fused",
        pytest.param("EEGSPDNet", marks=pytest.mark.model_compatibility),
        pytest.param("PhaseSPDNet", marks=pytest.mark.model_compatibility),
        pytest.param("MAtt", marks=pytest.mark.model_compatibility),
        pytest.param("SPDTransNet", marks=pytest.mark.model_compatibility),
    ],
)
def test_models_outputs_gradients_and_cuda_graph(model_name):
    _require_cuda_available()

    torch.manual_seed(42)
    ref, shape = _build_test_model(model_name)
    ref = ref.cuda().double().eval()
    patched = K.patch_model(copy.deepcopy(ref))
    assert patched.state_dict().keys() == ref.state_dict().keys()

    g = torch.Generator(device="cpu").manual_seed(7)
    x0 = torch.randn(*shape, generator=g, dtype=torch.float64).cuda()
    y = torch.randint(0, 3, (shape[0],), generator=g).cuda()

    x_ref = x0.clone().requires_grad_(True)
    ref.zero_grad()
    out_ref = ref(x_ref)
    torch.nn.functional.cross_entropy(out_ref, y).backward()

    with K.use_backend():
        x_k = x0.clone().requires_grad_(True)
        patched.zero_grad()
        out_k = patched(x_k)
        torch.nn.functional.cross_entropy(out_k, y).backward()

    torch.testing.assert_close(out_k, out_ref, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(x_k.grad, x_ref.grad, rtol=1e-7, atol=1e-8)
    for (pname, p_ref), (_, p_k) in zip(ref.named_parameters(), patched.named_parameters()):
        torch.testing.assert_close(
            p_k.grad, p_ref.grad, rtol=1e-7, atol=1e-8, msg=f"{model_name}.{pname}"
        )

    # Verify zero host synchronization and full training-step CUDA graph capture in float32.
    torch.manual_seed(42)
    m32, _ = _build_test_model(model_name)
    m32 = K.patch_model(m32.cuda().float(), force_cusolver_lu=True)
    x32 = x0.float().clone()
    y32 = y.clone()
    opt = torch.optim.AdamW(
        m32.parameters(),
        lr=torch.tensor(1e-3, device="cuda"),
        weight_decay=1e-3,
        capturable=True,
        foreach=True,
        fused=False,
    )
    loss_buf = []

    def step_body():
        opt.zero_grad(set_to_none=False)
        loss = torch.nn.functional.cross_entropy(m32(x32), y32)
        loss.backward()
        opt.step()
        loss_buf[:] = [loss.detach()]

    with K.use_backend():
        graph = _capture_graph(step_body)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            graph.replay()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert torch.isfinite(loss_buf[0])


@needs_cuda
@pytest.mark.parametrize(
    "model_name",
    [
        "TSMNet",
        pytest.param("SPDNet", marks=pytest.mark.model_compatibility),
        pytest.param("CorNet", marks=pytest.mark.model_compatibility),
        pytest.param("Green", marks=pytest.mark.model_compatibility),
    ],
)
def test_multistep_graph_replay_matches_eager_state_and_buffers(model_name):
    """Check that replay matches eager updates to parameters, optimizer state, and buffers."""
    _require_cuda_available()

    torch.manual_seed(123)
    base, shape = _build_test_model(model_name)
    base = base.cuda().float().train()
    if model_name == "TSMNet":
        # Centering before covariance cancels both convolutional biases. Freeze these
        # biases in the fixture so AdamW does not amplify roundoff-only gradients.
        base.cnn[0].bias.requires_grad_(False)
        base.cnn[1].bias.requires_grad_(False)

    m_eager = K.patch_model(copy.deepcopy(base), force_cusolver_lu=True)
    m_graph = K.patch_model(copy.deepcopy(base), force_cusolver_lu=True)

    opt_kwargs = {
        "lr": torch.tensor(1e-3, device="cuda"),
        "weight_decay": 1e-3,
        "capturable": True,
        "foreach": True,
        "fused": False,
    }
    opt_eager = torch.optim.AdamW(m_eager.parameters(), **opt_kwargs)
    opt_graph = torch.optim.AdamW(m_graph.parameters(), **opt_kwargs)

    gen = torch.Generator(device="cpu").manual_seed(99)
    n_warmup = 3
    n_steps = 5
    batches = [
        (
            torch.randn(*shape, generator=gen, dtype=torch.float32).cuda(),
            torch.randint(0, 3, (shape[0],), generator=gen).cuda(),
        )
        for _ in range(n_warmup + n_steps)
    ]

    x_static = batches[0][0].clone()
    y_static = batches[0][1].clone()
    loss_static = torch.zeros((), device="cuda", dtype=torch.float32)

    def _run_step(model, opt, x, y, out_loss):
        opt.zero_grad(set_to_none=False)
        out = model(x)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        out_loss.copy_(loss.detach())

    # Capture graph using the exact same warmup batches and capture batch as eager.
    with K.use_backend():
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for i in range(n_warmup):
                x_static.copy_(batches[i][0])
                y_static.copy_(batches[i][1])
                _run_step(m_graph, opt_graph, x_static, y_static, loss_static)
        torch.cuda.current_stream().wait_stream(side)

        # Match the exact same warmup steps in eager mode.
        eager_loss = torch.zeros((), device="cuda", dtype=torch.float32)
        for i in range(n_warmup):
            _run_step(m_eager, opt_eager, batches[i][0], batches[i][1], eager_loss)

        # Capture step on batch index n_warmup, and run the same step eagerly.
        x_static.copy_(batches[n_warmup][0])
        y_static.copy_(batches[n_warmup][1])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            _run_step(m_graph, opt_graph, x_static, y_static, loss_static)
        torch.cuda.current_stream().wait_stream(side)
        # Note: capture does NOT execute the body; now replay n_steps distinct batches.

        eager_losses = []
        graph_losses = []
        for i in range(n_warmup, n_warmup + n_steps):
            xb, yb = batches[i]
            _run_step(m_eager, opt_eager, xb, yb, eager_loss)
            eager_losses.append(eager_loss.item())

            x_static.copy_(xb)
            y_static.copy_(yb)
            graph.replay()
            torch.cuda.synchronize()
            graph_losses.append(loss_static.item())

    # Losses must match across all distinct replayed batches (and actually change).
    assert len(set(round(v, 6) for v in graph_losses)) > 1
    torch.testing.assert_close(
        torch.tensor(graph_losses), torch.tensor(eager_losses), rtol=1e-4, atol=1e-5
    )

    # Parameters must have moved from init and match eager.
    any_moved = False
    for (name, p0), (_, pe), (_, pg) in zip(
        base.named_parameters(), m_eager.named_parameters(), m_graph.named_parameters()
    ):
        if (pg - p0).abs().max().item() > 0:
            any_moved = True
        torch.testing.assert_close(
            pg, pe, rtol=1e-4, atol=1e-5, msg=lambda msg: f"{model_name}.param.{name}\n{msg}"
        )
    assert any_moved

    # Optimizer step counters and AdamW moments must advance identically for all updated params.
    updated_params = 0
    for pe, pg in zip(m_eager.parameters(), m_graph.parameters()):
        assert (pe in opt_eager.state) == (pg in opt_graph.state)
        if pe not in opt_eager.state:
            continue
        updated_params += 1
        se = opt_eager.state[pe]
        sg = opt_graph.state[pg]
        assert int(sg["step"].item()) == n_warmup + n_steps
        torch.testing.assert_close(sg["step"], se["step"])
        torch.testing.assert_close(sg["exp_avg"], se["exp_avg"], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(sg["exp_avg_sq"], se["exp_avg_sq"], rtol=1e-4, atol=1e-5)
    assert updated_params > 0

    # Stateful buffers (e.g. BatchNorm / SPDBatchNorm running stats) must match.
    for (bname, be), (_, bg) in zip(m_eager.named_buffers(), m_graph.named_buffers()):
        torch.testing.assert_close(bg, be, rtol=1e-4, atol=1e-5, msg=f"{model_name}.buf.{bname}")


@needs_cuda
def test_multistream_execution_isolated():
    _require_cuda_available()
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()
    X1 = random_spd((8,), 16, dtype=torch.float64, seed=11)
    X2 = random_spd((8,), 24, dtype=torch.float64, seed=22)
    ref1 = torch.linalg.eigvalsh(X1)
    ref2 = torch.linalg.eigvalsh(X2)
    torch.cuda.synchronize()

    e1 = torch.cuda.Event()
    e2 = torch.cuda.Event()
    with torch.cuda.stream(s1):
        w1, u1 = K.cusolver_eigh(X1)
        e1.record(s1)
    with torch.cuda.stream(s2):
        w2, u2 = K.cusolver_eigh(X2)
        e2.record(s2)

    # Synchronize per-stream events individually before any global synchronize.
    e1.synchronize()
    torch.testing.assert_close(w1, ref1)
    torch.testing.assert_close((u1 * w1.unsqueeze(-2)) @ u1.mT, X1)

    e2.synchronize()
    torch.testing.assert_close(w2, ref2)
    torch.testing.assert_close((u2 * w2.unsqueeze(-2)) @ u2.mT, X2)


@needs_cuda
def test_worker_thread_teardown_subprocess():
    _require_cuda_available()
    code = """
import concurrent.futures, torch, spdlearn_kernel as K
def worker(seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn(4, 12, 12, generator=g, dtype=torch.float64).cuda()
    X = A @ A.mT + torch.eye(12, dtype=torch.float64, device="cuda")
    w, u = K.eigh(X)
    torch.cuda.synchronize()
    return float(w.sum().item())
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
    vals = list(ex.map(worker, [1, 2, 3]))
assert len(vals) == 3 and all(v > 0 for v in vals)
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
