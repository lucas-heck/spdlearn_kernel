import copy
import math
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


@pytest.mark.cuda
def test_runtime_info_cusolver_version_and_workspace_query():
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


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(16, 12, 12), (4, 3, 72, 72), (0, 8, 8)])
def test_cusolver_eigh_sync_free_and_capturable(dtype, shape, capture_graph, sync_free):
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

    with sync_free():
        K.cusolver_eigh(X)
        Xg = X.clone().requires_grad_(True)
        K.eigh(Xg)[0].sum().backward()

    buf = X.clone()
    g, (S2, U2) = capture_graph(lambda: K.cusolver_eigh(buf))
    X2 = random_spd(shape[:-1], shape[-1], dtype=dtype, seed=9)
    buf.copy_(X2)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(S2, torch.linalg.eigvalsh(X2), **tol)
    torch.testing.assert_close((U2 * S2.unsqueeze(-2)) @ U2.mT, X2, **tol)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_eigvalsh_novector_and_autograd(dtype, capture_graph, sync_free):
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

        with sync_free():
            K.eigvalsh(X)

        buf = X.clone()
        g, out = capture_graph(lambda: K.eigvalsh(buf))
        X2 = random_spd((12,), 16, dtype=dtype, seed=5)
        buf.copy_(X2)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, torch.linalg.eigvalsh(X2))

    Xref = X.clone().requires_grad_(True)
    torch.linalg.eigvalsh(Xref).sin().sum().backward()
    torch.testing.assert_close(Xg.grad, Xref.grad)

    # Fullgraph compile for inference eigvalsh.
    compiled = torch.compile(K.cusolver_eigvalsh, fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(X), S_ref)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float64, torch.float16])
def test_forward_ad_eigenvalues(dtype):
    X = torch.diag(torch.tensor([1.0, 3.0], device="cuda", dtype=dtype))
    direction = torch.eye(2, device=X.device, dtype=dtype)
    with torch.no_grad(), torch.autocast("cuda", enabled=dtype == torch.float16):
        for solve in (K.eigvalsh, lambda a: K.eigh(a)[0]):
            values, tangent = torch.func.jvp(solve, (X,), (direction,))
            expected = X.diagonal().float() if dtype == torch.float16 else X.diagonal()
            torch.testing.assert_close(values, expected)
            torch.testing.assert_close(tangent, torch.ones_like(expected))


@pytest.mark.cuda
@pytest.mark.parametrize("n", [1, 7])
def test_cusolver_eigh_keeps_input_storage_private(n):
    X = random_spd((3,), n).mT
    before = X.clone()
    s, U = K.cusolver_eigh(X)
    assert torch.equal(X, before)
    assert U.untyped_storage().data_ptr() != X.untyped_storage().data_ptr()
    torch.testing.assert_close((U * s.unsqueeze(-2)) @ U.mT, before)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n", [2, 8, 72])
def test_nonfinite_lower_triangle_masked_upper_ignored(dtype, n, sync_free):
    """NaN/inf in the lower triangle -> NaN eigenpairs on device; upper triangle ignored."""
    bad = [float("nan"), float("inf"), float("-inf")]
    # Transposed (non-contiguous) input; slot 0 clean, 1-3 bad upper, 4-6 bad lower.
    X = random_spd((1 + 2 * len(bad),), n, dtype=dtype).mT
    # Reference at the same batch size (cuSOLVER's algorithm may depend on it).
    s_ref, U_ref = K.cusolver_eigh(X)
    for i, v in enumerate(bad):
        X[1 + i, 0, 1] = v
        X[1 + len(bad) + i, 1, 0] = v

    with sync_free():
        s, U = K.cusolver_eigh(X)
        with torch.no_grad():
            s_nv = K.eigvalsh(X)

    keep = slice(0, 1 + len(bad))
    masked = slice(1 + len(bad), None)
    torch.testing.assert_close(s[keep], s_ref[keep], rtol=0, atol=0)
    torch.testing.assert_close(U[keep], U_ref[keep], rtol=0, atol=0)
    assert torch.isnan(s[masked]).all() and torch.isnan(U[masked]).all()
    tol = 1e-4 if dtype == torch.float32 else 1e-10
    torch.testing.assert_close(s_nv[keep], s_ref[keep], rtol=tol, atol=tol)
    assert torch.isnan(s_nv[masked]).all()


@pytest.mark.cuda
def test_eigh_autograd_gradcheck_and_degenerate_spectrum():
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


@pytest.mark.cuda
def test_raw_binding_empty_and_invalid_inputs():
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


@pytest.mark.cuda
def test_backend_scope_and_spd_learn_backward():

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


@pytest.mark.cuda
def test_eigh_compile_fullgraph():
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


@pytest.mark.cuda
@pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
def test_autocast_reduced_precision_runs_in_float32(half, capture_graph, sync_free):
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
    with sync_free():
        loss(Wp, False).backward()
    assert Wp.grad.dtype == torch.float32 and torch.isfinite(Wp.grad).all()
    torch.testing.assert_close(Wp.grad, W_ref.grad)

    # CUDA graph capture under autocast.
    buf = Xh.clone()

    def body():
        with torch.autocast("cuda", dtype=half):
            return K.cusolver_eigh(buf)

    graph, (S2, U2) = capture_graph(body)
    X2 = random_spd((6,), 10, dtype=torch.float32, seed=7).to(half)
    buf.copy_(X2)
    graph.replay()
    torch.cuda.synchronize()
    S2_ref, U2_ref = K.eigh(X2.float())
    torch.testing.assert_close(S2, S2_ref)
    torch.testing.assert_close(_sign_free(S2, U2), _sign_free(S2_ref, U2_ref))


@pytest.mark.cuda
def test_autocast_reduced_precision_compile_and_spd_learn():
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


@pytest.mark.cuda
def test_cayley_complex_batched_capture_and_force_cusolver_lu(capture_graph, sync_free):
    from spd_learn.modules import BiMap

    bimap_ref = BiMap(8, 5, dtype=torch.complex64, device="cuda")
    bimap_sf = K.sync_free_cayley(copy.deepcopy(bimap_ref))
    X = torch.randn(4, 8, 8, dtype=torch.complex64, device="cuda")
    X = X @ X.mH + torch.eye(8, dtype=torch.complex64, device="cuda")
    torch.testing.assert_close(bimap_sf(X), bimap_ref(X))
    bimap_sf(X).abs().sum().backward()
    with sync_free():
        bimap_sf.zero_grad()
        bimap_sf(X).abs().sum().backward()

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
    with sync_free():
        y_eager = bimap_eager(Xb)

    with torch.no_grad():
        g, out_graph = capture_graph(lambda: bimap_graph(Xb))
        g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y_eager, out_graph, rtol=0, atol=0)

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

    g2, _ = capture_graph(bstep)
    g2.replay()
    torch.cuda.synchronize()


@pytest.mark.cuda
def test_multistream_execution_isolated():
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


@pytest.mark.cuda
def test_worker_thread_teardown_subprocess():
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
