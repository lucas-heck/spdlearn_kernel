import copy
import math

import pytest
import torch
from spd_learn.modules import LogEig

import spdlearn_kernel as K
from spdlearn_kernel import _ext
from spdlearn_kernel.backend import _KernelBackend

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs CUDA")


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


def _capture_graph(fn, warmup=3):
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


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(16, 12, 12), (4, 3, 72, 72), (0, 8, 8)])
def test_cusolver_eigh_sync_free_and_capturable(dtype, shape):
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
    torch.testing.assert_close(S, S_ref)
    torch.testing.assert_close((U * S.unsqueeze(-2)) @ U.mT, lower)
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
    torch.testing.assert_close(S2, torch.linalg.eigvalsh(X2))
    torch.testing.assert_close((U2 * S2.unsqueeze(-2)) @ U2.mT, X2)


@needs_cuda
@pytest.mark.parametrize("n", [1, 7])
def test_cusolver_eigh_keeps_input_storage_private(n):
    X = random_spd((3,), n).mT
    before = X.clone()
    s, U = K.cusolver_eigh(X)
    assert torch.equal(X, before)
    assert U.untyped_storage().data_ptr() != X.untyped_storage().data_ptr()
    torch.testing.assert_close((U * s.unsqueeze(-2)) @ U.mT, before)


@needs_cuda
@pytest.mark.parametrize("n", [2, 8, 72])
def test_cusolver_eigh_masks_nonfinite_lower_triangle_only(n):
    X = random_spd((3,), n).mT
    s_ref, U_ref = K.cusolver_eigh(X)
    X[1, 0, 1] = torch.nan
    X[2, 1, 0] = torch.nan
    s, U = K.cusolver_eigh(X)
    torch.testing.assert_close(s[:2], s_ref[:2], rtol=0, atol=0)
    torch.testing.assert_close(U[:2], U_ref[:2], rtol=0, atol=0)
    assert torch.isnan(s[2]).all() and torch.isnan(U[2]).all()


@needs_cuda
def test_eigh_autograd_gradcheck_and_degenerate_spectrum():
    X = random_spd((3,), 6, dtype=torch.float64)

    def f(Z):
        Z = 0.5 * (Z + Z.mT)
        S, U = K.eigh(Z)
        return (U * S.sin().unsqueeze(-2)) @ U.mT

    assert torch.autograd.gradcheck(f, (X.clone().requires_grad_(True),), eps=1e-6, atol=1e-6)

    eye = torch.eye(6, device="cuda", dtype=torch.float64).unsqueeze(0).requires_grad_(True)
    S, U = K.eigh(eye)
    (S.sum() + (U @ U.mT).sum()).backward()
    assert torch.isfinite(eye.grad).all()

    # Eigenvalue-only backward (e.g. eigvalsh) should not materialize gU.
    X_eig = random_spd((3,), 6, dtype=torch.float64).requires_grad_(True)
    K.eigh(X_eig)[0].sin().sum().backward()
    X_ref = X_eig.detach().clone().requires_grad_(True)
    torch.linalg.eigvalsh(X_ref).sin().sum().backward()
    torch.testing.assert_close(X_eig.grad, X_ref.grad)


@needs_cuda
def test_raw_binding_empty_and_invalid_inputs():
    ext = _ext.load()
    values, vectors, status = ext.syev_batched(torch.empty(3, 0, 0, device="cuda"))
    assert values.shape == (3, 0) and vectors.shape == (3, 0, 0)
    assert status.tolist() == [0, 0, 0]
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
    assert _KernelBackend().eigh(X) is NotImplemented
    with pytest.raises(ValueError, match="float32/float64 CUDA"):
        K.eigh(X, solver="cusolver")
    with pytest.raises(ValueError, match="archived"):
        K.enable(fused=True)
    with pytest.raises(ValueError, match="archived"):
        K.patch_model(torch.nn.Identity(), fuse=True)


@needs_cuda
def test_backend_scope_and_spd_learn_backward():
    import spd_learn.functional as sf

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
    X = random_spd((2, 3), 6, dtype=torch.float32).mT
    solve = torch.compile(K.cusolver_eigh, fullgraph=True)
    s, U = solve(X)
    torch.testing.assert_close((U * s.unsqueeze(-2)) @ U.mT, X)
    empty = X[:0]
    s, U = solve(empty)
    ref_s, ref_U = K.cusolver_eigh(empty)
    assert s.shape == ref_s.shape and U.shape == ref_U.shape
    assert U.stride() == ref_U.stride()


@needs_cuda
def test_cayley_complex_and_batched_capture():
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

    # 48 x 36 x 36 batched Cayley (GraphCSPNet regime where MAGMA would fail capture)
    bimap_batched = K.sync_free_cayley(BiMap(36, 20, depthwise=48, device="cuda"))
    Xb = torch.eye(36, device="cuda").expand(4, 48, 36, 36).clone().requires_grad_(True)
    opt = torch.optim.AdamW(bimap_batched.parameters(), lr=1e-4, capturable=True)

    def bstep():
        opt.zero_grad(set_to_none=False)
        bimap_batched(Xb).sum().backward()
        opt.step()

    g = _capture_graph(bstep)
    g.replay()


def _build_test_model(name: str):
    import spd_learn.models as sm

    cls_name = "SPDNet" if name == "SPDNet_fused" else name
    if not hasattr(sm, cls_name):
        pytest.skip(f"{cls_name} is not available in installed spd_learn")
    if name == "SPDNet":
        return sm.SPDNet(input_type="raw", n_chans=6, subspacedim=4, n_outputs=3), (4, 6, 64)
    if name == "SPDNet_fused":
        return (
            sm.SPDNet(input_type="raw", n_chans=6, subspacedim=4, n_outputs=3, fused_spectral=True),
            (4, 6, 64),
        )
    if name == "SPDNet_fused":
        return (
            sm.SPDNet(
                input_type="raw", n_chans=6, subspacedim=4, n_outputs=3, fused_spectral=True
            ),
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
    raise ValueError(name)


@needs_cuda
@pytest.mark.parametrize(
    "model_name", ["SPDNet", "SPDNet_fused", "EEGSPDNet", "PhaseSPDNet", "MAtt", "SPDTransNet"]
)
def test_models_outputs_gradients_and_cuda_graph(model_name):
    import spd_learn.functional as sf

    has_hooks = hasattr(sf, "spectral_backend")
    if not has_hooks:
        pytest.skip(f"{model_name} requires spd_learn spectral_backend hooks")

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

    ctx = K.use_backend()
    with ctx:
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
    m32 = K.patch_model(m32.cuda().float())
    x32 = x0.float().clone()
    y32 = y.clone()
    opt = torch.optim.AdamW(m32.parameters(), lr=1e-3, capturable=True)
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
