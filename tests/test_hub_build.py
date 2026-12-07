import copy
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
from kernels import get_local_kernel
from spd_learn.functional import dispatch_spectral, get_spectral_backend
from spd_learn.models import SPDNet
from torch.utils._python_dispatch import TorchDispatchMode

import spdlearn_kernel as K
from spdlearn_kernel import _ext

CUDA = torch.cuda.is_available() and torch.version.cuda is not None
STRICT_GPU_CI = os.environ.get("SPDLEARN_KERNEL_STRICT_GPU_CI", "").lower() in ("1", "true", "yes")


@pytest.fixture
def artifact_path():
    raw = os.environ.get("SPDLEARN_HUB_ARTIFACT")
    if not raw:
        pytest.skip("Set SPDLEARN_HUB_ARTIFACT to a built HF kernel variant directory")
    path = Path(raw).resolve()
    if not path.is_dir():
        pytest.fail(f"SPDLEARN_HUB_ARTIFACT does not exist: {path}")
    return path


@pytest.fixture
def artifact(artifact_path, monkeypatch):
    def fail_jit():
        pytest.fail("Prebuilt eigh must not load the JIT extension")

    monkeypatch.setattr(_ext, "load", fail_jit)
    return get_local_kernel(artifact_path)


class _EighCounter(TorchDispatchMode):
    def __init__(self):
        self.hub_eigh = self.captured_eigh = self.aten_eigh = 0
        self.hub_eigvalsh = self.captured_eigvalsh = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if name.startswith("_spdlearn_kernel_") and name.endswith(".eigh.default"):
            self.hub_eigh += 1
            self.captured_eigh += torch.cuda.is_current_stream_capturing()
        elif name.startswith("_spdlearn_kernel_") and name.endswith(".eigvalsh.default"):
            self.hub_eigvalsh += 1
            self.captured_eigvalsh += torch.cuda.is_current_stream_capturing()
        elif name == "aten._linalg_eigh.default":
            self.aten_eigh += 1
        return func(*args, **(kwargs or {}))


def _hub_eigh_calls(gm: torch.fx.GraphModule) -> int:
    pattern = re.compile(r"_spdlearn_kernel_\w+\.eigh(\.default)?")
    return sum(
        pattern.fullmatch(str(node.target)) is not None
        for module in gm.modules()
        if isinstance(module, torch.fx.GraphModule)
        for node in module.graph.nodes
        if node.op == "call_function"
    )


def _inductor_counting_hub_eigh(counts: list[int]):
    from torch._inductor.compile_fx import compile_fx

    def backend(gm, example_inputs):
        counts.append(_hub_eigh_calls(gm))
        return compile_fx(gm, example_inputs)

    return backend


def test_prebuilt_backend_is_scoped_and_validated():
    original = get_spectral_backend()
    artifact = ModuleType("prebuilt_eigh")
    with pytest.raises(ValueError, match="hub_kernel must export a callable eigh"):
        with K.use_backend(hub_kernel=artifact):
            pytest.fail("Invalid artifact activated")

    uplo_calls = []

    def eigh(X, UPLO="L"):
        uplo_calls.append(UPLO)
        return torch.linalg.eigh(X, UPLO=UPLO)

    def matrix_log(X):
        pytest.fail("Module attributes other than eigh must not become spectral ops")

    artifact.eigh = eigh
    artifact.matrix_log = matrix_log
    X = torch.diag(torch.tensor([1.0, 2.0, 3.0]))
    with K.use_backend(hub_kernel=artifact) as active:
        assert get_spectral_backend() is active
        assert [name for name in dir(active) if not name.startswith("__")] == ["eigh"]
        assert dispatch_spectral("matrix_log", X) is NotImplemented
        torch.testing.assert_close(
            dispatch_spectral("eigh", X, UPLO="U"), torch.linalg.eigh(X, UPLO="U")
        )
        assert uplo_calls == ["U"]
        with K.use_backend() as jit:
            assert get_spectral_backend() is jit
        assert get_spectral_backend() is active
    assert get_spectral_backend() is original

    artifact.eigvalsh = lambda X, UPLO="L": torch.linalg.eigvalsh(X, UPLO=UPLO)
    with K.use_backend(hub_kernel=artifact) as active:
        assert sorted(name for name in dir(active) if not name.startswith("__")) == [
            "eigh",
            "eigvalsh",
        ]
        assert dispatch_spectral("matrix_log", X) is NotImplemented
        torch.testing.assert_close(dispatch_spectral("eigvalsh", X), torch.linalg.eigvalsh(X))
    assert get_spectral_backend() is original


def test_hub_artifact_resolves_cusolver_at_runtime(artifact_path):
    # Standard kernel-builder builds link only Torch and the CUDA runtime.
    readelf = shutil.which("readelf")
    if readelf is None:
        if STRICT_GPU_CI:
            pytest.fail("SPDLEARN_KERNEL_STRICT_GPU_CI=1 requires binutils readelf")
        pytest.skip("needs binutils readelf")
    libraries = sorted((artifact_path / "build").glob("*/*.so"))
    assert libraries
    for library in libraries:
        out = subprocess.run(
            [readelf, "-W", "-d", "--dyn-syms", str(library)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        needed = [line for line in out.splitlines() if "(NEEDED)" in line]
        assert not [line for line in needed if "libcusolver" in line], needed
        undefined = [
            fields[7].split("@")[0]
            for fields in (line.split() for line in out.splitlines())
            if len(fields) >= 8 and fields[6] == "UND"
        ]
        assert not [name for name in undefined if name.startswith("cusolver")], undefined


_LAZY_CUSOLVER_SCRIPT = """
import glob
import json
import sys
from pathlib import Path

# Keep PyTorch's wheel from preloading cuSOLVER, as source and conda builds behave.
_glob = glob.glob
glob.glob = lambda pattern, *a, **k: [] if "libcusolver" in pattern else _glob(pattern, *a, **k)
import torch
from torch.profiler import ProfilerActivity, profile

glob.glob = _glob


def mapped(name):
    with open("/proc/self/maps") as maps:
        return sorted({line.split()[-1] for line in maps if name in line})


X = torch.diag(torch.tensor([1.0, 2.0, 3.0], device="cuda", dtype=torch.float64))
if sys.argv[1] == "hub":
    from kernels import get_local_kernel

    first = get_local_kernel(Path(sys.argv[2])).eigh
else:
    first = torch.linalg.eigh
result = {"before": mapped("libcusolver.so")}
if not result["before"]:
    # The profiler also records ATen calls made inside the Hub op.
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        values, _ = first(X)
    torch.testing.assert_close(values, X.diagonal())
    names = [event.name for event in prof.events()]
    result["calls"] = {
        "hub": sum(n.startswith("_spdlearn_kernel_") and n.endswith("::eigh") for n in names),
        "aten": names.count("aten::_linalg_eigh"),
    }
    result["first"] = mapped("libcusolver.so")
    result["linalg"] = bool(mapped("libtorch_cuda_linalg.so"))
    torch.linalg.eigh(X)
    torch.cuda.synchronize()
    result["after"] = mapped("libcusolver.so")
print(json.dumps(result))
"""


@pytest.mark.skipif(not CUDA, reason="needs NVIDIA CUDA")
def test_hub_artifact_uses_pytorch_cusolver_when_loaded_lazily(artifact_path):
    if not (Path(torch.__file__).parent / "lib" / "libtorch_cuda_linalg.so").is_file():
        pytest.skip("This PyTorch build links cuSOLVER into libtorch_cuda.so")
    # The parent's loader settings must not stand in for PyTorch's own lookup.
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD")}

    def run(first: str) -> dict:
        proc = subprocess.run(
            [sys.executable, "-c", _LAZY_CUSOLVER_SCRIPT, first, str(artifact_path)],
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return json.loads(proc.stdout.strip().splitlines()[-1])

    # PyTorch loads cuSOLVER through its linalg library on first use.
    pytorch = run("torch")
    if pytorch["before"]:
        message = f"PyTorch loaded cuSOLVER before its first eigh: {pytorch['before']}"
        if STRICT_GPU_CI:
            pytest.fail(message)
        pytest.skip(message)
    assert pytorch["linalg"] and len(pytorch["first"]) == 1, pytorch
    # The Hub op itself must run, load that same copy through the same library, and
    # PyTorch must keep using it.
    hub = run("hub")
    assert not hub["before"], f"Loading the Hub kernel loaded cuSOLVER early: {hub}"
    assert hub["calls"] == {"hub": 1, "aten": 0}, hub
    assert hub["linalg"], hub
    assert hub["first"] == hub["after"] == pytorch["first"], hub


@pytest.mark.skipif(not CUDA, reason="needs NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_public_prebuilt_eigh_and_eigvalsh(artifact, dtype):
    assert artifact.__all__ == ["eigh", "eigvalsh"]
    generator = torch.Generator(device="cuda").manual_seed(42)
    factors = torch.randn(2, 3, 6, 6, device="cuda", dtype=dtype, generator=generator)
    matrices = factors @ factors.mT + torch.eye(6, device="cuda", dtype=dtype)
    with _EighCounter() as calls:
        eigenvalues, eigenvectors = artifact.eigh(matrices)
        with torch.no_grad():
            vals_only = artifact.eigvalsh(matrices)
    assert (calls.hub_eigh, calls.hub_eigvalsh, calls.aten_eigh) == (1, 1, 0)
    ref = torch.linalg.eigvalsh(matrices)
    torch.testing.assert_close(eigenvalues, ref)
    torch.testing.assert_close(vals_only, ref)
    torch.testing.assert_close(
        (eigenvectors * eigenvalues.unsqueeze(-2)) @ eigenvectors.mT, matrices
    )

    # Grad-enabled eigvalsh routes through eigh so backward has eigenvectors.
    xg = matrices.clone().requires_grad_(True)
    with _EighCounter() as grad_calls:
        artifact.eigvalsh(xg).sin().sum().backward()
    assert (grad_calls.hub_eigh, grad_calls.hub_eigvalsh, grad_calls.aten_eigh) == (1, 0, 0)
    xref = matrices.clone().requires_grad_(True)
    torch.linalg.eigvalsh(xref).sin().sum().backward()
    torch.testing.assert_close(xg.grad, xref.grad)


def _capture_graph(fn, *, reset=None, warmup=3):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    if reset is not None:
        reset()
    graph = torch.cuda.CUDAGraph()
    with _EighCounter() as calls, torch.cuda.graph(graph, stream=side):
        out = fn()
    torch.cuda.current_stream().wait_stream(side)
    return graph, out, calls


@pytest.mark.skipif(not CUDA, reason="needs NVIDIA CUDA")
def test_public_eigh_autograd_and_autocast(artifact):
    g = torch.Generator(device="cuda").manual_seed(11)
    A = torch.randn(2, 5, 5, device="cuda", dtype=torch.float64, generator=g)
    X = A @ A.mT + torch.eye(5, device="cuda", dtype=torch.float64)

    def f(Z):
        Z = 0.5 * (Z + Z.mT)
        S, U = artifact.eigh(Z)
        return (U * S.sin().unsqueeze(-2)) @ U.mT

    with _EighCounter() as calls:
        assert torch.autograd.gradcheck(f, (X.clone().requires_grad_(True),), eps=1e-6, atol=1e-6)
    assert calls.hub_eigh > 0 and calls.aten_eigh == 0

    eye = torch.eye(5, device="cuda", dtype=torch.float64).unsqueeze(0).requires_grad_(True)
    S, U = artifact.eigh(eye)
    (S.sum() + (U * torch.arange(1, 6, device="cuda", dtype=torch.float64)).sum()).backward()
    assert torch.isfinite(eye.grad).all()

    Xh = X.to(torch.bfloat16).requires_grad_(True)
    with _EighCounter() as ac, torch.autocast("cuda", dtype=torch.bfloat16):
        Sh, Uh = artifact.eigh(Xh)
        ((Uh * Sh.sin().unsqueeze(-2)) @ Uh.mT).sum().backward()
    assert (ac.hub_eigh, ac.aten_eigh) == (1, 0)
    assert Sh.dtype == Uh.dtype == torch.float32 and torch.isfinite(Xh.grad).all()

    # Compiled backward, sync-free check, and CUDAGraph replay (backward + NOVECTOR).
    xc, xref = X.clone().requires_grad_(True), X.clone().requires_grad_(True)
    torch.compile(f, fullgraph=True)(xc).sum().backward()
    f(xref).sum().backward()
    torch.testing.assert_close(xc.grad, xref.grad)

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        f(X.clone().requires_grad_(True)).sum().backward()
        with torch.no_grad():
            artifact.eigvalsh(X)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    buf = X.clone().requires_grad_(True)

    def graph_body():
        buf.grad = None
        f(buf).sum().backward()
        with torch.no_grad():
            return artifact.eigvalsh(buf)

    graph, vals_out, gc = _capture_graph(graph_body)
    assert (gc.captured_eigh, gc.captured_eigvalsh, gc.aten_eigh) == (1, 1, 0)
    X2 = (A * 1.5) @ (A * 1.5).mT + torch.eye(5, device="cuda", dtype=torch.float64)
    buf.detach().copy_(X2)
    graph.replay()
    torch.cuda.synchronize()
    x2_ref = X2.clone().requires_grad_(True)
    f(x2_ref).sum().backward()
    torch.testing.assert_close(vals_out, torch.linalg.eigvalsh(X2))
    torch.testing.assert_close(buf.grad, x2_ref.grad)


@pytest.mark.skipif(not CUDA, reason="needs NVIDIA CUDA")
def test_public_eigh_fallbacks(artifact):
    diagonal = torch.diag(torch.tensor([1.0, 2.0, 3.0], device="cuda"))
    with _EighCounter() as calls:
        for fn, ref in (
            (artifact.eigh, torch.linalg.eigh),
            (artifact.eigvalsh, torch.linalg.eigvalsh),
        ):
            torch.testing.assert_close(fn(diagonal.cpu()), ref(diagonal.cpu()))
            torch.testing.assert_close(fn(diagonal, UPLO="U"), ref(diagonal, UPLO="U"))
            with torch.autograd.forward_ad.dual_level():
                dual = torch.autograd.forward_ad.make_dual(diagonal, torch.ones_like(diagonal))
                out = fn(dual)
                vals = out[0] if isinstance(out, tuple) else out
                torch.testing.assert_close(
                    torch.autograd.forward_ad.unpack_dual(vals).tangent, diagonal.new_ones(3)
                )
    assert calls.hub_eigh == 0 and calls.hub_eigvalsh == 0


@pytest.mark.skipif(not CUDA, reason="needs NVIDIA CUDA")
def test_public_eigh_compiles_with_data_dependent_batch(artifact):
    generator = torch.Generator(device="cuda").manual_seed(7)
    factors = torch.randn(3, 5, 5, device="cuda", dtype=torch.float64, generator=generator)
    matrices = factors @ factors.mT

    def masked_eigh(X, mask):
        return artifact.eigh(X[mask])

    def masked_eigvalsh(X, mask):
        return artifact.eigvalsh(X[mask])

    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True), torch.no_grad():
        compiled_eigh = torch.compile(masked_eigh, fullgraph=True)
        compiled_eigvalsh = torch.compile(masked_eigvalsh, fullgraph=True)
        for mask in ([False, False, False], [False, True, False], [True, False, True]):
            mask = torch.tensor(mask, device="cuda")
            eigenvalues, eigenvectors = compiled_eigh(matrices, mask)
            ref_eigenvalues, ref_eigenvectors = artifact.eigh(matrices[mask])
            torch.testing.assert_close(eigenvalues, ref_eigenvalues)
            assert eigenvectors.shape == ref_eigenvectors.shape
            assert eigenvectors.stride() == ref_eigenvectors.stride()
            torch.testing.assert_close(
                (eigenvectors * eigenvalues.unsqueeze(-2)) @ eigenvectors.mT, matrices[mask]
            )
            torch.testing.assert_close(compiled_eigvalsh(matrices, mask), ref_eigenvalues)


@pytest.mark.skipif(not CUDA, reason="needs NVIDIA CUDA")
def test_spdnet_training_with_prebuilt_backend(artifact):
    torch.manual_seed(42)
    stock = SPDNet(n_chans=8, n_outputs=4, subspacedim=6).cuda().train()
    K.sync_free_cayley(stock, force_cusolver_lu=True)
    eager, compiled, graphed = (copy.deepcopy(stock) for _ in range(3))
    inputs = torch.randn(16, 8, 128, device="cuda")
    targets = torch.arange(16, device="cuda") % 4

    def step(model, opt, fn=None):
        opt.zero_grad(set_to_none=False)
        loss = torch.nn.functional.cross_entropy((model if fn is None else fn)(inputs), targets)
        loss.backward()
        opt.step()
        return loss

    stock_opt = torch.optim.SGD(stock.parameters(), lr=0.02)
    stock_losses = [step(stock, stock_opt).item() for _ in range(3)]

    with K.use_backend(hub_kernel=artifact):
        eager_opt = torch.optim.SGD(eager.parameters(), lr=0.02)
        with _EighCounter() as eager_calls:
            eager_losses = [step(eager, eager_opt).item() for _ in range(3)]

        compiled_eigh: list[int] = []
        compiled_fn = torch.compile(
            compiled, backend=_inductor_counting_hub_eigh(compiled_eigh), fullgraph=True
        )
        compiled_opt = torch.optim.SGD(compiled.parameters(), lr=0.02)
        compiled_losses = [step(compiled, compiled_opt, compiled_fn).item() for _ in range(3)]

        graph_opt = torch.optim.SGD(graphed.parameters(), lr=0.02)
        saved_state = copy.deepcopy(graphed.state_dict())
        graph, static_loss, graph_calls = _capture_graph(
            lambda: step(graphed, graph_opt),
            reset=lambda: graphed.load_state_dict(saved_state),
        )
        graph_losses = []
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            graph_losses.append(static_loss.item())

    assert (eager_calls.hub_eigh, eager_calls.aten_eigh) == (6, 0)
    # ReEig and LogEig each trace one prebuilt eigh into every compiled graph.
    assert compiled_eigh and set(compiled_eigh) == {2}, compiled_eigh
    assert (graph_calls.captured_eigh, graph_calls.aten_eigh) == (2, 0)
    stock_params = dict(stock.named_parameters())
    for model, losses in (
        (eager, eager_losses),
        (compiled, compiled_losses),
        (graphed, graph_losses),
    ):
        torch.testing.assert_close(
            torch.tensor(losses), torch.tensor(stock_losses), atol=1e-4, rtol=1e-4
        )
        for name, param in model.named_parameters():
            torch.testing.assert_close(param, stock_params[name], atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not CUDA, reason="needs NVIDIA CUDA")
def test_hub_training_loads_without_nvcc_or_jit_cache(artifact_path, tmp_path):
    jit_cache = tmp_path / "torch_extensions"
    empty_bin = tmp_path / "empty_bin"
    jit_cache.mkdir()
    empty_bin.mkdir()
    env = {
        **os.environ,
        "PATH": str(empty_bin),
        "TORCH_EXTENSIONS_DIR": str(jit_cache),
        "HF_HUB_OFFLINE": "1",
    }
    for var in ("CUDA_HOME", "CUDA_PATH", "PYTORCH_NVCC", "LD_LIBRARY_PATH"):
        env.pop(var, None)

    script = """
import shutil
import sys
from pathlib import Path

import torch
from kernels import get_local_kernel
from spd_learn.models import SPDNet

from spdlearn_kernel import _ext, use_backend

assert shutil.which("nvcc") is None

def fail_jit():
    raise AssertionError("Prebuilt eigh must not load the JIT extension")

_ext.load = fail_jit
artifact = get_local_kernel(Path(sys.argv[1]))
model = SPDNet(n_chans=8, n_outputs=4, subspacedim=6).cuda().train()
inputs = torch.randn(8, 8, 64, device="cuda")
targets = torch.arange(8, device="cuda") % 4
with use_backend(hub_kernel=artifact):
    loss = torch.nn.functional.cross_entropy(model(inputs), targets)
    loss.backward()
assert torch.isfinite(loss)
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(artifact_path)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not list(jit_cache.iterdir())
