"""Integration checks for a locally available prebuilt Hub artifact."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from kernels import get_local_kernel
from spd_learn.models import SPDNet
from torch.testing import assert_close
from torch.utils._python_dispatch import TorchDispatchMode

import spdlearn_kernel as K
from spdlearn_kernel import _ext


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


@pytest.fixture
def active_artifact(artifact):
    with K.use_backend(hub_kernel=artifact):
        yield artifact


@pytest.fixture
def run_artifact(artifact_path):
    """Start a fresh interpreter so the parent cannot preload CUDA libraries."""

    def run(script, *args, env):
        proc = subprocess.run(
            [sys.executable, "-c", script, str(artifact_path), *args],
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return proc.stdout

    return run


def make_spd(*batch, n=5, dtype=torch.float64, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(*batch, n, n, device="cuda", dtype=dtype, generator=gen)
    return a @ a.mT + torch.eye(n, device="cuda", dtype=dtype)


class EighCalls(TorchDispatchMode):
    """Record only eigensolvers, including any unexpected PyTorch fallback."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if name.startswith("_spdlearn_kernel_"):
            self.ops.append(name.split(".")[1])
        elif name == "aten._linalg_eigh.default":
            self.ops.append("aten")
        return func(*args, **(kwargs or {}))


def test_hub_artifact_resolves_cusolver_at_runtime(artifact_path, strict_gpu_ci):
    # Standard kernel-builder builds link only Torch and the CUDA runtime.
    readelf = shutil.which("readelf")
    if readelf is None:
        if strict_gpu_ci:
            pytest.fail("SPDLEARN_KERNEL_STRICT_GPU_CI=1 requires binutils readelf")
        pytest.skip("needs binutils readelf")
    libraries = sorted((artifact_path / "build").glob("*/*.so"))
    assert libraries
    for library in libraries:
        output = subprocess.check_output([readelf, "-W", "-d", "--dyn-syms", library], text=True)
        for line in output.splitlines():
            if "(NEEDED)" in line:
                assert "libcusolver" not in line, line
            # PyTorch helpers may contain "cusolver" in their mangled names.
            fields = line.split()
            if len(fields) >= 8 and fields[6] == "UND":
                assert not fields[7].startswith("cusolver"), line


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
if sys.argv[2] == "hub":
    from kernels import get_local_kernel

    first = get_local_kernel(Path(sys.argv[1])).eigh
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


@pytest.mark.cuda
def test_hub_artifact_uses_pytorch_cusolver_when_loaded_lazily(run_artifact, strict_gpu_ci):
    if not (Path(torch.__file__).parent / "lib" / "libtorch_cuda_linalg.so").is_file():
        pytest.skip("This PyTorch build links cuSOLVER into libtorch_cuda.so")
    # The parent's loader settings must not stand in for PyTorch's own lookup.
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "LD_PRELOAD")}

    def run(first):
        stdout = run_artifact(_LAZY_CUSOLVER_SCRIPT, first, env=env)
        return json.loads(stdout.strip().splitlines()[-1])

    # PyTorch loads cuSOLVER through its linalg library on first use.
    pytorch = run("torch")
    if pytorch["before"]:
        message = f"PyTorch loaded cuSOLVER before its first eigh: {pytorch['before']}"
        if strict_gpu_ci:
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


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_public_prebuilt_eigh_and_eigvalsh(active_artifact, dtype):
    assert active_artifact.__all__ == ["eigh", "eigvalsh"]
    matrices = make_spd(2, 3, n=6, dtype=dtype, seed=42)
    with EighCalls() as calls:
        eigenvalues, eigenvectors = K.eigh(matrices)
        with torch.no_grad():
            vals_only = K.eigvalsh(matrices)
    assert calls.ops == ["eigh", "eigvalsh"]
    ref = torch.linalg.eigvalsh(matrices)
    assert_close(eigenvalues, ref)
    assert_close(vals_only, ref)
    assert_close((eigenvectors * eigenvalues.unsqueeze(-2)) @ eigenvectors.mT, matrices)

    # Grad-enabled eigvalsh routes through eigh so backward has eigenvectors.
    xg = matrices.clone().requires_grad_(True)
    with EighCalls() as grad_calls:
        K.eigvalsh(xg).sin().sum().backward()
    assert grad_calls.ops == ["eigh"]
    xref = matrices.clone().requires_grad_(True)
    torch.linalg.eigvalsh(xref).sin().sum().backward()
    assert_close(xg.grad, xref.grad)


@pytest.mark.cuda
def test_public_eigh_autograd_and_autocast(active_artifact, capture_graph, sync_free):
    X = make_spd(2, seed=11)

    def f(Z):
        Z = 0.5 * (Z + Z.mT)
        S, U = K.eigh(Z)
        return (U * S.sin().unsqueeze(-2)) @ U.mT

    with EighCalls() as calls:
        assert torch.autograd.gradcheck(f, (X.clone().requires_grad_(True),), eps=1e-6, atol=1e-6)
    assert set(calls.ops) == {"eigh"}

    eye = torch.eye(5, device="cuda", dtype=torch.float64).unsqueeze(0).requires_grad_(True)
    S, U = K.eigh(eye)
    (S.sum() + (U * torch.arange(1, 6, device="cuda", dtype=torch.float64)).sum()).backward()
    assert torch.isfinite(eye.grad).all()

    Xh = X.to(torch.bfloat16).requires_grad_(True)
    with EighCalls() as ac, torch.autocast("cuda", dtype=torch.bfloat16):
        Sh, Uh = K.eigh(Xh)
        ((Uh * Sh.sin().unsqueeze(-2)) @ Uh.mT).sum().backward()
    assert ac.ops == ["eigh"]
    assert Sh.dtype == Uh.dtype == torch.float32 and torch.isfinite(Xh.grad).all()

    # Compiled backward, sync-free check, and CUDAGraph replay (backward + NOVECTOR).
    xc, xref = X.clone().requires_grad_(True), X.clone().requires_grad_(True)
    torch.compile(f, fullgraph=True)(xc).sum().backward()
    f(xref).sum().backward()
    assert_close(xc.grad, xref.grad)

    buf = X.clone().requires_grad_(True)

    def graph_body():
        buf.grad = None
        f(buf).sum().backward()
        with torch.no_grad():
            return K.eigvalsh(buf)

    with sync_free():
        graph_body()
    calls = EighCalls()
    graph, vals_out = capture_graph(graph_body, capture_ctx=calls)
    assert calls.ops == ["eigh", "eigvalsh"]
    X2 = make_spd(2, seed=12)
    buf.detach().copy_(X2)
    graph.replay()
    f(X2.requires_grad_()).sum().backward()
    assert_close(vals_out, torch.linalg.eigvalsh(X2.detach()))
    assert_close(buf.grad, X2.grad)


@pytest.mark.cuda
# PyTorch 2.16 initializes forward AD by scripting its own JVP decompositions.
@pytest.mark.filterwarnings(
    r"ignore:`torch\.jit\.script` is deprecated:FutureWarning:"
    r"torch\.(_decomp\.decompositions_for_jvp|jit\._recursive)$"
)
def test_public_eigh_fallbacks(artifact):
    diagonal = torch.diag(torch.tensor([1.0, 2.0, 3.0], device="cuda"))
    cpu = diagonal.cpu()
    for fn, ref in (
        (artifact.eigh, torch.linalg.eigh),
        (artifact.eigvalsh, torch.linalg.eigvalsh),
    ):
        expected_cpu = ref(cpu)
        expected_upper = ref(diagonal, UPLO="U")
        with EighCalls() as calls:
            assert_close(fn(cpu), expected_cpu)
            assert_close(fn(diagonal, UPLO="U"), expected_upper)
            _, tangent = torch.func.jvp(fn, (diagonal,), (torch.ones_like(diagonal),))
            values = tangent[0] if isinstance(tangent, tuple) else tangent
            assert_close(values, diagonal.new_ones(3))
        assert set(calls.ops) == {"aten"}


@pytest.mark.cuda
def test_public_eigh_compiles_with_data_dependent_batch(active_artifact):
    matrices = make_spd(3, seed=7)

    @torch.compile(fullgraph=True)
    def solve(x, mask):
        selected = x[mask]
        return K.eigh(selected), K.eigvalsh(selected)

    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True), torch.no_grad():
        for size in (0, 1, 2):
            mask = torch.arange(3, device="cuda") < size
            (values, vectors), values_only = solve(matrices, mask)
            ref, basis = active_artifact.eigh(matrices[mask])
            assert_close(values, ref)
            assert_close(values_only, ref)
            assert vectors.stride() == basis.stride()
            assert_close((vectors * values.unsqueeze(-2)) @ vectors.mT, matrices[mask])


@pytest.mark.cuda
def test_spdnet_training_with_prebuilt_backend(artifact, capture_graph):
    torch.manual_seed(42)
    stock = SPDNet(n_chans=8, n_outputs=4, subspacedim=6).cuda().train()
    K.sync_free_cayley(stock, force_cusolver_lu=True)
    inputs = torch.randn(16, 8, 128, device="cuda")
    targets = torch.arange(16, device="cuda") % 4

    def step(model):
        model.zero_grad(set_to_none=True)
        logits = model(inputs)
        torch.nn.functional.cross_entropy(logits, targets).backward()
        return logits.detach(), [p.grad for p in model.parameters()]

    # zero_grad(set_to_none=True) keeps each run's gradient tensors independent.
    expected = step(stock)
    compiled_ops = []

    def check_graph(gm, example_inputs):
        from torch._inductor.compile_fx import compile_fx

        for module in gm.modules():
            if isinstance(module, torch.fx.GraphModule):
                compiled_ops.extend(str(node.target) for node in module.graph.nodes)
        return compile_fx(gm, example_inputs)

    with K.use_backend(hub_kernel=artifact):
        with EighCalls() as eager:
            output = step(stock)
        # ReEig and LogEig must each dispatch once to the Hub solver.
        assert eager.ops == ["eigh", "eigh"]
        assert_close(output, expected, atol=1e-4, rtol=1e-4)

        compiled = torch.compile(stock, backend=check_graph, fullgraph=True)
        assert_close(step(compiled), expected, atol=1e-4, rtol=1e-4)
        assert sum(op.startswith("_spdlearn_kernel_") and ".eigh" in op for op in compiled_ops) == 2
        assert not any("linalg_eigh" in op for op in compiled_ops)

        calls = EighCalls()
        graph, output = capture_graph(lambda: step(stock), capture_ctx=calls)
        assert calls.ops == ["eigh", "eigh"]
        # Change the batch in place so replay reads new data at the captured address.
        inputs.normal_()
        graph.replay()

    replay_expected = step(stock)
    assert not torch.allclose(replay_expected[0], expected[0])
    assert_close(output, replay_expected, atol=1e-4, rtol=1e-4)


@pytest.mark.cuda
def test_hub_training_loads_without_nvcc_or_jit_cache(run_artifact, tmp_path):
    jit_cache = tmp_path / "torch_extensions"
    env = dict(
        os.environ, PATH=str(tmp_path), TORCH_EXTENSIONS_DIR=str(jit_cache), HF_HUB_OFFLINE="1"
    )
    for var in ("CUDA_HOME", "CUDA_PATH", "PYTORCH_NVCC", "LD_LIBRARY_PATH"):
        env.pop(var, None)

    script = """
import shutil
import sys
from pathlib import Path
from unittest.mock import Mock

import torch
from kernels import get_local_kernel
from spd_learn.models import SPDNet

from spdlearn_kernel import _ext, use_backend

assert shutil.which("nvcc") is None
_ext.load = Mock(side_effect=AssertionError("Unexpected JIT build"))
artifact = get_local_kernel(Path(sys.argv[1]))
model = SPDNet(n_chans=8, n_outputs=4, subspacedim=6).cuda().train()
inputs = torch.randn(8, 8, 64, device="cuda")
targets = torch.arange(8, device="cuda") % 4
with use_backend(hub_kernel=artifact):
    loss = torch.nn.functional.cross_entropy(model(inputs), targets)
    loss.backward()
assert torch.isfinite(loss)
"""
    run_artifact(script, env=env)
    assert not jit_cache.exists() or not any(jit_cache.iterdir())
