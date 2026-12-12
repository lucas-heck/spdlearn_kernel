"""One packing contract for the JIT and standalone Hub kernels."""

from functools import partial

import pytest
import spd_learn.functional as ref
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import spdlearn_kernel as K


@pytest.fixture(params=["jit", "hub"])
def api(request):
    return K if request.param == "jit" else request.getfixturevalue("artifact")


def _value_grad(fn, x, grad):
    x = x.detach().requires_grad_()
    y = fn(x)
    return y.detach(), torch.autograd.grad(y, x, grad)[0]


def test_validation_and_cpu_fallback():
    for shape in [(3,), (2, 3)]:
        with pytest.raises(ValueError, match="square matrices"):
            K.sym_to_upper(torch.randn(shape))
    with pytest.raises(ValueError, match="ndim >= 1"):
        K.vec_to_sym(torch.tensor(1.0))
    with pytest.raises(ValueError, match="triangular number"):
        K.vec_to_sym(torch.randn(2, 5))

    x, v = torch.randn(2, 4, 4, dtype=torch.float64), torch.randn(2, 10, dtype=torch.float64)
    for name, inp, grad in [("sym_to_upper", x, v), ("vec_to_sym", v, x)]:
        expected = _value_grad(getattr(ref, name), inp, grad)
        with K.use_backend():
            assert ref.dispatch_spectral(name, inp) is NotImplemented
            torch.testing.assert_close(
                _value_grad(getattr(K, name), inp, grad), expected, rtol=0, atol=0
            )


@pytest.mark.cuda
@pytest.mark.parametrize(
    "dtype,tol",
    [(torch.float16, 1e-3), (torch.bfloat16, 1e-2), (torch.float32, 1e-6), (torch.float64, 1e-12)],
)
@pytest.mark.parametrize("upper", [True, False])
@pytest.mark.parametrize("preserve_norm", [True, False])
def test_values_gradients_and_roundtrip(api, dtype, tol, upper, preserve_norm):
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(2, 3, 7, 7, device="cuda", dtype=dtype, generator=gen).mT
    v = torch.randn(2, 3, 28, device="cuda", dtype=dtype, generator=gen)
    options = dict(upper=upper, preserve_norm=preserve_norm)
    for name, inp, grad in [("sym_to_upper", x, v), ("vec_to_sym", v, x)]:
        actual = _value_grad(partial(getattr(api, name), **options), inp, grad)
        expected = _value_grad(partial(getattr(ref, name), **options), inp, grad)
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

    sym = (x + x.mT) * 0.5
    packed = api.sym_to_upper(sym, **options)
    if preserve_norm:
        torch.testing.assert_close(
            packed.double().norm(dim=-1), sym.double().norm(dim=(-2, -1)), rtol=tol, atol=tol
        )
    torch.testing.assert_close(api.vec_to_sym(packed, **options), sym, rtol=tol, atol=tol)


@pytest.mark.cuda
@pytest.mark.parametrize("name,shape", [("sym_to_upper", (2, 4, 4)), ("vec_to_sym", (2, 10))])
def test_derivatives(api, name, shape):
    fn, reference = getattr(api, name), getattr(ref, name)
    x = torch.randn(shape, device="cuda", dtype=torch.double, requires_grad=True)
    for flag in (True, False):
        op = partial(fn, preserve_norm=flag, upper=flag)
        assert torch.autograd.gradcheck(op, (x,))
        assert torch.autograd.gradgradcheck(op, (x,))

    inputs, tangents = (x.detach(),), (torch.randn_like(x),)
    torch.testing.assert_close(
        torch.func.jvp(fn, inputs, tangents), torch.func.jvp(reference, inputs, tangents)
    )
    g = torch.randn_like(reference(x))
    expected = _value_grad(reference, x, g)[1]
    with K.use_backend(hub_kernel=None if api is K else api):
        actual = torch.func.grad(lambda t: (fn(t) * g).sum())(x)
        torch.testing.assert_close(actual, expected)


@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(5, 5), (2, 1, 1), (2, 0, 0), (0, 4, 4)])
def test_edge_shapes(api, shape):
    x = torch.randn(shape, device="cuda", requires_grad=True)
    v = api.sym_to_upper(x)
    n = shape[-1]
    assert v.shape == (*shape[:-2], n * (n + 1) // 2)
    y = api.vec_to_sym(v)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad.shape == shape


@pytest.mark.cuda
def test_mirrored_backward_avoids_fp16_overflow(api):
    big = 0.65 * torch.finfo(torch.float16).max
    g = torch.tensor([[0, big], [big, 0]], device="cuda", dtype=torch.float16)
    _, grad = _value_grad(api.vec_to_sym, g.new_zeros(3), g)
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad[1].float(), g[0, 1].float() * 2**0.5, rtol=1e-3, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("name", ["sym_to_upper", "vec_to_sym"])
def test_dynamic_shapes(api, name):
    from torch._dynamo.testing import CompileCounter

    counter = CompileCounter()
    compiled = torch.compile(getattr(api, name), backend=counter, fullgraph=True, dynamic=True)
    for b, n in [(8, 12), (4, 6), (2, 9)]:
        x = torch.randn(b, n, n, device="cuda")
        v = torch.randn(b, n * (n + 1) // 2, device="cuda")
        inp, grad = (x, v) if name == "sym_to_upper" else (v, x)
        torch.testing.assert_close(
            _value_grad(compiled, inp, grad), _value_grad(getattr(ref, name), inp, grad)
        )
    assert counter.frame_count == 1


@pytest.mark.cuda
def test_dispatch_and_replay(api, capture_graph, sync_free):
    calls = []
    namespace = "spdlearn_kernel." if api is K else "_spdlearn_kernel_"

    class Log(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if str(func).startswith(namespace):
                calls.append(str(func).split(".")[1])
            return func(*args, **(kwargs or {}))

    x = torch.randn(8, 12, 12, device="cuda", requires_grad=True)
    g = torch.randn_like(x)

    def step():
        v = ref.dispatch_spectral("sym_to_upper", x)
        y = ref.dispatch_spectral("vec_to_sym", v)
        return y.detach(), torch.autograd.grad(y, x, g)[0]

    def roundtrip(t):
        return ref.vec_to_sym(ref.sym_to_upper(t))

    expected = _value_grad(roundtrip, x, g)
    with K.use_backend(hub_kernel=None if api is K else api):
        with Log():
            actual = step()
        assert calls == ["pack_triangle", "unpack_triangle"] * 2
        torch.testing.assert_close(actual, expected)

        graph, replayed = capture_graph(step, capture_ctx=sync_free())
        with torch.no_grad():
            x.normal_()
            g.normal_()
        with sync_free():
            graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(replayed, step(), rtol=0, atol=0)
