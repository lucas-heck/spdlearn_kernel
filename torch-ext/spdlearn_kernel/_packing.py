"""Triangle operations shared by the JIT extension and standalone Hub build."""

import math

import torch
from torch import Tensor

from ._ops import ops

_pack = ops.pack_triangle.default
_unpack = ops.unpack_triangle.default


def supported(x: Tensor) -> bool:
    # Reverse transforms need native autograd. Plain vmap can still use CUDA.
    return (
        x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and not (x.requires_grad and torch._C._are_functorch_transforms_active())
        and torch.autograd.forward_ad.unpack_dual(x).tangent is None
    )


@torch.library.register_fake(_pack)
def _fake_pack(X, preserve_norm, upper, mirror):
    batch, n, _ = X.shape
    return X.new_empty((batch, n * (n + 1) // 2))


@torch.library.register_fake(_unpack)
def _fake_unpack(vec, n, preserve_norm, upper, mirror):
    return vec.new_empty((vec.shape[0], n, n))


# Each operator's adjoint is the other one with the same flags.
# mirror selects whether the reflected entry contributes to the gradient.
def _setup_pack(ctx, inputs, output):
    X, *flags = inputs
    ctx.args = (X.shape[-1], *flags)


def _setup_unpack(ctx, inputs, output):
    ctx.args = inputs[2:]


def _pack_backward(ctx, grad):
    return _unpack(grad, *ctx.args), None, None, None


def _unpack_backward(ctx, grad):
    return _pack(grad, *ctx.args), None, None, None, None


torch.library.register_autograd(_pack, _pack_backward, setup_context=_setup_pack)
torch.library.register_autograd(_unpack, _unpack_backward, setup_context=_setup_unpack)


def sym_to_upper(X: Tensor, preserve_norm: bool = True, upper: bool = True) -> Tensor:
    """Pack a square matrix's chosen triangle, optionally preserving its symmetric norm."""
    if X.ndim < 2 or X.shape[-1] != X.shape[-2]:
        raise ValueError(f"sym_to_upper: expected square matrices, got {tuple(X.shape)}")
    if not supported(X):
        from spd_learn.functional import sym_to_upper as reference

        return reference(X, preserve_norm=preserve_norm, upper=upper)
    batch, n = X.shape[:-2], X.shape[-1]
    vec = _pack(X.reshape(math.prod(batch), n, n), preserve_norm, upper, False)
    return vec.reshape(*batch, n * (n + 1) // 2)


def vec_to_sym(x_vec: Tensor, preserve_norm: bool = True, upper: bool = True) -> Tensor:
    """Unpack a triangular vector and mirror its off-diagonal entries."""
    if x_vec.ndim < 1:
        raise ValueError("vec_to_sym: expected tensor with ndim >= 1")
    batch, m = x_vec.shape[:-1], x_vec.shape[-1]
    # math.sqrt traces through Dynamo for dynamic shapes.
    n = int((math.sqrt(1 + 8 * m) - 1) // 2)
    if n * (n + 1) // 2 != m:
        raise ValueError(f"vec_to_sym: last dimension {m} is not a triangular number")
    if not supported(x_vec):
        from spd_learn.functional import vec_to_sym as reference

        return reference(x_vec, preserve_norm=preserve_norm, upper=upper)
    matrix = _unpack(x_vec.reshape(math.prod(batch), m), n, preserve_norm, upper, True)
    return matrix.reshape(*batch, n, n)
