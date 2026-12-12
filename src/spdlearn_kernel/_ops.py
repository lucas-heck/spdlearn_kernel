"""JIT bindings with the same ops namespace interface as the generated Hub module."""

import torch
from torch import Tensor

from . import _ext


@torch.library.custom_op("spdlearn_kernel::pack_triangle", mutates_args=())
def _pack_triangle(X: Tensor, preserve_norm: bool, upper: bool, mirror: bool) -> Tensor:
    return _ext.load().pack_triangle(X, preserve_norm, upper, mirror)


@torch.library.custom_op("spdlearn_kernel::unpack_triangle", mutates_args=())
def _unpack_triangle(vec: Tensor, n: int, preserve_norm: bool, upper: bool, mirror: bool) -> Tensor:
    return _ext.load().unpack_triangle(vec, n, preserve_norm, upper, mirror)


ops = torch.ops.spdlearn_kernel
