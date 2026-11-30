from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

_CSRC = Path(__file__).parent / "csrc"


def _build_dir() -> str | None:
    env_dir = os.environ.get("SPDLEARN_KERNEL_BUILD")
    if env_dir:
        Path(env_dir).mkdir(parents=True, exist_ok=True)
        return env_dir
    return None


@lru_cache(maxsize=1)
def load():
    import torch
    from torch.utils.cpp_extension import load as _load

    if not torch.cuda.is_available():
        raise RuntimeError("spdlearn_kernel CUDA extension needs a CUDA device")
    return _load(
        name="spdlearn_kernel_cusolver",
        sources=[str(_CSRC / "cusolver.cu")],
        build_directory=_build_dir(),
        extra_cuda_cflags=["-O3", "-lineinfo"],
        extra_cflags=["-O3"],
        extra_ldflags=["-lcusolver"],
        verbose=bool(os.environ.get("SPDLEARN_KERNEL_VERBOSE")),
    )
