from __future__ import annotations

import os
import re
import shlex
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

_CSRC = Path(__file__).parent / "csrc"

MIN_TORCH_VERSION = (2, 8)
MIN_CUSOLVER_VERSION = (11, 7, 1)  # Introduced in CUDA 12.6 Update 2


def _build_dir() -> str | None:
    env_dir = os.environ.get("SPDLEARN_KERNEL_BUILD")
    if env_dir:
        Path(env_dir).mkdir(parents=True, exist_ok=True)
        return env_dir
    return None


def _parse_version_tuple(version_str: str | None) -> tuple[int, ...] | None:
    if not version_str:
        return None
    match = re.match(r"^(\d+)\.(\d+)(?:\.(\d+))?", version_str.strip())
    if not match:
        return None
    parts = [int(match.group(1)), int(match.group(2))]
    if match.group(3) is not None:
        parts.append(int(match.group(3)))
    return tuple(parts)


def _detect_nvcc_version() -> str | None:
    from torch.utils.cpp_extension import CUDA_HOME

    # Match the compiler command torch writes to build.ninja, including wrappers.
    override = os.environ.get("PYTORCH_NVCC")
    if override is None and CUDA_HOME is None:
        return None
    try:
        command = shlex.split(override) if override is not None else [f"{CUDA_HOME}/bin/nvcc"]
        out = subprocess.check_output([*command, "--version"], text=True, stderr=subprocess.STDOUT)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None
    match = re.search(r"release\s+(\d+\.\d+)(?:,\s*V(\d+\.\d+\.\d+))?", out)
    if not match:
        return None
    return match.group(2) or match.group(1)


def _format_compat_hint(torch_mod: Any, exc: BaseException) -> str:
    nvcc_ver = _detect_nvcc_version() or "not found"
    torch_ver = getattr(torch_mod, "__version__", "unknown")
    torch_cuda = getattr(torch_mod.version, "cuda", None) or "none"
    return (
        f"Failed to build or load spdlearn_kernel CUDA extension: {exc}\n"
        f"Detected environment: PyTorch={torch_ver} (torch.version.cuda={torch_cuda}), "
        f"nvcc={nvcc_ver}.\n"
        f"Requirements: Linux, PyTorch >= {MIN_TORCH_VERSION[0]}.{MIN_TORCH_VERSION[1]}, "
        f"CUDA Toolkit >= 12.6 Update 2, and a PyTorch CUDA wheel bundling "
        f"libcusolver >= {'.'.join(map(str, MIN_CUSOLVER_VERSION))} "
        f"(note: PyTorch loads its own bundled libcusolver at runtime, which must "
        f"provide cusolverDnXsyevBatched). See README.md for requirements."
    )


def _build_extension(*, require_cuda_device: bool = True):
    import torch
    from torch.utils.cpp_extension import load as _load

    if require_cuda_device and not torch.cuda.is_available():
        raise RuntimeError("spdlearn_kernel CUDA extension needs a CUDA device")

    torch_ver = _parse_version_tuple(torch.__version__)
    if torch_ver is not None and torch_ver[:2] < MIN_TORCH_VERSION:
        raise RuntimeError(
            f"spdlearn_kernel requires PyTorch >= {MIN_TORCH_VERSION[0]}.{MIN_TORCH_VERSION[1]} "
            f"(found {torch.__version__})."
        )

    try:
        mod = _load(
            name="spdlearn_kernel_cusolver",
            sources=[str(_CSRC / "cusolver.cu"), str(_CSRC / "packing.cu")],
            build_directory=_build_dir(),
            extra_cuda_cflags=["-O3", "-lineinfo"],
            extra_cflags=["-O3"],
            extra_ldflags=["-lcusolver"],
            verbose=bool(os.environ.get("SPDLEARN_KERNEL_VERBOSE")),
        )
    except Exception as exc:
        raise RuntimeError(_format_compat_hint(torch, exc)) from exc

    if require_cuda_device:
        ver = tuple(mod.cusolver_version())
        if ver < MIN_CUSOLVER_VERSION:
            raise RuntimeError(
                f"Loaded libcusolver version {'.'.join(map(str, ver))} is older than the "
                f"minimum required {'.'.join(map(str, MIN_CUSOLVER_VERSION))} "
                f"(CUDA 12.6 Update 2) for cusolverDnXsyevBatched. "
                f"Upgrade your PyTorch CUDA wheel (e.g. cu126/cu128/cu132)."
            )
    return mod


@lru_cache(maxsize=1)
def load():
    return _build_extension(require_cuda_device=True)


def build_only():
    """Compile and import the extension without requiring a live CUDA device.

    Intended for CPU-only CI build-matrix jobs running inside ``nvidia/cuda:*-devel``
    containers with ``TORCH_CUDA_ARCH_LIST`` set.
    """
    return _build_extension(require_cuda_device=False)


def runtime_info(*, load_extension: bool = False) -> dict[str, Any]:
    """Return structured CUDA, PyTorch, and cuSOLVER runtime compatibility details."""
    import torch

    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "nvcc_version": _detect_nvcc_version(),
        "cusolver_version": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device_name"] = props.name
        info["compute_capability"] = f"{props.major}.{props.minor}"
    if load_extension and torch.cuda.is_available():
        mod = load()
        info["cusolver_version"] = ".".join(map(str, mod.cusolver_version()))
    return info
