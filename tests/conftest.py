"""Pytest configuration and shared fixtures for spdlearn_kernel tests."""

from __future__ import annotations

import gc
import os
from contextlib import contextmanager, nullcontext

# Keep TorchInductor in-process during pytest so cold torch.compile tests
# do not spawn os.cpu_count() Python+Triton worker subprocesses on <=16 GB hosts.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

CUDA = torch.cuda.is_available() and torch.version.cuda is not None
STRICT_GPU_CI = os.environ.get("SPDLEARN_KERNEL_STRICT_GPU_CI", "").lower() in (
    "1",
    "true",
    "yes",
)


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("cuda") is not None and not CUDA:
        if STRICT_GPU_CI:
            pytest.fail("SPDLEARN_KERNEL_STRICT_GPU_CI=1 requires an NVIDIA CUDA device")
        pytest.skip("needs NVIDIA CUDA")


@pytest.fixture(scope="session")
def strict_gpu_ci() -> bool:
    return STRICT_GPU_CI


@pytest.fixture
def sync_free():
    """Context manager that fails on any CUDA host-device synchronization."""

    @contextmanager
    def _guard():
        torch.cuda.synchronize()
        prev = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            yield
        finally:
            torch.cuda.set_sync_debug_mode(prev)

    return _guard


@pytest.fixture
def capture_graph():
    """Warm up on a side stream, capture a CUDA graph, and clean up graph pools on teardown."""
    captured = False

    def _capture(fn, *, warmup: int = 3, reset=None, capture_ctx=None, device: int | None = None):
        nonlocal captured
        captured = True
        dev_ctx = torch.cuda.device(device) if device is not None else nullcontext()
        with dev_ctx:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(warmup):
                    fn()
            torch.cuda.current_stream().wait_stream(side)
            if reset is not None:
                reset()
            graph = torch.cuda.CUDAGraph()
            extra = capture_ctx if capture_ctx is not None else nullcontext()
            with extra, torch.cuda.graph(graph, stream=side):
                out = fn()
            torch.cuda.current_stream().wait_stream(side)
            return graph, out

    yield _capture
    if captured and CUDA:
        gc.collect()
        torch.cuda.empty_cache()
