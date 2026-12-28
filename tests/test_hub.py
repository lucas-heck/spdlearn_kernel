"""Hub loading and standalone eigensolver dispatch."""

import re
import subprocess
import sys
from unittest.mock import Mock

import kernels
import pytest
import torch
from spd_learn.functional import (
    dispatch_spectral,
    get_spectral_backend,
    set_spectral_backend,
    spectral_backend,
)
from torch.testing import assert_close

import spdlearn_kernel as K
from spdlearn_kernel import _ext


@pytest.fixture
def loader(monkeypatch):
    fetch = Mock(return_value=torch.linalg)
    monkeypatch.setattr(kernels, "get_kernel", fetch)
    original = get_spectral_backend()
    K.load_hub_kernel.cache_clear()
    try:
        yield fetch
    finally:
        K.load_hub_kernel.cache_clear()
        set_spectral_backend(original)


def test_hub_loader_is_opt_in_and_pinned(loader):
    with K.use_backend():
        K.eigh(torch.eye(2))
    loader.assert_not_called()

    with K.use_backend(hub_kernel=True):
        assert K.load_hub_kernel() is torch.linalg
    repo = "spdlearn/spdlearn-kernel"
    revision = loader.call_args.kwargs["revision"]
    loader.assert_called_once_with(repo, revision=revision, trust_remote_code=[repo])
    assert re.fullmatch("[0-9a-f]{40}", revision)


def test_hub_activation_and_nested_restore(loader):
    calls = []

    class Kernel:
        def eigh(self, x, UPLO="L"):
            calls.append(("eigh", UPLO))
            return torch.linalg.eigh(x, UPLO=UPLO)

        def eigvalsh(self, x, UPLO="L"):
            calls.append(("eigvalsh", UPLO))
            return torch.linalg.eigvalsh(x, UPLO=UPLO)

    loader.return_value = Kernel()
    x = torch.eye(2)
    default = K.enable(hub_kernel=True)
    K.eigh(x)
    with pytest.raises(RuntimeError, match="restore"):
        with K.use_backend(hub_kernel=False):
            K.eigh(x)
            with K.use_backend(hub_kernel=True):
                dispatch_spectral("eigh", x, UPLO="U")
            raise RuntimeError("restore")
    assert get_spectral_backend() is default
    K.eigvalsh(x)
    K.disable()
    assert get_spectral_backend() is None
    K.eigh(x)
    assert calls == [("eigh", "L"), ("eigh", "U"), ("eigvalsh", "L")]


def test_failed_activation_preserves_backend(loader):
    active = K.enable(hub_kernel=torch.linalg)
    with pytest.raises(ValueError, match="callable eigh"):
        K.enable(hub_kernel=object())
    with pytest.raises(ValueError):
        K.enable(solver="invalid", hub_kernel=True)
    loader.assert_not_called()
    loader.side_effect = RuntimeError("no compatible variant")
    with pytest.raises(RuntimeError, match="no compatible variant"):
        K.enable(hub_kernel=True)
    assert get_spectral_backend() is active


def test_eigh_only_and_unrelated_backends():
    calls = []

    class EighOnly:
        def matrix_log(self, x):
            pytest.fail("Unrelated artifact operations must stay private")

        def eigh(self, x, UPLO="L"):
            calls.append(UPLO)
            return torch.linalg.eigh(x, UPLO=UPLO)

    x = torch.eye(2)
    with K.use_backend(hub_kernel=EighOnly()):
        assert dispatch_spectral("matrix_log", x) is NotImplemented
        assert dispatch_spectral("eigvalsh", x) is NotImplemented
        assert_close(K.eigvalsh(x), x.diag())
    with spectral_backend(EighOnly()):
        K.eigh(x)
    assert calls == ["L"]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_declined_operations(device, monkeypatch):
    class DecliningKernel:
        def eigh(self, x, UPLO="L"):
            return NotImplemented

        eigvalsh = eigh

    monkeypatch.setattr(_ext, "load", lambda: pytest.fail("Unexpected JIT build"))
    x = torch.eye(2, device=device)
    with K.use_backend(hub_kernel=DecliningKernel()):
        for solve in (K.eigh, K.eigvalsh):
            with pytest.raises(ValueError, match="cuSOLVER"):
                solve(x, solver="cusolver")
        assert_close(K.eigh(x), torch.linalg.eigh(x))
        monkeypatch.setattr(torch.linalg, "eigh", lambda *a, **kw: pytest.fail("Unexpected eigh"))
        assert_close(K.eigvalsh(x), x.diag())


@pytest.mark.cuda
def test_solver_selection_and_explicit_local_calls(monkeypatch):
    class Kernel:
        eigh = staticmethod(torch.linalg.eigh)

        def eigvalsh(self, x, UPLO="L"):
            return NotImplemented

    x = torch.eye(2, device="cuda")
    monkeypatch.setattr(_ext, "load", Mock(side_effect=RuntimeError("local extension requested")))
    with K.use_backend(hub_kernel=Kernel()):
        assert_close(K.eigvalsh(x, solver="cusolver"), x.diag())
        for solve in (K.cusolver_eigh, K.cusolver_eigvalsh):
            with pytest.raises(RuntimeError, match="local extension requested"):
                solve(x)


def test_standalone_does_not_import_spd_learn():
    script = """
import sys
import torch
import spdlearn_kernel as K

K.eigh(torch.eye(2))
K.eigvalsh(torch.eye(2))
assert "spd_learn" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)
