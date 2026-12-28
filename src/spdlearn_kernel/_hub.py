"""Explicit access to the prebuilt cuSOLVER artifact."""

import sys
from functools import lru_cache
from types import ModuleType

HUB_REPO = "spdlearn/spdlearn-kernel"
# Published v0 binaries built from spdlearn_kernel 3ed46a0.
HUB_REVISION = "fd86ef517daa9ac92224ef1766159a333ec34d6a"


@lru_cache(maxsize=1)
def load_hub_kernel() -> ModuleType:
    """Download and execute the pinned Hub kernel, reusing it on subsequent calls."""
    from kernels import get_kernel

    return get_kernel(HUB_REPO, revision=HUB_REVISION, trust_remote_code=[HUB_REPO])


class _PrebuiltBackend:
    """Expose only allowlisted spectral ops (`eigh`, optional `eigvalsh`) from a prebuilt kernel.

    SPD Learn resolves every spectral op by attribute name on the active backend,
    so activating the loaded module directly would expose its whole namespace.
    """

    def __init__(self, kernel: ModuleType):
        eigh = getattr(kernel, "eigh", None)
        if not callable(eigh):
            raise ValueError("hub_kernel must export a callable eigh(X, UPLO=...)")
        # Store only allowlisted callables so no other attribute is dispatchable.
        self.eigh = eigh
        eigvalsh = getattr(kernel, "eigvalsh", None)
        if callable(eigvalsh):
            self.eigvalsh = eigvalsh


def active_prebuilt_backend() -> _PrebuiltBackend | None:
    """Only our prebuilt adapter redirects standalone calls away from local execution."""
    # Activation already imports SPD Learn. Standalone calls need not initialize it.
    functional = sys.modules.get("spd_learn.functional")
    if functional is None:
        return None
    backend = functional.get_spectral_backend()
    return backend if isinstance(backend, _PrebuiltBackend) else None
