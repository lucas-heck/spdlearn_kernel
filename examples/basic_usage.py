#!/usr/bin/env python
"""Minimal usage example for spdlearn_kernel: eigh, eigvalsh, and SPD Learn integration."""

from __future__ import annotations

import json

import torch
from spd_learn.models import SPDNet

import spdlearn_kernel as kernel


def main() -> None:
    print(
        "Runtime info:",
        json.dumps(kernel.runtime_info(load_extension=torch.cuda.is_available()), indent=2),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Direct batched symmetric eigendecomposition (falls back to PyTorch on CPU).
    A = torch.randn(16, 22, 22, device=device, dtype=torch.float32)
    X = A @ A.mT + 1e-2 * torch.eye(22, device=device, dtype=torch.float32)

    eigenvalues, eigenvectors = kernel.eigh(X)
    recon = (eigenvectors * eigenvalues.unsqueeze(-2)) @ eigenvectors.mT
    print(f"eigh max reconstruction error ({device}): {(recon - X).abs().max().item():.2e}")

    # 2. Eigenvalues-only inference uses CUSOLVER_EIG_MODE_NOVECTOR under no_grad.
    with torch.no_grad():
        vals_only = kernel.eigvalsh(X)
    print(f"eigvalsh max diff vs eigh: {(vals_only - eigenvalues).abs().max().item():.2e}")

    # 3. Drop-in SPD Learn model acceleration.
    model = SPDNet(input_type="raw", n_chans=22, subspacedim=16, n_outputs=4).to(device)
    model = kernel.patch_model(model, force_cusolver_lu=True)

    eeg = torch.randn(8, 22, 250, device=device)
    with kernel.use_backend():
        logits = model(eeg)
    print(f"SPDNet output shape: {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
