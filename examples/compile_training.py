#!/usr/bin/env python
"""Multi-seed training with torch.compile + spdlearn_kernel, compiling only once.

Compilation takes seconds, so it pays off when the compiled model is reused across many
runs in one process. Each run resets the weights and optimizer state in place, which
keeps every tensor at the same address, so nothing recompiles after the first run.
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from spd_learn.models import CorNet
from torch.utils.data import DataLoader, TensorDataset

import spdlearn_kernel as kernel


def make_model(seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    return kernel.patch_model(CorNet(n_chans=22, n_outputs=4).cuda())


def main() -> None:
    g = torch.Generator().manual_seed(0)
    data = TensorDataset(torch.randn(300, 22, 250, generator=g), torch.randint(0, 4, (300,)))
    # drop_last=True keeps every batch the same shape, so no recompiles for a tail batch.
    loader = DataLoader(data, batch_size=32, shuffle=True, drop_last=True, pin_memory=True)

    model = make_model(seed=0)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=torch.tensor(1e-3, device="cuda"),  # a tensor, so changing it never recompiles
        capturable=True,
    )

    # Under torch.compile, pick cuSOLVER globally for the Cayley layers' linalg.solve
    # (patch_model's force_cusolver_lu is skipped while compiling).
    torch.backends.cuda.preferred_linalg_library("cusolver")
    compiled_model = torch.compile(model, mode="reduce-overhead")
    compiled_step = torch.compile(optimizer.step, mode="reduce-overhead")

    with kernel.use_backend():
        for seed in range(3):
            # Reset in place: same tensors, so the compiled code and CUDA graphs stay valid.
            model.load_state_dict(make_model(seed).state_dict())
            for p in model.parameters():
                p.grad = None  # never zero_() gradients owned by compiled CUDA graphs
                if state := optimizer.state.get(p):
                    for value in state.values():
                        value.zero_()

            torch.cuda.synchronize()
            start = time.perf_counter()
            for _epoch in range(10):
                for x, y in loader:
                    torch.compiler.cudagraph_mark_step_begin()
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(compiled_model(x.cuda()), y.cuda())
                    loss.backward()
                    compiled_step()
            torch.cuda.synchronize()
            print(f"run {seed}: {time.perf_counter() - start:.2f}s, final loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
