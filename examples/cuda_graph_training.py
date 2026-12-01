#!/usr/bin/env python
"""CUDA graph training with SPD Learn + spdlearn_kernel.

The kernel removes the host synchronizations from SPD Learn's spectral and Cayley
layers, so one whole training step (forward, backward, clipping, AdamW) can be captured
once and then replayed for every full batch. A non-divisible final batch runs eagerly.
"""

from __future__ import annotations

import copy
import math
import time

import torch
import torch.nn.functional as F
from spd_learn.models import CorNet
from torch.utils.data import DataLoader, TensorDataset

import spdlearn_kernel as kernel

BATCH, EPOCHS, LR = 32, 10, 1e-3


def capture(step, warmup: int = 3) -> torch.cuda.CUDAGraph:
    """Warm up ``step`` on a side stream, then record it into a CUDA graph."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(warmup):
            step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        step()
    torch.cuda.current_stream().wait_stream(side)
    return graph


def main() -> None:
    g = torch.Generator().manual_seed(0)
    train = TensorDataset(torch.randn(300, 22, 250, generator=g), torch.randint(0, 4, (300,)))
    val = TensorDataset(torch.randn(300, 22, 250, generator=g), torch.randint(0, 4, (300,)))
    # 300 is not divisible by 32: the last batch of each epoch runs eagerly.
    train_loader = DataLoader(train, batch_size=BATCH, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val, batch_size=BATCH, pin_memory=True)

    torch.manual_seed(0)
    model = kernel.patch_model(CorNet(n_chans=22, n_outputs=4).cuda(), force_cusolver_lu=True)
    # A GPU tensor learning rate: a Python float would be frozen into the captured graph.
    lr = torch.tensor(LR, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, capturable=True, foreach=True)

    static_x = torch.empty(BATCH, 22, 250, device="cuda")
    static_y = torch.empty(BATCH, dtype=torch.long, device="cuda")
    epoch_loss = torch.zeros((), device="cuda")  # summed on the GPU, read once per epoch

    def train_step(x: torch.Tensor, y: torch.Tensor) -> None:
        optimizer.zero_grad(set_to_none=False)  # keep the captured .grad buffers in place
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        # error_if_nonfinite=True would read the norm on the host (a sync).
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=False)
        optimizer.step()
        epoch_loss.add_(loss.detach() * y.shape[0])

    with kernel.use_backend():
        # Warmup and capture run real optimizer steps on the first batch; undo them after.
        initial = copy.deepcopy(model.state_dict())
        static_x.copy_(train.tensors[0][:BATCH])
        static_y.copy_(train.tensors[1][:BATCH])
        graph = capture(lambda: train_step(static_x, static_y))
        model.load_state_dict(initial)  # copies in place, so the graph stays valid
        for p in model.parameters():
            p.grad.zero_()
            for value in optimizer.state[p].values():
                value.zero_()

        start = time.perf_counter()
        for epoch in range(EPOCHS):
            lr.fill_(LR * 0.5 * (1 + math.cos(math.pi * epoch / EPOCHS)))  # in place
            model.train()
            epoch_loss.zero_()
            for x, y in train_loader:
                if len(y) == BATCH:
                    static_x.copy_(x, non_blocking=True)
                    static_y.copy_(y, non_blocking=True)
                    graph.replay()
                else:
                    train_step(x.cuda(non_blocking=True), y.cuda(non_blocking=True))

            model.eval()
            correct = torch.zeros((), dtype=torch.long, device="cuda")
            with torch.no_grad():
                for x, y in val_loader:
                    correct.add_((model(x.cuda()).argmax(-1) == y.cuda()).sum())
            print(
                f"epoch {epoch + 1:2d}: train loss {epoch_loss.item() / len(train):.4f}, "
                f"val acc {correct.item() / len(val):.3f}"
            )
        print(f"{EPOCHS} epochs in {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
