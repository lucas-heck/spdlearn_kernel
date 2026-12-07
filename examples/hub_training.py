"""Train SPDNet with a local prebuilt eigensolver or an immutable Hub revision."""

import argparse
import copy
import re
from pathlib import Path

import torch
from kernels import get_kernel, get_local_kernel
from spd_learn.models import SPDNet
from torch.nn.functional import cross_entropy

from spdlearn_kernel import sync_free_cayley, use_backend


def _train_steps(model, inputs, targets, *, steps=3, lr=0.02, run_fn=None):
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    losses = []
    last_logits = None
    last_grads = {}
    forward_fn = model if run_fn is None else run_fn
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = forward_fn(inputs)
        loss = cross_entropy(logits, targets)
        loss.backward()
        if not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
            raise RuntimeError("Missing or nonfinite parameter gradient")
        last_logits = logits.detach().clone()
        last_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
        optimizer.step()
        losses.append(loss.item())
    if all(torch.equal(initial[name], p) for name, p in model.named_parameters()):
        raise RuntimeError("The optimizer did not update model parameters")
    return losses, last_logits, last_grads


def _train_cuda_graph(model, inputs, targets, *, steps=3, lr=0.02):
    sync_free_cayley(model, force_cusolver_lu=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    static_inputs = inputs.clone()
    static_targets = targets.clone()

    def step():
        optimizer.zero_grad(set_to_none=False)
        logits = model(static_inputs)
        loss = cross_entropy(logits, static_targets)
        loss.backward()
        optimizer.step()
        return loss, logits

    # Warm up cuSOLVER/allocator on a side stream before capture, then reset weights.
    saved_state = copy.deepcopy(model.state_dict())
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(side)

    model.load_state_dict(saved_state)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        static_loss, static_logits = step()
    torch.cuda.current_stream().wait_stream(side)

    losses = []
    for _ in range(steps):
        graph.replay()
        torch.cuda.synchronize()
        losses.append(static_loss.item())
    if not all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()):
        raise RuntimeError("Missing or nonfinite parameter gradient after CUDA graph replay")
    if all(torch.equal(initial[name], p) for name, p in model.named_parameters()):
        raise RuntimeError("The optimizer did not update model parameters")
    last_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
    return losses, static_logits.detach().clone(), last_grads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--local", type=Path, help="Directory containing the HF build variants")
    source.add_argument("--repo", help="Trusted HF kernel repository ID")
    parser.add_argument("--revision", help="Full Hub commit SHA (required with --repo)")
    parser.add_argument(
        "--mode",
        choices=("eager", "compile", "cuda-graph"),
        default="eager",
        help="Execution mode to verify against stock SPD Learn",
    )
    args = parser.parse_args()
    if args.repo:
        if not re.fullmatch("[0-9a-f]{40}", args.revision or ""):
            parser.error("--repo requires --revision with a full 40-character commit SHA")
        artifact = get_kernel(args.repo, revision=args.revision, trust_remote_code=[args.repo])
        source_id = f"{args.repo}@{args.revision}"
    else:
        if args.revision:
            parser.error("--revision applies only to --repo")
        artifact = get_local_kernel(args.local)
        source_id = str(args.local)

    torch.manual_seed(42)
    stock_model = SPDNet(n_chans=8, n_outputs=4, subspacedim=6).cuda().train()
    model = copy.deepcopy(stock_model)

    # Synthetic EEG-shaped input (trials, channels, time samples), arbitrary units.
    inputs = torch.randn(16, 8, 128, device="cuda")
    targets = torch.arange(16, device="cuda") % 4

    stock_losses, stock_logits, stock_grads = _train_steps(stock_model, inputs, targets)
    with use_backend(hub_kernel=artifact):
        print(f"Using prebuilt cuSOLVER eigh from {source_id}")
        if args.mode == "compile":
            compiled = torch.compile(model, fullgraph=True)
            losses, logits, grads = _train_steps(model, inputs, targets, run_fn=compiled)
        elif args.mode == "cuda-graph":
            losses, logits, grads = _train_cuda_graph(model, inputs, targets)
        else:
            losses, logits, grads = _train_steps(model, inputs, targets)

    for idx, (loss_val, ref_val) in enumerate(zip(losses, stock_losses), start=1):
        print(f"step {idx} loss {loss_val:.6f} (stock {ref_val:.6f})")

    max_loss_diff = max(abs(a - b) for a, b in zip(losses, stock_losses))
    max_logit_diff = (logits - stock_logits).abs().max().item()
    max_grad_diff = max((grads[n] - stock_grads[n]).abs().max().item() for n in stock_grads)
    max_weight_diff = max(
        (p - p_ref).abs().max().item()
        for (_, p), (_, p_ref) in zip(model.named_parameters(), stock_model.named_parameters())
    )
    print(
        f"max_loss_diff={max_loss_diff:.2e} max_logit_diff={max_logit_diff:.2e} "
        f"max_grad_diff={max_grad_diff:.2e} max_weight_diff={max_weight_diff:.2e}"
    )
    torch.testing.assert_close(
        torch.tensor(losses), torch.tensor(stock_losses), atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(logits, stock_logits, atol=1e-4, rtol=1e-4)
    for name, ref_grad in stock_grads.items():
        torch.testing.assert_close(grads[name], ref_grad, atol=1e-4, rtol=1e-4)
    for (name, param), (_, ref_param) in zip(
        model.named_parameters(), stock_model.named_parameters()
    ):
        torch.testing.assert_close(param, ref_param, atol=1e-4, rtol=1e-4, msg=name)


if __name__ == "__main__":
    main()
