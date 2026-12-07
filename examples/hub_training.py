"""Train SPDNet with a local prebuilt eigensolver or an immutable Hub revision."""

import argparse
import re
from pathlib import Path

import torch
from kernels import get_kernel, get_local_kernel
from spd_learn.models import SPDNet
from torch.nn.functional import cross_entropy

from spdlearn_kernel import sync_free_cayley, use_backend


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
        help="Execution mode",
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
    model = SPDNet(n_chans=8, n_outputs=4, subspacedim=6).cuda().train()
    inputs = torch.randn(16, 8, 128, device="cuda")
    targets = torch.arange(16, device="cuda") % 4

    with use_backend(hub_kernel=artifact):
        print(f"Using prebuilt cuSOLVER eigh from {source_id}")
        if args.mode == "cuda-graph":
            sync_free_cayley(model, force_cusolver_lu=True)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

            def step():
                optimizer.zero_grad(set_to_none=False)
                loss = cross_entropy(model(inputs), targets)
                loss.backward()
                optimizer.step()
                return loss

            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    step()
            torch.cuda.current_stream().wait_stream(side)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                static_loss = step()
            torch.cuda.current_stream().wait_stream(side)
            for idx in range(1, 4):
                graph.replay()
                torch.cuda.synchronize()
                print(f"step {idx} loss {static_loss.item():.6f}")
            return

        forward_fn = torch.compile(model, fullgraph=True) if args.mode == "compile" else model
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
        for idx in range(1, 4):
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(forward_fn(inputs), targets)
            loss.backward()
            optimizer.step()
            print(f"step {idx} loss {loss.item():.6f}")


if __name__ == "__main__":
    main()
