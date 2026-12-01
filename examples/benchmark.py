#!/usr/bin/env python
# Copyright (c) 2026, Lucas Heck and SPD Learn Developers.

"""Time spectral layers and model training steps in one process with CUDA events."""

from __future__ import annotations

import argparse
import copy
import math
import statistics

import spd_learn
import spd_learn.models as sm
import torch
import torch.nn.functional as F
from spd_learn.modules import LogEig, ReEig

DEFAULT_MODELS = (
    "CorNet,SPDNetAE,SPDResNet,DeepGeoCCA,GyroSPD,SPDNet,PhaseSPDNet,"
    "RCEEGNet,GyroAtt,SPNN,SPDMetaFormer,CorAtt,MAtt,EEGSPDNet,SSGCNet,TSMNet,GraphCSPNet,Green"
)
FILTER_BANK_MODELS = {"TensorCSPNet", "GraphCSPNet"}


def _random_spd(batch: int, n: int, dtype: torch.dtype, device: str = "cuda") -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn(batch, n, n, generator=g, dtype=torch.float64))
    logs = torch.rand(batch, n, generator=g, dtype=torch.float64) * math.log(1e3)
    s = torch.exp(logs - logs.amax(-1, keepdim=True))
    X = (Q * s.unsqueeze(-2)) @ Q.mT
    return (0.5 * (X + X.mT)).to(device=device, dtype=dtype)


def _synthetic_eeg(
    batch: int,
    n_chans: int,
    n_times: int,
    dtype: torch.dtype,
    *,
    n_freqs: int | None = None,
    device: str = "cuda",
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(0)
    mix = torch.randn(n_chans, n_chans, generator=g, dtype=torch.float64) / math.sqrt(n_chans)
    lead = (batch, n_freqs) if n_freqs is not None else (batch,)
    raw = torch.randn(*lead, n_chans, n_times, generator=g, dtype=torch.float64)
    x = mix @ raw
    x = x / x.std()
    return x.to(device=device, dtype=dtype)


def _logits_of(output):
    return output[0] if isinstance(output, (tuple, list)) else output


def _build_model(
    name: str, n_chans: int, n_outputs: int, n_freqs: int, sfreq: int, x_init: torch.Tensor
):
    kwargs: dict[str, int] = {"n_chans": n_chans, "n_outputs": n_outputs}
    if name in ("SPDNet", "PhaseSPDNet"):
        kwargs["subspacedim"] = n_chans
    if name == "Green":
        kwargs["sfreq"] = sfreq
    if name in FILTER_BANK_MODELS:
        kwargs["n_freqs"] = n_freqs
    model = getattr(sm, name)(**kwargs)
    if name == "GraphCSPNet":
        model.fit_graph(x_init.detach().cpu())
    return model


def _do_bench(fn, warmup: int, rep: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        for _ in range(rep):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / rep)
    return statistics.median(times)


def _capture_graph(fn, warmup: int = 3) -> torch.cuda.CUDAGraph:
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    return graph


def _report(label: str, stock, eager, graph, args) -> None:
    config = (args.warmup, args.rep, args.iters)
    stock_ms = _do_bench(stock, *config)
    if args.stock_only:
        print(f"{label:<20} {stock_ms:9.3f}")
        return

    import spdlearn_kernel as K

    with K.use_backend():
        eager_ms = _do_bench(eager, *config)
    graph_ms = _do_bench(graph.replay, *config)
    print(
        f"{label:<20} {stock_ms:9.3f} {eager_ms:9.3f} {graph_ms:9.3f} "
        f"{stock_ms / eager_ms:8.2f}x {stock_ms / graph_ms:8.2f}x"
    )


def _bench_ops(args, dtype: torch.dtype) -> None:
    print("\nReEig + LogEig forward/backward")
    if args.stock_only:
        print(f"{'matrix size':<20} {'stock ms':>9}")
    else:
        print(
            f"{'matrix size':<20} {'stock ms':>9} {'eager ms':>9} {'graph ms':>9} "
            f"{'eager':>9} {'graph':>9}"
        )
    for n in map(int, args.dims.split(",")):
        X = _random_spd(args.batch, n, dtype).requires_grad_(True)
        target = torch.randn(args.batch, n * (n + 1) // 2, device=X.device, dtype=dtype)
        log = LogEig(upper=True, flatten=True).cuda()
        clamp = ReEig(threshold=1e-4).cuda()

        def step(x):
            x.grad = None
            log(clamp(x)).backward(target)

        graph = None
        if not args.stock_only:
            import spdlearn_kernel as K

            X_static = X.detach().clone().requires_grad_(True)
            with K.use_backend():
                graph = _capture_graph(lambda: step(X_static))
        _report(str(n), lambda: step(X), lambda: step(X), graph, args)


def _bench_models(args, dtype: torch.dtype) -> None:
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    print(
        f"\nModel training step (batch={args.model_batch}, chans={args.n_chans}, "
        f"times={args.n_times}, classes={args.n_outputs})"
    )
    if args.stock_only:
        print(f"{'model':<20} {'stock ms':>9}")
    else:
        print(
            f"{'model':<20} {'stock ms':>9} {'eager ms':>9} {'graph ms':>9} "
            f"{'eager':>9} {'graph':>9}"
        )

    g = torch.Generator(device="cpu").manual_seed(1)
    target = torch.randint(args.n_outputs, (args.model_batch,), generator=g).cuda()
    x_raw = _synthetic_eeg(args.model_batch, args.n_chans, args.n_times, dtype)
    x_fb = _synthetic_eeg(args.model_batch, args.n_chans, args.n_times, dtype, n_freqs=args.n_freqs)

    def step(model, optimizer, x, y, *, set_to_none: bool = True):
        optimizer.zero_grad(set_to_none=set_to_none)
        F.cross_entropy(_logits_of(model(x)), y).backward()
        optimizer.step()

    for name in models:
        torch.manual_seed(0)
        X = x_fb if name in FILTER_BANK_MODELS else x_raw
        stock = _build_model(name, args.n_chans, args.n_outputs, args.n_freqs, args.sfreq, X).to(
            device=X.device, dtype=dtype
        )
        stock.train()
        optimizer_stock = torch.optim.AdamW(stock.parameters(), lr=1e-3, weight_decay=1e-3)

        if args.stock_only:
            _report(name, lambda: step(stock, optimizer_stock, X, target), None, None, args)
            continue

        import spdlearn_kernel as K

        eager = K.patch_model(copy.deepcopy(stock), force_cusolver_lu=True)
        captured = K.patch_model(copy.deepcopy(stock), force_cusolver_lu=True)
        optimizer_eager = torch.optim.AdamW(eager.parameters(), lr=1e-3, weight_decay=1e-3)
        optimizer_graph = torch.optim.AdamW(
            captured.parameters(),
            lr=torch.tensor(1e-3, device=X.device),
            weight_decay=1e-3,
            capturable=True,
        )
        X_static, target_static = X.clone(), target.clone()
        with K.use_backend():
            graph = _capture_graph(
                lambda: step(captured, optimizer_graph, X_static, target_static, set_to_none=False)
            )
        _report(
            name,
            lambda: step(stock, optimizer_stock, X, target),
            lambda: step(eager, optimizer_eager, X, target),
            graph,
            args,
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark the SPD Learn cuSOLVER backend.")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--dims", default="16,32,64")
    p.add_argument("--models", default=DEFAULT_MODELS)
    p.add_argument("--model-batch", type=int, default=32)
    p.add_argument("--n-chans", type=int, default=22)
    p.add_argument("--n-times", type=int, default=1000)
    p.add_argument("--n-outputs", type=int, default=4)
    p.add_argument("--n-freqs", type=int, default=7)
    p.add_argument("--sfreq", type=int, default=250)
    p.add_argument("--dtype", choices=["fp32", "fp64"], default="fp32")
    p.add_argument("--only", choices=["all", "ops", "models", "step"], default="all")
    p.add_argument("--stock-only", action="store_true", help="Benchmark stock SPD Learn only.")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--rep", type=int, default=20)
    p.add_argument("--iters", type=int, default=5)
    args = p.parse_args()

    if args.warmup < 0 or args.rep < 1 or args.iters < 1:
        p.error("--warmup must be nonnegative and --rep and --iters must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required to run benchmarks.")

    torch.manual_seed(0)
    dtype = {"fp32": torch.float32, "fp64": torch.float64}[args.dtype]
    print(
        f"{torch.cuda.get_device_name()}, PyTorch {torch.__version__}, "
        f"spd_learn {spd_learn.__version__} ({spd_learn.__file__}), {args.dtype}"
    )
    if args.dims and args.only in ("all", "ops"):
        _bench_ops(args, dtype)
    if args.models and args.only in ("all", "models", "step"):
        _bench_models(args, dtype)


if __name__ == "__main__":
    main()
