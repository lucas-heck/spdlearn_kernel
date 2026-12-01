# spdlearn_kernel

An optional cuSOLVER backend for [SPD Learn](https://github.com/spdlearn/spd_learn).

It computes batched symmetric eigendecompositions (`eigh` and inference-optimized `NOVECTOR` `eigvalsh`) for real `float32` and `float64` CUDA tensors while keeping solver status on the GPU, eliminating host-device synchronizations so spectral layers run asynchronously and can be captured inside a `torch.cuda.CUDAGraph`.

> This repository should become pretty much obsolete once PyTorch exposes sync-free `eigh_ex` / `svd_ex` and uses `solve_ex` in Cayley parametrizations.

## Install

Requires **Linux**, an **NVIDIA GPU**, **PyTorch >= 2.8**, a **CUDA Toolkit >= 12.6 Update 2** (`nvcc`), and a PyTorch CUDA wheel bundling **`libcusolver >= 11.7.1`**.

Installing from this checkout with pip also installs SPD Learn from the fork’s [`integration` branch](https://github.com/lucas-heck/spd_learn/tree/integration). To reproduce the development and CI dependency versions, use `uv sync --locked`.

```bash
pip install -e .
```

The C++/CUDA extension compiles with Ninja on first CUDA use (~11 s, cached afterwards).

## Use

```python
import spdlearn_kernel as kernel

# Patch Cayley BiMap layers to use sync-free solve_ex.
# Pass force_cusolver_lu=True to keep eager and CUDA graph LU dispatch identical
# (also eliminates MAGMA host syncs in eager mode on GraphCSPNet).
model = kernel.patch_model(model, force_cusolver_lu=True)

with kernel.use_backend():
    output = model(inputs)

eigenvalues, eigenvectors = kernel.eigh(matrices)
eigenvalues_only = kernel.eigvalsh(matrices)  # NOVECTOR path under torch.no_grad()
```

- Handles real symmetric CUDA matrices (`float32`/`float64`) using the lower triangle (`UPLO="L"`). CPU tensors, `UPLO="U"`, and **complex** tensors fall back to PyTorch's default `torch.linalg.eigh`.
- Forward-mode differentiation (`torch.func.jvp` and dual tensors) uses PyTorch’s native eigensolver.
- **Mixed precision:** stock SPD Learn fails under `torch.autocast` because PyTorch has no half-precision `eigh`. The kernel runs it in `float32`, so 16 of the 18 models train under autocast (no speedup, and it breaks `MAtt`/`GyroAtt` numerically).
- Nonfinite lower-triangle inputs, nonfinite eigenvalues, or nonzero cuSOLVER `info` produce `NaN` eigenpairs on device without copying `info` to the host.
- `kernel.enable()` / `kernel.disable()` toggle the backend globally; `kernel.runtime_info(load_extension=True)` reports detected PyTorch/CUDA/cuSOLVER versions.

## Benchmark Summary

Training-step speedup of CUDA graph replay + kernel over stock SPD Learn (default `AdamW`) on all 18 SPD Learn models (`float32`, `batch=32`, `n_chans=22`, `n_times=1000`, `n_outputs=4`), using the same `spd_learn` codebase (`integration` @ `d19134b`) for every configuration. Each configuration ran in fresh interleaved subprocesses with 3 repeats, and all 18 models passed a multi-step replay parity gate.

GPU: **RTX 5070** (`sm_120`, Blackwell) with PyTorch `2.15.0+cu132`, cuSOLVER `12.2.0`

| Speedup | Models |
| :--- | :--- |
| **3.7x–4.3x** | `CorNet`, `SPDResNet`, `SPDNetAE` |
| **2.9x–3.4x** | `PhaseSPDNet`, `SPDNet`, `DeepGeoCCA`, `GyroSPD`, `RCEEGNet` |
| **1.6x–2.1x** | `SPNN`, `GyroAtt`, `SPDMetaFormer`, `CorAtt` |
| **1.2x–1.5x** | `MAtt`, `SSGCNet`, `TSMNet`, `GraphCSPNet`, `EEGSPDNet`, `Green` |

### `torch.compile` vs `torch.compile` + Kernel vs Graph + Kernel

Steady training-step times and six-run sweep totals are medians of three repeats. Each sweep trained two seeds on each of three synthetic session sizes (288, 300, and 276 trials) for 30 epochs. Wall time includes process startup, compilation, and graph capture. The three sweep modes in the table train on every batch. Compiled modes use `torch.compile(mode="reduce-overhead")` on the model and optimizer step. [Per-repeat measurements and workload settings](results/rtx_5070_compile_comparison.json).

| Model | Stock eager | `compile` | `compile` + kernel | Graph + kernel | 6-run sweep: stock / `compile` + kernel / graph + kernel |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `CorNet` | 4.07 ms | 0.78 ms | **0.50 ms** | 0.99 ms | 11.7 / 25.9 / **5.5 s** |
| `SPDNet` | 1.52 ms | 0.63 ms | **0.35 ms** | 0.44 ms | 6.6 / 13.0 / **4.2 s** |
| `MAtt` | 8.00 ms | 1.60 ms | **1.18 ms** | 5.35 ms | 18.9 / 26.8 / **13.7 s** |
| `SPDMetaFormer` | 10.08 ms | 5.65 ms | **4.10 ms** | 5.80 ms | 23.9 / 52.3 / **14.9 s** |
| `GraphCSPNet` | 9.05 ms | 6.87 ms | **6.31 ms** | 6.90 ms | 29.7 / 49.1 / **21.7 s** |

**Choosing:** Use graph + kernel by default ([`examples/cuda_graph_training.py`](examples/cuda_graph_training.py)). Use compile + kernel for long or many-run sweeps in one process, especially with attention-heavy models ([`examples/compile_training.py`](examples/compile_training.py)).

## Verify

```bash
# Default GPU and numerical tests (strict mode requires CUDA and SPD Learn hooks)
SPDLEARN_KERNEL_STRICT_GPU_CI=1 uv run pytest -v

# Extended model compatibility checks (also run when GPU CI is triggered manually)
SPDLEARN_KERNEL_STRICT_GPU_CI=1 uv run pytest -v -m model_compatibility

# Quick benchmark: stock vs eager + kernel vs CUDA graph + kernel (ops and all 18 models):
uv run python examples/benchmark.py

# Stock-only float64 baseline with a smaller operator workload
uv run python examples/benchmark.py --stock-only --dtype fp64 --only ops --batch 32 --dims 16,32
```
