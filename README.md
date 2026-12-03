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
# (also avoids host synchronization in eager mode on GraphCSPNet).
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

### 100/300-epoch sweep wall time

Each model and mode ran one sweep in a single process on the RTX 5070 with PyTorch `2.15.0+cu132` and FP32. Each sweep trained two seeds on each of three synthetic session sizes (288, 300, and 276 trials) for **100 or 300 epochs per run**, with a **batch size of 32**. Each cell lists the 100-epoch time first and the 300-epoch time second. All modes processed 5,600 and 16,800 batches, respectively, including partial batches. Each compiled mode started with a fresh TorchInductor cache. The cuSOLVER extension was built before timing and reused by both kernel modes. Wall time includes process startup, model compilation, and graph capture.

| Model | Upstream main + `compile` | `compile` + kernel | Graph + kernel |
| :--- | ---: | ---: | ---: |
| `CorNet` | 27.05 / 38.93 s | 24.06 / 31.29 s | **8.15** / **20.05** s |
| `SPDNet` | 13.24 / 22.38 s | 11.61 / 16.84 s | **5.20** / **10.90** s |
| `MAtt` | 28.98 / 48.59 s | **25.94** / **41.10** s | 32.24 / 91.60 s |
| `SPDMetaFormer` | 84.84 / 185.94 s | 55.72 / 102.37 s | **35.12** / **99.19** s |
| `GraphCSPNet` | 79.49 / 183.95 s | 75.97 / 172.13 s | **56.75** / **162.80** s |

Upstream SPD Learn is pinned to `50bd4db`. The kernel modes use SPD Learn integration `d19134b` and kernel revision `c791fab`. Both compiled modes use `torch.compile(mode="reduce-overhead")` on the model and AdamW step. Upstream GraphCSPNet uses CUDA graph output cloning.

Graph + kernel covers the full-batch training step with a single capture ([graph example](examples/cuda_graph_training.py)). Compile + kernel can recover its startup cost when training steps are faster and the compiled code is reused across runs ([compile example](examples/compile_training.py)).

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
