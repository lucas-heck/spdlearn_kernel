# spdlearn_kernel

Optional PyTorch kernels for symmetric positive-definite (SPD) matrix operations, with integration for [SPD Learn](https://github.com/spdlearn/spd_learn).

Currently provides batched CUDA cuSOLVER symmetric eigendecompositions (`eigh` and inference-optimized `NOVECTOR` `eigvalsh`) for real `float32` and `float64` tensors while keeping solver status on the GPU, eliminating host-device synchronizations so spectral layers run asynchronously and can be captured inside a `torch.cuda.CUDAGraph`.

## Install

Both paths require Linux, an NVIDIA GPU with a compatible driver, and a CUDA-enabled PyTorch installation.

- **Local JIT build.** Use PyTorch >= 2.8, CUDA Toolkit >= 12.6 Update 2 (including `nvcc`), and a PyTorch CUDA wheel bundling `libcusolver >= 11.7.1`.
- **Prebuilt Hugging Face kernel.** Use an artifact compatible with your PyTorch version, CUDA runtime, and GPU architecture. The prebuilt artifact loads without a local CUDA Toolkit or `nvcc`. See [Prebuilt Hugging Face eigensolver](#prebuilt-hugging-face-eigensolver).

```bash
pip install -e .
```

The JIT backend compiles the C++/CUDA extension with Ninja on first CUDA use (~11 s, cached afterwards).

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

## Prebuilt Hugging Face eigensolver

The standard installation includes the Hugging Face `kernels` loader. Use it to load a prebuilt cuSOLVER eigensolver and train without `nvcc` or a local CUDA extension build.

```python
from pathlib import Path
from kernels import get_local_kernel
import spdlearn_kernel as kernel

artifact = get_local_kernel(Path("/path/to/hub-variant"))
values, vectors = artifact.eigh(matrices)

with kernel.use_backend(hub_kernel=artifact):
    output = model(inputs)
```

SPD Learn routes eigendecompositions (`eigh` and `eigvalsh`) in the context through the artifact. The prebuilt path handles `float32` and `float64` CUDA tensors (and `float16`/`bfloat16` under `torch.autocast("cuda")`, computed in `float32`) with `UPLO="L"`, including reverse-mode autograd, `torch.compile(fullgraph=True)`, and `CUDAGraph` capture.

- Build a local Linux CUDA variant:
  ```bash
  ./scripts/build_hub_preview.sh /path/to/hub-variant
  ```
- Enter the backend context outside `torch.compile(fullgraph=True)` or before CUDA graph capture. For CUDA graph replay, apply `kernel.patch_model(model, force_cusolver_lu=True)` before capture.

## Benchmark Summary

We benchmarked [SPD Learn `5797223`](https://github.com/spdlearn/spd_learn/commit/5797223a4720a3e4d8be54a79468bc3ba6a60d0c) on an **RTX 5070** (Blackwell, `sm_120`) with PyTorch `2.15.0+cu132` and cuSOLVER `12.2.0`. Both benchmarks used FP32, AdamW and synthetic EEG data with 22 channels, 1,000 samples per trial, four classes and a batch size of 32.

### Training-step speedup

We compared stock SPD Learn in eager mode with CUDA Graph replay using the cuSOLVER and symmetric packing kernels. Speedup is the median of six paired ratios (eager time / replay time). We timed the forward pass, backward pass and optimizer update after warmup and graph capture.

| Model         |   Speedup | Model           |   Speedup | Model         |   Speedup |
| :------------ | --------: | :-------------- | --------: | :------------ | --------: |
| `CorNet`      | **4.27×** | `DeepGeoCCA`    | **3.14×** | `MAtt`        | **1.50×** |
| `SPDResNet`   | **4.04×** | `RCEEGNet`      | **3.01×** | `SSGCNet`     | **1.49×** |
| `SPDNetAE`    | **3.91×** | `SPNN`          | **2.17×** | `TSMNet`      | **1.49×** |
| `SPDNet`      | **3.50×** | `SPDMetaFormer` | **1.81×** | `GraphCSPNet` | **1.31×** |
| `PhaseSPDNet` | **3.43×** | `GyroAtt`       | **1.81×** | `EEGSPDNet`   | **1.31×** |
| `GyroSPD`     | **3.20×** | `CorAtt`        | **1.72×** | `Green`       | **1.22×** |

### 100/300-epoch sweep wall time

Each cell shows wall time in seconds for **100 / 300 epochs** per run. Bold marks the shortest measured time for each model and epoch count. Each timing comes from a single process that trained two seeds at each of three session sizes (288, 300 and 276 trials), for a total of 5,600 / 16,800 batches including partial batches.

| Model           | Stock + `compile` |      Kernel + `compile` |      Kernel + CUDA Graph |
| :-------------- | ----------------: | ----------------------: | -----------------------: |
| `CorNet`        |   26.71 / 36.34 s |         24.58 / 29.51 s |   **8.31** / **19.71** s |
| `SPDNet`        |   13.65 / 21.27 s |         10.95 / 14.97 s |   **4.98** / **10.03** s |
| `MAtt`          |   29.70 / 47.94 s | **26.62** / **39.22** s |          32.39 / 91.20 s |
| `SPDMetaFormer` |  68.30 / 134.59 s |        57.69 / 103.60 s | **35.69** / **100.94** s |
| `GraphCSPNet`   |  79.56 / 184.98 s |        77.45 / 177.78 s | **57.29** / **166.31** s |

Wall time includes startup, compilation and graph capture as applicable. Both compiled modes use `torch.compile(mode="reduce-overhead")` on the model and AdamW step with a fresh TorchInductor cache. Stock `GraphCSPNet` uses CUDA graph output cloning.

We built the local CUDA extension before timing both kernel modes. Graph mode replays one captured step for full batches and runs partial batches eagerly. See [Train SPDNet with spdlearn_kernel](examples/02_train_spdnet.ipynb) for both modes.

## Verify

```bash
uv run pytest -v                              # tests (set SPDLEARN_HUB_ARTIFACT=/path/to/hub-variant for Hub tests)
uv run pytest -v -m model_compatibility       # extended model compatibility
```
