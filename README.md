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
- Run the SPDNet training example:
  ```bash
  python examples/hub_training.py --local /path/to/hub-variant
  # Once published to the Hub, pin a full 40-character commit SHA:
  # python examples/hub_training.py --repo spdlearn/spdlearn-kernel --revision <40-hex-sha>
  ```
- Enter the backend context outside `torch.compile(fullgraph=True)` or before CUDA graph capture. For SPDNet CUDA Graph replay, apply `kernel.sync_free_cayley(model, force_cusolver_lu=True)` before capture. Try either mode with `examples/hub_training.py --mode compile` or `--mode cuda-graph`.

## Benchmark Summary

Training-step speedup of CUDA graph replay + kernel over stock SPD Learn (default `AdamW`) on all 18 SPD Learn models (`float32`, `batch=32`, `n_chans=22`, `n_times=1000`, `n_outputs=4`), using the same `spd_learn` codebase for every configuration. Each configuration ran in fresh interleaved subprocesses with 3 repeats, and all 18 models passed a multi-step replay parity gate.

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

Both compiled modes use `torch.compile(mode="reduce-overhead")` on the model and AdamW step. Upstream GraphCSPNet uses CUDA graph output cloning.

Graph + kernel covers the full-batch training step with a single capture ([graph example](examples/cuda_graph_training.py)). Compile + kernel can recover its startup cost when training steps are faster and the compiled code is reused across runs ([compile example](examples/compile_training.py)).

## Verify

```bash
uv run pytest -v                              # tests (set SPDLEARN_HUB_ARTIFACT=/path/to/hub-variant for Hub tests)
uv run pytest -v -m model_compatibility       # extended model compatibility
uv run python examples/benchmark.py           # ops + 18-model benchmark
```
