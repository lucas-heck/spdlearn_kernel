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

The standard installation includes the Hugging Face `kernels` loader. Setting
`hub_kernel=True` opts into downloading and executing the pinned
[spdlearn/spdlearn-kernel artifact](https://huggingface.co/kernels/spdlearn/spdlearn-kernel/tree/fd86ef517daa9ac92224ef1766159a333ec34d6a).
The first call loads the matching binary and subsequent calls reuse it in the same process.
If loading fails, the error propagates without starting a local build.

```python
import spdlearn_kernel as kernel

with kernel.use_backend(hub_kernel=True):
    output = model(inputs)
    values, vectors = kernel.eigh(matrices)
    values_only = kernel.eigvalsh(matrices)
```

For a process-wide default, call `kernel.enable(hub_kernel=True)`. A nested
`with kernel.use_backend(hub_kernel=False):` temporarily selects local JIT.
Leaving a context restores the previous selection, including on exceptions.
`kernel.disable()` resets the process default to PyTorch for SPD Learn and local
execution for standalone calls. The explicit `kernel.cusolver_eigh` and
`kernel.cusolver_eigvalsh` functions always use the local implementation.

To preload the pinned module, call `artifact = kernel.load_hub_kernel()`.
Both activation functions also accept `hub_kernel=artifact` for modules loaded
with `kernels.get_kernel` or `kernels.get_local_kernel`. If a module exports only
`eigh`, standalone `kernel.eigvalsh` uses its eigenvalues.

The prebuilt path handles `float32` and `float64` CUDA tensors (and `float16`/`bfloat16` under `torch.autocast("cuda")`, computed in `float32`) with `UPLO="L"`, including reverse-mode autograd, `torch.compile(fullgraph=True)`, and `CUDAGraph` capture.

- Build a local Linux CUDA variant:
  ```bash
  ./scripts/build_hub_preview.sh /path/to/hub-variant
  ```
- Enter the backend context outside `torch.compile(fullgraph=True)` or before CUDA graph capture. For CUDA graph replay, apply `kernel.patch_model(model, force_cusolver_lu=True)` before capture.

## Benchmark Summary

Training-step speedup of CUDA graph replay + kernel over stock SPD Learn (default `AdamW`) on all 18 SPD Learn models (`float32`, `batch=32`, `n_chans=22`, `n_times=1000`, `n_outputs=4`), using the same `spd_learn` codebase for every configuration. Each configuration ran in fresh interleaved subprocesses with 3 repeats, and all 18 models passed a multi-step replay parity gate.

GPU: **RTX 5070** (`sm_120`, Blackwell) with PyTorch `2.15.0+cu132`, cuSOLVER `12.2.0`

| Speedup       | Models                                                               |
| :------------ | :------------------------------------------------------------------- |
| **3.8x–4.3x** | `CorNet`, `SPDNetAE`, `SPDResNet`                                    |
| **2.7x–3.3x** | `SPDNet`, `PhaseSPDNet`, `GyroSPD`, `DeepGeoCCA`, `RCEEGNet`, `MAtt` |
| **1.8x–2.2x** | `GyroAtt`, `SPNN`, `SPDMetaFormer`, `CorAtt`, `SSGCNet`              |
| **1.2x–1.5x** | `TSMNet`, `GraphCSPNet`, `EEGSPDNet`, `Green`                        |

### 100/300-epoch sweep wall time

Each model and mode ran one sweep in a single process on the RTX 5070 with PyTorch `2.15.0+cu132` and FP32. Each sweep trained two seeds on each of three synthetic session sizes (288, 300, and 276 trials) for **100 or 300 epochs per run**, with a **batch size of 32**. Each cell lists the 100-epoch time first and the 300-epoch time second. All modes processed 5,600 and 16,800 batches, respectively, including partial batches. Each compiled mode started with a fresh TorchInductor cache. The cuSOLVER extension was built before timing and reused by both kernel modes. Wall time includes process startup, model compilation, and graph capture.

| Model           | Upstream main + `compile` | `compile` + kernel |           Graph + kernel |
| :-------------- | ------------------------: | -----------------: | -----------------------: |
| `CorNet`        |           25.78 / 35.41 s |    23.74 / 29.38 s |   **8.25** / **19.57** s |
| `SPDNet`        |           13.36 / 21.47 s |    11.39 / 15.63 s |   **5.15** / **10.29** s |
| `MAtt`          |           27.82 / 45.11 s |    24.44 / 37.70 s |  **11.28** / **28.80** s |
| `SPDMetaFormer` |          62.69 / 126.81 s |    53.99 / 99.41 s |  **29.38** / **82.41** s |
| `GraphCSPNet`   |          77.79 / 181.24 s |   75.64 / 174.81 s | **56.43** / **162.15** s |

Both compiled modes use `torch.compile(mode="reduce-overhead")` on the model and AdamW step. Upstream GraphCSPNet uses CUDA graph output cloning.

Graph + kernel covers the full-batch training step with a single capture. Compile + kernel can recover its startup cost when training steps are faster and the compiled code is reused across runs. See [Train SPDNet with spdlearn_kernel](examples/02_train_spdnet.ipynb) for both modes.

## Verify

```bash
uv run pytest -v                              # tests (set SPDLEARN_HUB_ARTIFACT=/path/to/hub-variant for Hub tests)
uv run pytest -v -m model_compatibility       # extended model compatibility
```
