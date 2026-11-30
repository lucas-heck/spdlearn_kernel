# spdlearn_kernel

An optional cuSOLVER backend for [SPD Learn](https://github.com/spdlearn/spd_learn).

It computes batched symmetric eigendecompositions for `float32` and `float64` CUDA tensors and keeps solver status on the GPU so spectral layers run without host synchronization and can be captured in a CUDA graph. 

This repo should become pretty much obsolete if PyTorch supports `eigh_ex` / `svd_ex` and `solve_ex` in Cayley.

## Install

Requires Linux, an NVIDIA GPU, and a CUDA toolkit providing `cusolverDnXsyevBatched` compatible with your PyTorch CUDA build. 

SPD Learn must expose the spectral backend hooks (currently on the [`integration` branch](https://github.com/lucas-heck/spd_learn/tree/integration) on my fork):

```bash
uv sync
# Or install the integration branch and the local package with pip:
pip install "spd-learn @ git+https://github.com/lucas-heck/spd_learn.git@integration"
pip install -e .
```

The C++/CUDA extension builds on first use with Ninja (which should take less than 15 seconds). Set `SPDLEARN_KERNEL_VERBOSE=1` for compiler output or `SPDLEARN_KERNEL_BUILD` to select a build directory.

## Use

```python
import spdlearn_kernel as kernel

model = kernel.patch_model(model)  # Make Cayley BiMap layers sync-free / graph-safe.

with kernel.use_backend():
    output = model(inputs)

eigenvalues, eigenvectors = kernel.eigh(matrices)
```

The backend handles real symmetric CUDA matrices (`float32`/`float64`) using the lower triangle (`UPLO="L"`). Other dtypes, devices, or `UPLO="U"` fall back to SPD Learn's default PyTorch path. 

Invalid inputs and non-convergent matrices produce `NaN` eigenpairs on device without copying cuSOLVER `info` to the host. 

`kernel.enable()` installs the backend globally and `kernel.disable()` restores the default.

## Benchmark

The following experiments were run on an NVIDIA GeForce RTX 5070 with PyTorch 2.15.0+cu132 in `float32` (`batch=32`, `n_chans=22`, `n_times=1000`, `n_outputs=4`; `n_freqs=7` for `GraphCSPNet`, `sfreq=250` for `Green`) for a common training-step latency  (`forward` + `cross_entropy` + `backward` + `AdamW` step). 

They compare the upstream [`spdlearn/spd_learn`](https://github.com/spdlearn/spd_learn) repository (`main` @ `50bd4db`) against `spdlearn_kernel` paired with [`lucas-heck/spd_learn`](https://github.com/lucas-heck/spd_learn/tree/integration) (`integration` @ `b56e279`) in **eager** mode (standard PyTorch loop with `use_backend()` + `patch_model()`) and with `torch.cuda.CUDAGraph` replay.

| Model           | `spdlearn` (`main`) | `spdlearn_kernel` (eager) | Eager speedup | `spdlearn_kernel` (CUDA graph) | Graph speedup |
| :-------------- | ------------------: | ------------------------: | ------------: | -----------------------------: | ------------: |
| `CorNet`        |             4.20 ms |                   4.11 ms |         1.02x |                        0.99 ms |     **4.25x** |
| `SPDResNet`     |             4.70 ms |                   4.97 ms |         0.95x |                        1.24 ms |     **3.80x** |
| `SPDNetAE`      |             4.00 ms |                   3.61 ms |         1.11x |                        1.06 ms |     **3.79x** |
| `PhaseSPDNet`   |             1.48 ms |                   1.37 ms |         1.08x |                        0.45 ms |     **3.27x** |
| `SPDNet`        |             1.47 ms |                   1.33 ms |         1.11x |                        0.45 ms |     **3.24x** |
| `GyroSPD`       |             5.46 ms |                   4.82 ms |         1.13x |                        1.73 ms |     **3.15x** |
| `DeepGeoCCA`    |             8.65 ms |                   7.86 ms |         1.10x |                        2.90 ms |     **2.98x** |
| `RCEEGNet`      |             1.89 ms |                   1.92 ms |         0.99x |                        0.64 ms |     **2.96x** |
| `SPNN`          |             6.41 ms |                   5.51 ms |         1.16x |                        3.18 ms |     **2.01x** |
| `GyroAtt`       |             6.56 ms |                   4.67 ms |         1.40x |                        3.66 ms |     **1.79x** |
| `SPDMetaFormer` |            10.36 ms |                   6.64 ms |         1.56x |                        5.94 ms |     **1.74x** |
| `CorAtt`        |             7.85 ms |                   5.08 ms |         1.55x |                        4.80 ms |     **1.64x** |
| `TSMNet`        |             8.15 ms |                   5.79 ms |         1.41x |                        5.53 ms |     **1.48x** |
| `SSGCNet`       |             4.78 ms |                   3.40 ms |         1.41x |                        3.25 ms |     **1.47x** |
| `MAtt`          |             8.00 ms |                   5.52 ms |     **1.45x** |                        5.52 ms |     **1.45x** |
| `GraphCSPNet`   |             9.27 ms |                   7.17 ms |         1.29x |                        7.13 ms |     **1.30x** |
| `EEGSPDNet`     |             6.45 ms |                   5.07 ms |     **1.27x** |                        5.12 ms |         1.26x |
| `Green`         |             4.24 ms |                   3.65 ms |         1.16x |                        3.59 ms |     **1.18x** |

- **Launch- and sync-bound SPD models** (`CorNet`, `SPDResNet`, `SPDNetAE`, `PhaseSPDNet`, `SPDNet`, `GyroSPD`, `DeepGeoCCA`, `RCEEGNet`) speed up by **2.96x–4.25x** once host solver/LU status synchronizations are removed and the training step is replayed as a CUDA graph.
- **Multi-patch, Riemannian-attention, and SPD-BatchNorm models** (`SPDMetaFormer`, `CorAtt`, `MAtt`, `TSMNet`, `SSGCNet`, `GyroAtt`, `GraphCSPNet`, `EEGSPDNet`) speed up by **1.27x–1.56x** in eager mode alone from sync-free batched cuSOLVER eigendecompositions, and **1.26x–2.01x** with CUDA graph replay.

## Notes

Forward outputs and gradients match `spdlearn` within `1e-8` in `float64`.

With matching optimizer settings, `spdlearn_kernel` is bit-identical (`0.0` logit diff over 300 `float32` epochs on `BNCI2014-001` S01) to `spdlearn` (`main`) across all 18 models in eager mode, and across 17 of the 18 models under `CUDAGraph` replay (`GraphCSPNet` switches its batched Cayley LU solve from MAGMA to cuSOLVER during stream capture, shifting logits by at most `0.13` with `100%` prediction agreement).

**ATTENTION**: Capturing `Adam.step()` or `AdamW.step()` in a graph requires `(..., capturable=True)`, which evaluates step scalars in `float32` on the GPU instead of `float64` on the CPU (`~1e-8` per step). Across 300 epochs, that `Adam`/`AdamW` difference stays below `0.06` in logits on all 17 `modeig_backward` models (at most 1 test trial difference), while `SPDResNet` amplifies it through raw eigenvector gaps (`58.7%` test accuracy with default `AdamW` vs. `55.2%` with `capturable=True` `AdamW`, identical across `main`, eager, and CUDA graph once the optimizer matches).

## Verify

```bash
pytest
python tests/benchmark_spectral.py --batch 128 --dims 16,32,64
python tests/benchmark_spectral.py --only models --models SPDNet,MAtt,SPDMetaFormer,CorNet
# Measure a checkout of upstream spdlearn/spd_learn on the same workload:
PYTHONPATH=/path/to/spd_learn python tests/benchmark_spectral.py --only models --stock-only
```
