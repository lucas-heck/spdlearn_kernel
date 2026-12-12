---
library_name: kernels
license: bsd-3-clause
---

# spdlearn-kernel

Prebuilt CUDA cuSOLVER symmetric eigensolvers (`eigh`, `NOVECTOR` `eigvalsh`) and fused
symmetric triangle packing kernels (`sym_to_upper`, `vec_to_sym`) for
[SPD Learn](https://github.com/spdlearn/spd_learn), keeping solver status on the GPU so
spectral layers run without host-device synchronizations and can be captured inside
`torch.cuda.CUDAGraph` or compiled with `torch.compile(fullgraph=True)`.

## Requirements & initial variants

- **Platform:** Linux `x86_64`, NVIDIA GPU, and a PyTorch CUDA installation providing
  `libcusolver >= 11.7.1` (CUDA 12.6 Update 2+).
- **Runtime resolution:** resolves the cuSOLVER library PyTorch loads at runtime; no local
  CUDA Toolkit (`nvcc`) is required.
- **Initial verified variants:** `torch215-cu132-x86_64-linux` and
  `torch211-cu128-x86_64-linux`.

## Standalone usage (PyTorch only)

Pin a full 40-character commit SHA when loading from the Hugging Face Hub:

```python
import torch
from kernels import get_kernel

repo = "spdlearn/spdlearn-kernel"
revision = "<40-character-commit-sha>"
artifact = get_kernel(repo, revision=revision, trust_remote_code=[repo])

eigenvalues, eigenvectors = artifact.eigh(matrices)
with torch.no_grad():
    eigenvalues_only = artifact.eigvalsh(matrices)
packed = artifact.sym_to_upper(matrices)
unpacked = artifact.vec_to_sym(packed)
```

## SPD Learn integration

Install `spdlearn-kernel` (`pip install spdlearn-kernel`) to activate the prebuilt artifact
for SPD Learn models and spectral functions (automatically routes `eigh`/`eigvalsh`, and
routes `sym_to_upper`/`vec_to_sym` on SPD Learn versions that dispatch packing through
`dispatch_spectral`; otherwise call `artifact.sym_to_upper` / `artifact.vec_to_sym` directly):

```python
import spdlearn_kernel as kernel

with kernel.use_backend(hub_kernel=artifact):
    output = model(inputs)
```

## Semantics & fallbacks

- **Eigensolvers (`eigh`, `eigvalsh`):**
  - Supports real symmetric CUDA matrices (`float32`, `float64`, and `float16`/`bfloat16`
    under `torch.autocast("cuda")` promoted to `float32`) using the lower triangle
    (`UPLO="L"`). Outside `torch.autocast`, `float16`/`bfloat16` fall back to PyTorch and
    raise `NotImplementedError`.
  - **Repeated eigenvalues (raw `eigh` backward):** exact ties zero the off-diagonal
    inverse-gap term so gradients stay finite (unlike `torch.linalg.eigh`'s `NaN`). For exact
    Fréchet derivatives of smooth spectral functions on repeated spectra, use SPD Learn's
    Loewner-based layers/functions (`ReEig`, `LogEig`, `matrix_log`, etc.).
  - Nonfinite lower-triangle entries or solver failures mask affected eigenpairs to `NaN` on
    device without host synchronization.
  - CPU tensors, `UPLO="U"`, complex dtypes, and forward-mode AD fall back to PyTorch.
- **Triangle packing (`sym_to_upper`, `vec_to_sym`):**
  - Runs natively on CUDA for `float16`, `bfloat16`, `float32`, and `float64` (all
    `preserve_norm` and `upper` modes, standalone without `spd_learn`).
  - `float16`/`bfloat16` scaling and mirrored `vec_to_sym` backward sums accumulate in
    `float32` before casting back, avoiding intermediate overflow.
  - CPU tensors, other dtypes, forward AD and `torch.func` gradients use `spd_learn.functional`.
- **Autograd, compile, and CUDA Graphs:** all CUDA kernels support reverse-mode
  `torch.autograd`, `torch.compile(fullgraph=True)`, and `torch.cuda.CUDAGraph` (inputs
  that fall back to host-synchronizing `torch.linalg.eigh` or trigger a cuSOLVER host
  workspace are not graph-capturable).
