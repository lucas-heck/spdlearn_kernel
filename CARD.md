---
library_name: kernels
license: bsd-3-clause
---

# spdlearn-kernel

Prebuilt CUDA cuSOLVER symmetric eigensolvers (`eigh` and `NOVECTOR` `eigvalsh`) for
[SPD Learn](https://github.com/spdlearn/spd_learn), keeping solver status on the GPU so
spectral layers run without host-device synchronizations and can be captured inside
`torch.cuda.CUDAGraph` or compiled with `torch.compile(fullgraph=True)`.

## Requirements & variants

- **Platform:** Linux `x86_64`, NVIDIA GPU, and a PyTorch CUDA installation providing `libcusolver >= 11.7.1` (CUDA 12.6 Update 2+).
- **Runtime resolution:** resolves the cuSOLVER library PyTorch loads at runtime; no local CUDA Toolkit (`nvcc`) is required.
- **Variants:** all `x86_64-linux` CUDA variants supported by `kernel-builder` (CUDA
12.6+, PyTorch 2.10–2.16);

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
```

## SPD Learn integration

Install `spdlearn-kernel` (`pip install spdlearn-kernel`) to activate the prebuilt artifact
for SPD Learn models and spectral functions:

```python
import spdlearn_kernel as kernel

with kernel.use_backend(hub_kernel=artifact):
    output = model(inputs)
```

## Semantics & fallbacks

- Supports real symmetric CUDA matrices (`float32`, `float64`, and `float16`/`bfloat16`
  under `torch.autocast("cuda")` computed in `float32`) using the lower triangle (`UPLO="L"`).
  Outside `torch.autocast`, `float16`/`bfloat16` fall back to PyTorch and raise
  `NotImplementedError`.
- Supports reverse-mode autograd, `torch.compile(fullgraph=True)`, and `torch.cuda.CUDAGraph`
  on the cuSOLVER CUDA path (inputs that fall back to PyTorch or trigger a cuSOLVER host
  workspace are not graph-capturable).
- **Repeated eigenvalues (raw `eigh` backward):** exact ties zero the off-diagonal
  inverse-gap term so gradients stay finite (unlike `torch.linalg.eigh`'s `NaN`). For exact
  Fréchet derivatives of smooth spectral functions on repeated spectra, use SPD Learn's
  Loewner-based layers/functions (`ReEig`, `LogEig`, `matrix_log`, etc.).
- Nonfinite lower-triangle entries or solver failures mask affected eigenpairs to `NaN` on
  device without host synchronization.
- CPU tensors, `UPLO="U"`, complex dtypes, and forward-mode AD fall back to PyTorch.

