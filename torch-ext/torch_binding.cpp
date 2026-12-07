#include <ATen/core/Tensor.h>
#include <torch/library.h>

#include <tuple>

#include "registration.h"

std::tuple<at::Tensor, at::Tensor> spdlearn_hub_eigh(const at::Tensor& X);
at::Tensor spdlearn_hub_eigvalsh(const at::Tensor& X);

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("eigh(Tensor X) -> (Tensor, Tensor)");
  ops.impl("eigh", c10::DispatchKey::CUDA, &spdlearn_hub_eigh);
  ops.def("eigvalsh(Tensor X) -> Tensor");
  ops.impl("eigvalsh", c10::DispatchKey::CUDA, &spdlearn_hub_eigvalsh);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
