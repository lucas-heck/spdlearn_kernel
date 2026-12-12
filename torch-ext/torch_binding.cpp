#include <ATen/core/Tensor.h>
#include <c10/core/SymInt.h>
#include <torch/library.h>

#include <tuple>

#include "registration.h"

std::tuple<at::Tensor, at::Tensor> spdlearn_hub_eigh(const at::Tensor& X);
at::Tensor spdlearn_hub_eigvalsh(const at::Tensor& X);
at::Tensor spdlearn_pack_triangle(const at::Tensor& X, bool preserve_norm, bool upper, bool mirror);
at::Tensor spdlearn_unpack_triangle(const at::Tensor& vec, int64_t n, bool preserve_norm,
                                    bool upper, bool mirror);

namespace {
at::Tensor spdlearn_hub_unpack_triangle(const at::Tensor& vec, c10::SymInt n, bool preserve_norm,
                                        bool upper, bool mirror) {
  return spdlearn_unpack_triangle(vec, n.expect_int(), preserve_norm, upper, mirror);
}
}  // namespace

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("eigh(Tensor X) -> (Tensor, Tensor)");
  ops.impl("eigh", c10::DispatchKey::CUDA, &spdlearn_hub_eigh);
  ops.def("eigvalsh(Tensor X) -> Tensor");
  ops.impl("eigvalsh", c10::DispatchKey::CUDA, &spdlearn_hub_eigvalsh);
  ops.def("pack_triangle(Tensor X, bool preserve_norm, bool upper, bool mirror) -> Tensor");
  ops.impl("pack_triangle", c10::DispatchKey::CUDA, &spdlearn_pack_triangle);
  ops.def(
      "unpack_triangle(Tensor vec, SymInt n, bool preserve_norm, bool upper, bool mirror) -> "
      "Tensor");
  ops.impl("unpack_triangle", c10::DispatchKey::CUDA, &spdlearn_hub_unpack_triangle);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
