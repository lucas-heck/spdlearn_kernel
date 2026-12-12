// Copyright (c) 2026 SPD Learn Developers
// SPDX-License-Identifier: BSD-3-Clause

#include <ATen/Dispatch.h>
#include <ATen/OpMathType.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cmath>

namespace {

// One thread owns a selected matrix entry and its reflection. Both directions
// use the same row-major triangle index, including their transposed gradients.
template <bool Pack, typename T, typename Index>
__global__ void triangle_kernel(at::PackedTensorAccessor64<T, 3> matrix,
                                at::PackedTensorAccessor64<T, 2> vector, Index count,
                                bool preserve_norm, bool upper, bool mirror) {
  using acc_t = at::opmath_type<T>;
  // Packing rounds sqrt(2) to the input dtype, as in SPD Learn. Unpacking
  // and its backward use the reciprocal at accumulation precision.
  const acc_t scale = mirror ? acc_t(M_SQRT1_2) : acc_t(T(M_SQRT2));
  const Index n = matrix.size(1);
  for (Index idx = blockIdx.x * blockDim.x + threadIdx.x; idx < count;
       idx += gridDim.x * blockDim.x) {
    const Index row = idx / n, j = idx % n;
    const Index b = row / n, i = row % n;
    if (upper ? i > j : i < j) {
      continue;
    }
    const Index k = (upper ? i * (2 * n - i - 1) : i * (i + 1)) / 2 + j;
    const acc_t weight = preserve_norm && i != j ? scale : acc_t(1);
    if constexpr (Pack) {
      acc_t value = matrix[b][i][j];
      if (mirror && i != j) {
        value += acc_t(matrix[b][j][i]);
      }
      vector[b][k] = T(value * weight);
    } else {
      const T value = T(acc_t(vector[b][k]) * weight);
      matrix[b][i][j] = value;
      if (i != j) {
        matrix[b][j][i] = mirror ? value : T(0);
      }
    }
  }
}

template <bool Pack>
at::Tensor triangle(const at::Tensor& input, int64_t n, bool preserve_norm, bool upper,
                    bool mirror) {
  TORCH_CHECK(input.is_cuda(), "packing: expected a CUDA tensor");
  TORCH_CHECK(n >= 0 && n <= UINT32_MAX, "packing: invalid matrix size");
  const int64_t m = uint64_t(n) * (n + 1) / 2;
  TORCH_CHECK(Pack || input.size(1) == m, "unpack_triangle: last dim does not match n*(n+1)/2");

  c10::cuda::CUDAGuard guard(input.device());
  const auto batch = input.size(0);
  auto matrix = Pack ? input.resolve_neg() : at::empty({batch, n, n}, input.options());
  auto vector = Pack ? at::empty({batch, m}, input.options()) : input.resolve_neg();
  const auto count = matrix.numel();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, input.scalar_type(), "triangle", [&] {
    if (count == 0) {
      return;
    }
    constexpr int threads = 256;
    const auto blocks = std::min<int64_t>(65535, 1 + (count - 1) / threads);
    // Keep coordinate division 32-bit for typical batches, even with large strides.
    auto launch = [&](auto size) {
      triangle_kernel<Pack><<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
          matrix.packed_accessor64<scalar_t, 3>(), vector.packed_accessor64<scalar_t, 2>(), size,
          preserve_norm, upper, mirror);
    };
    if (count <= INT32_MAX) {
      launch(uint32_t(count));
    } else {
      launch(uint64_t(count));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return Pack ? vector : matrix;
}

}  // namespace

at::Tensor spdlearn_pack_triangle(const at::Tensor& X, bool preserve_norm, bool upper,
                                  bool mirror) {
  TORCH_CHECK(X.dim() == 3 && X.size(1) == X.size(2), "pack_triangle: expected (B, n, n)");
  return triangle<true>(X, X.size(1), preserve_norm, upper, mirror);
}

at::Tensor spdlearn_unpack_triangle(const at::Tensor& vec, int64_t n, bool preserve_norm,
                                    bool upper, bool mirror) {
  TORCH_CHECK(vec.dim() == 2, "unpack_triangle: expected (B, m)");
  return triangle<false>(vec, n, preserve_norm, upper, mirror);
}
