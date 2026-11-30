// Batched symmetric eigendecomposition with device-resident cuSOLVER status.
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <ATen/cuda/PinnedMemoryAllocator.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <climits>
#include <unordered_map>
#include <vector>

namespace {

template <typename T>
__device__ __forceinline__ T quiet_nan();
template <>
__device__ __forceinline__ float quiet_nan<float>() {
  return nanf("");
}
template <>
__device__ __forceinline__ double quiet_nan<double>() {
  return nan("");
}

template <typename T>
__global__ void mask_failed_eigenpairs(const T* input, T* values, T* vectors, const int* info,
                                       int n, int64_t stride_b, int64_t stride_i,
                                       int64_t stride_j) {
  const auto b = static_cast<size_t>(blockIdx.x);
  const auto nn = static_cast<size_t>(n) * n;
  bool failed = info[b] != 0;
  if (!failed) {
    // Some cuSOLVER algorithms report success even for nonfinite inputs.
    // Respect UPLO='L', including for strided tensors.
    const T* matrix = input + b * stride_b;
    for (size_t e = threadIdx.x; e < nn; e += blockDim.x) {
      const int i = e / n, j = e % n;
      if (i >= j)
        failed |= !isfinite(matrix[i * stride_i + j * stride_j]);
    }
    for (int e = threadIdx.x; e < n; e += blockDim.x)
      failed |= !isfinite(values[b * n + e]);
  }
  if (!__syncthreads_or(failed))
    return;
  for (int e = threadIdx.x; e < n; e += blockDim.x)
    values[b * n + e] = quiet_nan<T>();
  for (size_t e = threadIdx.x; e < nn; e += blockDim.x)
    vectors[b * nn + e] = quiet_nan<T>();
}

struct SolverState {
  cusolverDnHandle_t handle = nullptr;
  cusolverDnParams_t params = nullptr;
  explicit SolverState(int device) : device_(device) {
    TORCH_CUSOLVER_CHECK(cusolverDnCreate(&handle));
    const auto status = cusolverDnCreateParams(&params);
    if (status != CUSOLVER_STATUS_SUCCESS) {
      cusolverDnDestroy(handle);
      TORCH_CUSOLVER_CHECK(status);
    }
  }
  ~SolverState() {
    cusolverDnDestroyParams(params);
    int previous;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess) {
      cusolverDnDestroy(handle);
      cudaSetDevice(previous);
    }
  }

 private:
  int device_;
};

std::vector<at::Tensor> syev_batched(at::Tensor X) {
  TORCH_CHECK(X.is_cuda(), "X must be a CUDA tensor");
  TORCH_CHECK(X.scalar_type() == at::kFloat || X.scalar_type() == at::kDouble,
              "X must be float32 or float64");
  TORCH_CHECK(X.dim() == 3 && X.size(1) == X.size(2), "X must have shape (B, n, n)");
  c10::cuda::CUDAGuard guard(X.device());
  const int64_t batch = X.size(0);
  const int64_t n = X.size(1);
  TORCH_CHECK(X.numel() <= INT_MAX, "cuSOLVER XsyevBatched requires batch * n * n <= INT_MAX");
  auto W = at::empty({batch, n}, X.options());
  if (batch == 0 || n == 0) {
    return {W, at::empty({batch, n, n}, X.options()),
            at::zeros({batch}, X.options().dtype(at::kInt))};
  }
  auto info = at::empty({batch}, X.options().dtype(at::kInt));
  // cuSOLVER overwrites A. Allocate private column-major storage even when
  // transposing X already gives a contiguous view.
  auto A = at::empty(X.sizes(), X.options());
  A.copy_(X.transpose(1, 2));
  const cudaDataType dt = (A.scalar_type() == at::kDouble) ? CUDA_R_64F : CUDA_R_32F;
  const auto stream = at::cuda::getCurrentCUDAStream();
  thread_local std::unordered_map<int, SolverState> solvers;
  const int dev = X.get_device();
  const auto& solver = solvers.try_emplace(dev, dev).first->second;
  TORCH_CUSOLVER_CHECK(cusolverDnSetStream(solver.handle, stream));
  size_t dev_bytes = 0, host_bytes = 0;
  const int64_t lda = std::max<int64_t>(1, n);
  TORCH_CUSOLVER_CHECK(cusolverDnXsyevBatched_bufferSize(
      solver.handle, solver.params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dt,
      A.data_ptr(), lda, dt, W.data_ptr(), dt, &dev_bytes, &host_bytes, batch));
  TORCH_CHECK(dev_bytes <= INT64_MAX && host_bytes <= INT64_MAX, "cuSOLVER workspace is too large");
  auto dev_ws = at::empty({static_cast<int64_t>(dev_bytes)}, A.options().dtype(at::kByte));
  at::Tensor host_ws;
  void* host_ptr = nullptr;
  if (host_bytes > 0) {
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
    TORCH_CHECK(capture_status == cudaStreamCaptureStatusNone,
                "cuSOLVER requested a host workspace, which cannot be captured in a CUDA graph");
    host_ws = at::empty({static_cast<int64_t>(host_bytes)},
                        at::TensorOptions().dtype(at::kByte).device(at::kCPU).pinned_memory(true));
    host_ptr = host_ws.data_ptr();
  }
  TORCH_CUSOLVER_CHECK(cusolverDnXsyevBatched(
      solver.handle, solver.params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, dt,
      A.data_ptr(), lda, dt, W.data_ptr(), dt, dev_ws.data_ptr(), dev_bytes, host_ptr, host_bytes,
      info.data_ptr<int>(), batch));
  if (host_bytes > 0) {
    at::getHostAllocator(at::kCUDA)->record_event(
        host_ptr, host_ws.storage().data_ptr().get_context(), stream.unwrap());
  }
  // Forward failures through the public API without a host-side info check.
  AT_DISPATCH_FLOATING_TYPES(A.scalar_type(), "mask_failed_eigenpairs", [&] {
    mask_failed_eigenpairs<<<static_cast<unsigned>(batch), 128, 0, stream>>>(
        X.data_ptr<scalar_t>(), W.data_ptr<scalar_t>(), A.data_ptr<scalar_t>(),
        info.data_ptr<int>(), static_cast<int>(n), X.stride(0), X.stride(1), X.stride(2));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {W, A.transpose(1, 2), info};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("syev_batched", &syev_batched, "Batched cuSOLVER eigh without host info check (CUDA)");
}
