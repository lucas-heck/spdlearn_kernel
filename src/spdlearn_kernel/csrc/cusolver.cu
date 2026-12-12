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
#include <cusolver_common.h>
#ifdef SPDLEARN_KERNEL_HUB
#include <ATen/DynamicLibrary.h>

#include <mutex>
#include <string>
#else
#include <torch/csrc/utils/pybind.h>
#endif

#include <algorithm>
#include <climits>
#include <tuple>
#include <unordered_map>
#include <vector>

#if !defined(CUSOLVER_VERSION) || (CUSOLVER_VERSION < 11701)
#error \
    "spdlearn_kernel requires CUDA Toolkit >= 12.6 Update 2 (cuSOLVER >= 11.7.1) providing cusolverDnXsyevBatched"
#endif

namespace {

#ifdef SPDLEARN_KERNEL_HUB
// kernel-builder links only Torch and the CUDA runtime, so the Hub build resolves
// cuSOLVER at runtime. at::DynamicLibrary is PyTorch's own loader, so lookups by
// bare name search PyTorch's library paths and find the cuSOLVER PyTorch uses.
#define SPDLEARN_STRINGIFY_(x) #x
#define SPDLEARN_STRINGIFY(x) SPDLEARN_STRINGIFY_(x)
constexpr const char* kCusolverLibrary = "libcusolver.so." SPDLEARN_STRINGIFY(CUSOLVER_VER_MAJOR);
// PyTorch builds with lazy CUDA linear algebra load cuSOLVER through this library on
// their first linalg call, loading it exactly as below. Builds that link cuSOLVER
// into libtorch_cuda.so do not ship it.
constexpr const char* kTorchCudaLinalgLibrary = "libtorch_cuda_linalg.so";

// Loaded libraries stay loaded for the life of the process, as in PyTorch.
at::DynamicLibrary* load_library(const char* name, std::string& error) {
  try {
    return new at::DynamicLibrary(name);
  } catch (const c10::Error& e) {
    error = e.what_without_backtrace();
    return nullptr;
  }
}

at::DynamicLibrary& cusolver_library() {
  // Cache only successful loads, so a failed attempt is retried on the next call.
  static std::mutex mutex;
  static at::DynamicLibrary* linalg = nullptr;
  static at::DynamicLibrary* cusolver = nullptr;
  std::lock_guard<std::mutex> lock(mutex);
  if (cusolver == nullptr) {
    std::string linalg_error;
    if (linalg == nullptr) {
      linalg = load_library(kTorchCudaLinalgLibrary, linalg_error);
    }
    std::string cusolver_error;
    cusolver = load_library(kCusolverLibrary, cusolver_error);
    if (cusolver == nullptr && !linalg_error.empty()) {
      cusolver_error +=
          std::string("; loading ") + kTorchCudaLinalgLibrary + " also failed: " + linalg_error;
    }
    TORCH_CHECK(cusolver != nullptr, "Could not load ", kCusolverLibrary, ": ", cusolver_error,
                ". This kernel was built with CUDA ", CUDART_VERSION / 1000,
                " and uses the cuSOLVER of a CUDA ", CUDART_VERSION / 1000, " PyTorch build.");
  }
  return *cusolver;
}

void* cusolver_symbol(const char* name) {
  try {
    return cusolver_library().sym(name);
  } catch (const c10::Error& e) {
    TORCH_CHECK(false, "Could not resolve ", name, " in ", kCusolverLibrary, ": ",
                e.what_without_backtrace(),
                ". spdlearn_kernel requires libcusolver >= 11.7.1 (CUDA 12.6 Update 2+). "
                "Upgrade your PyTorch CUDA wheel (e.g. cu126 with CUDA 12.6u2+, cu128, or cu13x).");
  }
}

// Each call site resolves its entry point once; a failed resolution is retried.
#define CUSOLVER_FN(fn)                                                                 \
  ([]() -> decltype(&fn) {                                                              \
    static const auto resolved = reinterpret_cast<decltype(&fn)>(cusolver_symbol(#fn)); \
    return resolved;                                                                    \
  }())
#else
#define CUSOLVER_FN(fn) fn
#endif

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
  if (vectors != nullptr) {
    for (size_t e = threadIdx.x; e < nn; e += blockDim.x)
      vectors[b * nn + e] = quiet_nan<T>();
  }
}

struct SolverState {
  cusolverDnHandle_t handle = nullptr;
  cusolverDnParams_t params = nullptr;
  // Resolve every entry point before acquiring anything, so a failed lookup cannot
  // leak the handle or throw from the destructor.
  explicit SolverState(int device)
      : device_(device),
        destroy_(CUSOLVER_FN(cusolverDnDestroy)),
        destroy_params_(CUSOLVER_FN(cusolverDnDestroyParams)) {
    const auto create = CUSOLVER_FN(cusolverDnCreate);
    const auto create_params = CUSOLVER_FN(cusolverDnCreateParams);
    TORCH_CUSOLVER_CHECK(create(&handle));
    const auto status = create_params(&params);
    if (status != CUSOLVER_STATUS_SUCCESS) {
      destroy_(handle);
      TORCH_CUSOLVER_CHECK(status);
    }
  }
  SolverState(const SolverState&) = delete;
  SolverState& operator=(const SolverState&) = delete;
  SolverState(SolverState&&) = delete;
  SolverState& operator=(SolverState&&) = delete;
  ~SolverState() {
    destroy_params_(params);
    // Guard against thread/process teardown after the CUDA runtime has unloaded.
    // If cudaGetDevice fails, skipping destroy leaks harmlessly instead of crashing.
    int previous;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess) {
      destroy_(handle);
      cudaSetDevice(previous);
    }
  }

 private:
  int device_;
  decltype(&cusolverDnDestroy) destroy_;
  decltype(&cusolverDnDestroyParams) destroy_params_;
};

const SolverState& get_solver(int dev) {
  thread_local std::unordered_map<int, SolverState> solvers;
  return solvers.try_emplace(dev, dev).first->second;
}

#ifndef SPDLEARN_KERNEL_HUB
std::tuple<int, int, int> cusolver_version() {
  int major = 0, minor = 0, patch = 0;
  TORCH_CUSOLVER_CHECK(cusolverGetProperty(MAJOR_VERSION, &major));
  TORCH_CUSOLVER_CHECK(cusolverGetProperty(MINOR_VERSION, &minor));
  TORCH_CUSOLVER_CHECK(cusolverGetProperty(PATCH_LEVEL, &patch));
  return {major, minor, patch};
}

std::tuple<int64_t, int64_t> workspace_query(int64_t batch, int64_t n, c10::ScalarType dtype,
                                             bool compute_vectors) {
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kDouble, "dtype must be float32 or float64");
  TORCH_CHECK(batch >= 0 && n >= 0, "batch and n must be non-negative");
  if (batch == 0 || n == 0) {
    return {0, 0};
  }
  TORCH_CHECK(n <= INT_MAX && n <= INT_MAX / n && batch <= INT_MAX / (n * n),
              "cuSOLVER XsyevBatched requires batch * n * n <= INT_MAX");
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  const auto& solver = get_solver(dev);
  const auto stream = at::cuda::getCurrentCUDAStream(dev);
  TORCH_CUSOLVER_CHECK(cusolverDnSetStream(solver.handle, stream));
  const cudaDataType dt = (dtype == at::kDouble) ? CUDA_R_64F : CUDA_R_32F;
  const cusolverEigMode_t jobz =
      compute_vectors ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
  const int64_t lda = std::max<int64_t>(1, n);
  size_t dev_bytes = 0, host_bytes = 0;
  TORCH_CUSOLVER_CHECK(cusolverDnXsyevBatched_bufferSize(
      solver.handle, solver.params, jobz, CUBLAS_FILL_MODE_LOWER, n, dt, nullptr, lda, dt, nullptr,
      dt, &dev_bytes, &host_bytes, batch));
  TORCH_CHECK(dev_bytes <= INT64_MAX && host_bytes <= INT64_MAX, "cuSOLVER workspace is too large");
  return {static_cast<int64_t>(dev_bytes), static_cast<int64_t>(host_bytes)};
}
#endif

std::vector<at::Tensor> syev_batched_impl(at::Tensor X, bool compute_vectors) {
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
    if (compute_vectors) {
      // Keep the column-major layout of nonempty results so fake kernels need no
      // branch on a possibly data-dependent batch size.
      return {W, at::empty({batch, n, n}, X.options()).transpose(1, 2),
              at::zeros({batch}, X.options().dtype(at::kInt))};
    }
    return {W, at::zeros({batch}, X.options().dtype(at::kInt))};
  }
  auto info = at::empty({batch}, X.options().dtype(at::kInt));
  // cuSOLVER overwrites A. Allocate private column-major storage even when
  // transposing X already gives a contiguous view.
  auto A = at::empty(X.sizes(), X.options());
  A.copy_(X.transpose(1, 2));
  const cudaDataType dt = (A.scalar_type() == at::kDouble) ? CUDA_R_64F : CUDA_R_32F;
  const cusolverEigMode_t jobz =
      compute_vectors ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int dev = X.get_device();
  const auto& solver = get_solver(dev);
  TORCH_CUSOLVER_CHECK(CUSOLVER_FN(cusolverDnSetStream)(solver.handle, stream));
  size_t dev_bytes = 0, host_bytes = 0;
  const int64_t lda = std::max<int64_t>(1, n);
  TORCH_CUSOLVER_CHECK(CUSOLVER_FN(cusolverDnXsyevBatched_bufferSize)(
      solver.handle, solver.params, jobz, CUBLAS_FILL_MODE_LOWER, n, dt, A.data_ptr(), lda, dt,
      W.data_ptr(), dt, &dev_bytes, &host_bytes, batch));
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
    // Register the stream with PyTorch's caching host allocator before submitting
    // solver work so pinned storage is not recycled while the stream is active.
    TORCH_CHECK(at::getHostAllocator(at::kCUDA)->record_event(
                    host_ptr, host_ws.storage().data_ptr().get_context(), stream.unwrap()),
                "Failed to record CUDA stream event for cuSOLVER pinned host workspace");
  }
  TORCH_CUSOLVER_CHECK(CUSOLVER_FN(cusolverDnXsyevBatched)(
      solver.handle, solver.params, jobz, CUBLAS_FILL_MODE_LOWER, n, dt, A.data_ptr(), lda, dt,
      W.data_ptr(), dt, dev_ws.data_ptr(), dev_bytes, host_ptr, host_bytes, info.data_ptr<int>(),
      batch));
  // Forward failures through the public API without a host-side info check.
  AT_DISPATCH_FLOATING_TYPES(A.scalar_type(), "mask_failed_eigenpairs", [&] {
    scalar_t* vec_ptr = compute_vectors ? A.data_ptr<scalar_t>() : nullptr;
    mask_failed_eigenpairs<<<static_cast<unsigned>(batch), 128, 0, stream>>>(
        X.data_ptr<scalar_t>(), W.data_ptr<scalar_t>(), vec_ptr, info.data_ptr<int>(),
        static_cast<int>(n), X.stride(0), X.stride(1), X.stride(2));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (compute_vectors) {
    return {W, A.transpose(1, 2), info};
  }
  return {W, info};
}

std::vector<at::Tensor> syev_batched(at::Tensor X) { return syev_batched_impl(std::move(X), true); }

std::vector<at::Tensor> syev_batched_eigvalsh(at::Tensor X) {
  return syev_batched_impl(std::move(X), false);
}

}  // namespace

#ifdef SPDLEARN_KERNEL_HUB
std::tuple<at::Tensor, at::Tensor> spdlearn_hub_eigh(const at::Tensor& X) {
  auto result = syev_batched(X);
  return {result[0], result[1]};
}

at::Tensor spdlearn_hub_eigvalsh(const at::Tensor& X) { return syev_batched_eigvalsh(X)[0]; }
#else
at::Tensor spdlearn_pack_triangle(const at::Tensor& X, bool preserve_norm, bool upper, bool mirror);
at::Tensor spdlearn_unpack_triangle(const at::Tensor& vec, int64_t n, bool preserve_norm,
                                    bool upper, bool mirror);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("syev_batched", &syev_batched, "Batched cuSOLVER eigh without host info check (CUDA)");
  m.def("syev_batched_eigvalsh", &syev_batched_eigvalsh,
        "Batched cuSOLVER eigvalsh (NOVECTOR) without host info check (CUDA)");
  m.def("pack_triangle", &spdlearn_pack_triangle, "Fused symmetric triangle packing (CUDA)");
  m.def("unpack_triangle", &spdlearn_unpack_triangle, "Fused symmetric triangle unpacking (CUDA)");
  m.def("cusolver_version", &cusolver_version,
        "Return the runtime (major, minor, patch) version of the loaded libcusolver");
  m.def("workspace_query", &workspace_query,
        "Return (dev_bytes, host_bytes) workspace requested by cusolverDnXsyevBatched");
}
#endif
