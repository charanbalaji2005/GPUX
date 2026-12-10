// Vendor library reference timings on the workload's own device buffers:
//   NVIDIA: cuBLAS, CUB, Thrust        AMD: hipBLAS (rocBLAS), hipCUB (rocPRIM), rocThrust
// Kept separate from GPUX kernels: used only for comparison, never for selection.
#include <algorithm>
#include <functional>

#include "gpux/gpu_runtime.hpp"

#if defined(GPUX_BACKEND_HIP)
#if defined(GPUX_HAVE_VENDOR_PRIM)
#include <hipcub/hipcub.hpp>
#include <thrust/execution_policy.h>
#include <thrust/transform.h>
#include <thrust/gather.h>
#include <thrust/scatter.h>
namespace vcub = hipcub;
#endif
#ifdef GPUX_HAVE_VENDOR_FFT
#include <hipfft/hipfft.h>
#define GPUX_LIB_FFT "hipFFT"
using fftHandle_t = hipfftHandle;
using fftComplex_t = hipfftComplex;
#define FFT_SUCCESS HIPFFT_SUCCESS
#define FFT_C2C HIPFFT_C2C
#define FFT_FORWARD HIPFFT_FORWARD
#define fftPlan1d hipfftPlan1d
#define fftSetStream hipfftSetStream
#define fftExecC2C hipfftExecC2C
#define fftDestroy hipfftDestroy
#endif
#define GPUX_THRUST_PAR thrust::hip::par
#define GPUX_LIB_BLAS "hipBLAS"
#define GPUX_LIB_PRIM "hipCUB"
#define GPUX_LIB_THRUST "rocThrust"
#ifdef GPUX_HAVE_CUBLAS
#include <hipblas/hipblas.h>
using blasHandle_t = hipblasHandle_t;
using blasStatus_t = hipblasStatus_t;
#define BLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define BLAS_OP_N HIPBLAS_OP_N
#define BLAS_OP_T HIPBLAS_OP_T
#define blasCreate hipblasCreate
#define blasDestroy hipblasDestroy
#define blasSetStream hipblasSetStream
#define blasSgemm hipblasSgemm
#define blasSgeam hipblasSgeam
#define blasSgemv hipblasSgemv
#endif
#else
#include <cub/cub.cuh>
#include <thrust/execution_policy.h>
#include <thrust/transform.h>
#include <thrust/gather.h>
#include <thrust/scatter.h>
namespace vcub = cub;
#ifdef GPUX_HAVE_VENDOR_FFT
#include <cufft.h>
#define GPUX_LIB_FFT "cuFFT"
using fftHandle_t = cufftHandle;
using fftComplex_t = cufftComplex;
#define FFT_SUCCESS CUFFT_SUCCESS
#define FFT_C2C CUFFT_C2C
#define FFT_FORWARD CUFFT_FORWARD
#define fftPlan1d cufftPlan1d
#define fftSetStream cufftSetStream
#define fftExecC2C cufftExecC2C
#define fftDestroy cufftDestroy
#endif
#define GPUX_THRUST_PAR thrust::cuda::par
#define GPUX_LIB_BLAS "cuBLAS"
#define GPUX_LIB_PRIM "CUB"
#define GPUX_LIB_THRUST "Thrust"
#ifdef GPUX_HAVE_CUBLAS
#include <cublas_v2.h>
using blasHandle_t = cublasHandle_t;
using blasStatus_t = cublasStatus_t;
#define BLAS_STATUS_SUCCESS CUBLAS_STATUS_SUCCESS
#define BLAS_OP_N CUBLAS_OP_N
#define BLAS_OP_T CUBLAS_OP_T
#define blasCreate cublasCreate
#define blasDestroy cublasDestroy
#define blasSetStream cublasSetStream
#define blasSgemm cublasSgemm
#define blasSgeam cublasSgeam
#define blasSgemv cublasSgemv
#endif
#endif

#include "gpux/memory.hpp"
#include "gpux/reference.hpp"

namespace gpux {
namespace {

struct SaxpyOp {
  float a;
  __host__ __device__ float operator()(float x, float y) const { return fmaf(a, x, y); }
};

Summary timeIt(const std::function<void(gpuStream_t)>& fn, gpuStream_t s, int warmup, int iterations) {
  Event a, b;
  for (int i = 0; i < std::max(1, warmup); ++i) fn(s);
  GPUX_CUDA_CHECK(gpuStreamSynchronize(s));
  std::vector<double> t;
  for (int i = 0; i < std::max(1, iterations); ++i) {
    a.record(s);
    fn(s);
    b.record(s);
    b.synchronize();
    t.push_back(b.elapsedSince(a));
  }
  return summarize(t);
}

#ifdef GPUX_HAVE_CUBLAS
void cublasCheck(blasStatus_t st, const char* what) {
  if (st != BLAS_STATUS_SUCCESS)
    throw Error(std::string(GPUX_LIB_BLAS) + " error " + std::to_string(static_cast<int>(st)) + " in " + what);
}
struct CublasHandle {
  blasHandle_t h = nullptr;
  CublasHandle() { cublasCheck(blasCreate(&h), "blasCreate"); }
  ~CublasHandle() { if (h) blasDestroy(h); }
};
#endif

#ifdef GPUX_HAVE_VENDOR_FFT
struct FftPlan {
  fftHandle_t h{};
  bool ok = false;
  explicit FftPlan(int n) {
    if (fftPlan1d(&h, n, FFT_C2C, 1) != FFT_SUCCESS) throw Error(std::string(GPUX_LIB_FFT) + " plan creation failed");
    ok = true;
  }
  ~FftPlan() { if (ok) fftDestroy(h); }
};
#endif

}  // namespace

ReferenceResult benchmarkReference(Workload& w, int warmup, int iterations) {
  ReferenceResult r;
  Stream stream;
  const std::string name = w.name();
  const size_t n = w.size();
  if (n == 0) { r.note = "workload not set up"; return r; }

  if (name == "matmul" || name == "transpose" || name == "gemv") {
#ifdef GPUX_HAVE_CUBLAS
    CublasHandle h;
    cublasCheck(blasSetStream(h.h, stream), "blasSetStream");
#if !defined(GPUX_BACKEND_HIP)
    cublasCheck(cublasSetMathMode(h.h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");  // FP32, no TF32
#endif
    const float one = 1.0f, zero = 0.0f;
    const int ni = static_cast<int>(n);
    auto A = static_cast<const float*>(w.deviceInput(0));
    auto C = static_cast<float*>(w.deviceOutput(0));
    if (name == "gemv") {
      auto x = static_cast<const float*>(w.deviceInput(1));
      // Row-major y = A*x is the column-major product A^T * x.
      r.ms = timeIt([&](gpuStream_t) {
        cublasCheck(blasSgemv(h.h, BLAS_OP_T, ni, ni, &one, A, ni, x, 1, &zero, C, 1), "blasSgemv");
      }, stream, warmup, iterations);
      r.library = GPUX_LIB_BLAS " sgemv (FP32)";
    } else if (name == "matmul") {
      auto B = static_cast<const float*>(w.deviceInput(1));
      // Row-major C = A*B equals column-major C^T = B^T * A^T.
      r.ms = timeIt([&](gpuStream_t) {
        cublasCheck(blasSgemm(h.h, BLAS_OP_N, BLAS_OP_N, ni, ni, ni, &one, B, ni, A, ni, &zero, C, ni), "blasSgemm");
      }, stream, warmup, iterations);
      r.library = GPUX_LIB_BLAS " sgemm (FP32, no TF32)";
    } else {
      r.ms = timeIt([&](gpuStream_t) {
        cublasCheck(blasSgeam(h.h, BLAS_OP_T, BLAS_OP_N, ni, ni, &one, A, ni, &zero, A, ni, C, ni), "blasSgeam");
      }, stream, warmup, iterations);
      r.library = GPUX_LIB_BLAS " sgeam (transpose)";
    }
    r.available = true;
#else
    r.note = "built without " GPUX_LIB_BLAS " (-DGPUX_WITH_CUBLAS=ON to enable)";
    return r;
#endif
#if defined(GPUX_HAVE_VENDOR_PRIM)
  } else if (name == "reduction") {
    auto in = static_cast<const float*>(w.deviceInput(0));
    auto out = static_cast<float*>(w.deviceOutput(0));
    size_t tmpBytes = 0;
    GPUX_CUDA_CHECK(vcub::DeviceReduce::Sum(nullptr, tmpBytes, in, out, static_cast<int>(n), stream.get()));
    DeviceBuffer<unsigned char> tmp(std::max<size_t>(tmpBytes, 1));
    r.ms = timeIt([&](gpuStream_t s) {
      GPUX_CUDA_CHECK(vcub::DeviceReduce::Sum(tmp.get(), tmpBytes, in, out, static_cast<int>(n), s));
    }, stream, warmup, iterations);
    r.library = GPUX_LIB_PRIM " DeviceReduce::Sum";
    r.available = true;
  } else if (name == "scan") {
    auto in = static_cast<const int*>(w.deviceInput(0));
    auto out = static_cast<int*>(w.deviceOutput(0));
    size_t tmpBytes = 0;
    GPUX_CUDA_CHECK(vcub::DeviceScan::InclusiveSum(nullptr, tmpBytes, in, out, static_cast<int>(n), stream.get()));
    DeviceBuffer<unsigned char> tmp(std::max<size_t>(tmpBytes, 1));
    r.ms = timeIt([&](gpuStream_t s) {
      GPUX_CUDA_CHECK(vcub::DeviceScan::InclusiveSum(tmp.get(), tmpBytes, in, out, static_cast<int>(n), s));
    }, stream, warmup, iterations);
    r.library = GPUX_LIB_PRIM " DeviceScan::InclusiveSum";
    r.available = true;
  } else if (name == "histogram") {
    auto in = static_cast<const unsigned*>(w.deviceInput(0));
    auto hist = static_cast<unsigned*>(w.deviceOutput(0));
    size_t tmpBytes = 0;
    const int levels = 257;
    const unsigned lo = 0, hi = 256;
    GPUX_CUDA_CHECK(vcub::DeviceHistogram::HistogramEven(nullptr, tmpBytes, in, hist, levels, lo, hi,
                                                        static_cast<int>(n), stream.get()));
    DeviceBuffer<unsigned char> tmp(std::max<size_t>(tmpBytes, 1));
    r.ms = timeIt([&](gpuStream_t s) {
      GPUX_CUDA_CHECK(vcub::DeviceHistogram::HistogramEven(tmp.get(), tmpBytes, in, hist, levels, lo, hi,
                                                          static_cast<int>(n), s));
    }, stream, warmup, iterations);
    r.library = GPUX_LIB_PRIM " DeviceHistogram::HistogramEven";
    r.available = true;
  } else if (name == "saxpy") {
    auto x = static_cast<const float*>(w.deviceInput(0));
    auto y = static_cast<const float*>(w.deviceInput(1));
    auto z = static_cast<float*>(w.deviceOutput(0));
    r.ms = timeIt([&](gpuStream_t s) {
      thrust::transform(GPUX_THRUST_PAR.on(s), x, x + n, y, z, SaxpyOp{1.7f});
    }, stream, warmup, iterations);
    r.library = GPUX_LIB_THRUST " transform (a*x+y)";
    r.available = true;
  } else if (name == "radixsort" || name == "bitonicsort") {
    auto in = static_cast<const unsigned*>(w.deviceInput(0));
    auto out = static_cast<unsigned*>(w.deviceOutput(0));
    size_t tmpBytes = 0;
    GPUX_CUDA_CHECK(vcub::DeviceRadixSort::SortKeys(nullptr, tmpBytes, in, out, static_cast<int>(n), 0, 32,
                                                    stream.get()));
    DeviceBuffer<unsigned char> tmp(std::max<size_t>(tmpBytes, 1));
    r.ms = timeIt([&](gpuStream_t s) {
      GPUX_CUDA_CHECK(vcub::DeviceRadixSort::SortKeys(tmp.get(), tmpBytes, in, out, static_cast<int>(n), 0, 32, s));
    }, stream, warmup, iterations);
    r.library = GPUX_LIB_PRIM " DeviceRadixSort::SortKeys";
    r.available = true;
  } else if (name == "gather" || name == "scatter") {
    auto in = static_cast<const float*>(w.deviceInput(0));
    auto idx = static_cast<const int*>(w.deviceInput(1));
    auto out = static_cast<float*>(w.deviceOutput(0));
    if (name == "gather") {
      r.ms = timeIt([&](gpuStream_t s) { thrust::gather(GPUX_THRUST_PAR.on(s), idx, idx + n, in, out); },
                    stream, warmup, iterations);
      r.library = GPUX_LIB_THRUST " gather";
    } else {
      r.ms = timeIt([&](gpuStream_t s) { thrust::scatter(GPUX_THRUST_PAR.on(s), in, in + n, idx, out); },
                    stream, warmup, iterations);
      r.library = GPUX_LIB_THRUST " scatter";
    }
    r.available = true;
#endif
#ifdef GPUX_HAVE_VENDOR_FFT
  } else if (name == "fft") {
    // Out-of-place 1-D C2C forward transforms leave the input intact.
    auto in = const_cast<fftComplex_t*>(static_cast<const fftComplex_t*>(w.deviceInput(0)));
    auto out = static_cast<fftComplex_t*>(w.deviceOutput(0));
    FftPlan plan(static_cast<int>(n));
    if (fftSetStream(plan.h, stream.get()) != FFT_SUCCESS) throw Error(std::string(GPUX_LIB_FFT) + " set stream failed");
    r.ms = timeIt([&](gpuStream_t) {
      if (fftExecC2C(plan.h, in, out, FFT_FORWARD) != FFT_SUCCESS) throw Error(std::string(GPUX_LIB_FFT) + " exec failed");
    }, stream, warmup, iterations);
    r.library = GPUX_LIB_FFT " C2C forward";
    r.available = true;
#endif
  } else {
    r.note = "no library reference for '" + name + "'";
    return r;
  }
  GPUX_CHECK_LAUNCH();
  GPUX_CUDA_CHECK(gpuStreamSynchronize(stream));
  try {
    r.validation = w.validate();  // checks the library's output with GPUX's CPU reference
    r.validated = true;
  } catch (const Error&) {
    r.validated = false;
  }
  return r;
}

}  // namespace gpux
