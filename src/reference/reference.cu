// Library reference timings (cuBLAS, CUB, Thrust) on the workload's own device buffers.
// Kept separate from GPUX kernels: used only for comparison, never for selection.
#include <cub/cub.cuh>
#include <thrust/execution_policy.h>
#include <thrust/transform.h>

#include <algorithm>
#include <functional>

#ifdef GPUX_HAVE_CUBLAS
#include <cublas_v2.h>
#endif

#include "gpux/memory.hpp"
#include "gpux/reference.hpp"

namespace gpux {
namespace {

struct SaxpyOp {
  float a;
  __host__ __device__ float operator()(float x, float y) const { return fmaf(a, x, y); }
};

Summary timeIt(const std::function<void(cudaStream_t)>& fn, cudaStream_t s, int warmup, int iterations) {
  Event a, b;
  for (int i = 0; i < std::max(1, warmup); ++i) fn(s);
  GPUX_CUDA_CHECK(cudaStreamSynchronize(s));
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
void cublasCheck(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS) throw Error(std::string("cuBLAS error ") + std::to_string(static_cast<int>(st)) + " in " + what);
}
struct CublasHandle {
  cublasHandle_t h = nullptr;
  CublasHandle() { cublasCheck(cublasCreate(&h), "cublasCreate"); }
  ~CublasHandle() { if (h) cublasDestroy(h); }
};
#endif

}  // namespace

ReferenceResult benchmarkReference(Workload& w, int warmup, int iterations) {
  ReferenceResult r;
  Stream stream;
  const std::string name = w.name();
  const size_t n = w.size();
  if (n == 0) { r.note = "workload not set up"; return r; }

  if (name == "matmul" || name == "transpose") {
#ifdef GPUX_HAVE_CUBLAS
    CublasHandle h;
    cublasCheck(cublasSetStream(h.h, stream), "cublasSetStream");
    cublasCheck(cublasSetMathMode(h.h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");  // FP32, no TF32
    const float one = 1.0f, zero = 0.0f;
    const int ni = static_cast<int>(n);
    auto A = static_cast<const float*>(w.deviceInput(0));
    auto C = static_cast<float*>(w.deviceOutput(0));
    if (name == "matmul") {
      auto B = static_cast<const float*>(w.deviceInput(1));
      // Row-major C = A*B equals column-major C^T = B^T * A^T.
      r.ms = timeIt([&](cudaStream_t) {
        cublasCheck(cublasSgemm(h.h, CUBLAS_OP_N, CUBLAS_OP_N, ni, ni, ni, &one, B, ni, A, ni, &zero, C, ni), "cublasSgemm");
      }, stream, warmup, iterations);
      r.library = "cuBLAS sgemm (FP32, no TF32)";
    } else {
      r.ms = timeIt([&](cudaStream_t) {
        cublasCheck(cublasSgeam(h.h, CUBLAS_OP_T, CUBLAS_OP_N, ni, ni, &one, A, ni, &zero, A, ni, C, ni), "cublasSgeam");
      }, stream, warmup, iterations);
      r.library = "cuBLAS sgeam (transpose)";
    }
    r.available = true;
#else
    r.note = "built without cuBLAS (-DGPUX_WITH_CUBLAS=ON to enable)";
    return r;
#endif
  } else if (name == "reduction") {
    auto in = static_cast<const float*>(w.deviceInput(0));
    auto out = static_cast<float*>(w.deviceOutput(0));
    size_t tmpBytes = 0;
    GPUX_CUDA_CHECK(cub::DeviceReduce::Sum(nullptr, tmpBytes, in, out, static_cast<int>(n), stream.get()));
    DeviceBuffer<unsigned char> tmp(std::max<size_t>(tmpBytes, 1));
    r.ms = timeIt([&](cudaStream_t s) {
      GPUX_CUDA_CHECK(cub::DeviceReduce::Sum(tmp.get(), tmpBytes, in, out, static_cast<int>(n), s));
    }, stream, warmup, iterations);
    r.library = "CUB DeviceReduce::Sum";
    r.available = true;
  } else if (name == "scan") {
    auto in = static_cast<const int*>(w.deviceInput(0));
    auto out = static_cast<int*>(w.deviceOutput(0));
    size_t tmpBytes = 0;
    GPUX_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, tmpBytes, in, out, static_cast<int>(n), stream.get()));
    DeviceBuffer<unsigned char> tmp(std::max<size_t>(tmpBytes, 1));
    r.ms = timeIt([&](cudaStream_t s) {
      GPUX_CUDA_CHECK(cub::DeviceScan::InclusiveSum(tmp.get(), tmpBytes, in, out, static_cast<int>(n), s));
    }, stream, warmup, iterations);
    r.library = "CUB DeviceScan::InclusiveSum";
    r.available = true;
  } else if (name == "histogram") {
    auto in = static_cast<const unsigned*>(w.deviceInput(0));
    auto hist = static_cast<unsigned*>(w.deviceOutput(0));
    size_t tmpBytes = 0;
    const int levels = 257;
    const unsigned lo = 0, hi = 256;
    GPUX_CUDA_CHECK(cub::DeviceHistogram::HistogramEven(nullptr, tmpBytes, in, hist, levels, lo, hi,
                                                        static_cast<int>(n), stream.get()));
    DeviceBuffer<unsigned char> tmp(std::max<size_t>(tmpBytes, 1));
    r.ms = timeIt([&](cudaStream_t s) {
      GPUX_CUDA_CHECK(cub::DeviceHistogram::HistogramEven(tmp.get(), tmpBytes, in, hist, levels, lo, hi,
                                                          static_cast<int>(n), s));
    }, stream, warmup, iterations);
    r.library = "CUB DeviceHistogram::HistogramEven";
    r.available = true;
  } else if (name == "saxpy") {
    auto x = static_cast<const float*>(w.deviceInput(0));
    auto y = static_cast<const float*>(w.deviceInput(1));
    auto z = static_cast<float*>(w.deviceOutput(0));
    r.ms = timeIt([&](cudaStream_t s) {
      thrust::transform(thrust::cuda::par.on(s), x, x + n, y, z, SaxpyOp{1.7f});
    }, stream, warmup, iterations);
    r.library = "Thrust transform (a*x+y)";
    r.available = true;
  } else {
    r.note = "no library reference for '" + name + "'";
    return r;
  }
  GPUX_CHECK_LAUNCH();
  GPUX_CUDA_CHECK(cudaStreamSynchronize(stream));
  try {
    r.validation = w.validate();  // checks the library's output with GPUX's CPU reference
    r.validated = true;
  } catch (const Error&) {
    r.validated = false;
  }
  return r;
}

}  // namespace gpux
