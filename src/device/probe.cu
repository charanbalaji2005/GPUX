// Device probes used by `gpux doctor` / `gpux info`.
#include <vector>

#include "device/probe.hpp"
#include "gpux/memory.hpp"

namespace gpux {
namespace {
__global__ void probeAdd(const float* a, const float* b, float* c, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
}  // namespace

bool probeKernelImage(std::string& err) {
  cudaFuncAttributes a{};
  const cudaError_t e = cudaFuncGetAttributes(&a, probeAdd);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    err = cudaGetErrorString(e);
    return false;
  }
  return true;
}

bool smokeTest(std::string& err) {
  try {
    const int n = 1 << 20;
    std::vector<float> a(n), b(n), c(n);
    for (int i = 0; i < n; ++i) { a[i] = static_cast<float>(i); b[i] = static_cast<float>(2 * i); }
    DeviceBuffer<float> da(n), db(n), dc(n);
    da.upload(a.data(), n);
    db.upload(b.data(), n);
    probeAdd<<<(n + 255) / 256, 256>>>(da.get(), db.get(), dc.get(), n);
    GPUX_CHECK_LAUNCH();
    dc.download(c.data(), n);
    GPUX_CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < n; ++i)
      if (c[i] != static_cast<float>(3 * i)) { err = "wrong result at index " + std::to_string(i); return false; }
    return true;
  } catch (const std::exception& e) {
    err = e.what();
    return false;
  }
}

}  // namespace gpux
