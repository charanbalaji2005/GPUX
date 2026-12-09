#include "gpux/device.hpp"

#include <cuda_runtime.h>

#include <cstdio>

#include "gpux/error.hpp"

namespace gpux {

namespace {
int attr(cudaDeviceAttr a, int dev) {
  int v = 0;
  if (cudaDeviceGetAttribute(&v, a, dev) != cudaSuccess) {
    (void)cudaGetLastError();  // attribute unknown to this driver: report as 0 ("N/A")
    return 0;
  }
  return v;
}
}  // namespace

std::string architectureName(int major, int minor) {
  switch (major) {
    case 3: return "Kepler";
    case 5: return "Maxwell";
    case 6: return "Pascal";
    case 7: return minor >= 5 ? "Turing" : "Volta";
    case 8: return minor == 9 ? "Ada Lovelace" : "Ampere";
    case 9: return "Hopper";
    case 10: case 11: case 12: return "Blackwell";
    default: return "Unknown (cc " + std::to_string(major) + "." + std::to_string(minor) + ")";
  }
}

int fp32CoresPerSM(int major, int minor) {
  // Published FP32 lanes per SM. Unknown (future) architectures return 0 so the
  // UI shows N/A rather than an invented core count.
  switch (major) {
    case 3: return 192;
    case 5: return 128;
    case 6: return minor == 0 ? 64 : 128;
    case 7: return 64;
    case 8: return minor == 0 ? 64 : 128;
    case 9: return 128;
    case 10: case 12: return 128;
    default: return 0;
  }
}

double DeviceInfo::theoreticalBandwidthGBs() const {
  if (memClockKHz <= 0 || memBusWidthBits <= 0) return 0.0;
  // Double data rate: 2 transfers per reported memory clock (CUDA deviceQuery convention).
  return 2.0 * memClockKHz * 1e3 * (memBusWidthBits / 8.0) / 1e9;
}

double DeviceInfo::theoreticalFp32Gflops() const {
  if (coresPerSM <= 0 || smClockKHz <= 0) return 0.0;
  return static_cast<double>(smCount) * coresPerSM * 2.0 * smClockKHz * 1e3 / 1e9;
}

std::string RuntimeVersions::format(int v) {
  if (v <= 0) return "N/A";
  return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
}

int deviceCount() {
  int n = 0;
  cudaError_t e = cudaGetDeviceCount(&n);
  if (e == cudaErrorNoDevice || e == cudaErrorInsufficientDriver) {
    (void)cudaGetLastError();
    if (e == cudaErrorInsufficientDriver) {
      int drv = 0;
      if (cudaDriverGetVersion(&drv) != cudaSuccess) (void)cudaGetLastError();
      if (drv == 0)
        throw CudaError(e, "no NVIDIA driver found. Install the NVIDIA GPU driver (check with 'nvidia-smi').");
      int rt = 0;
      (void)cudaRuntimeGetVersion(&rt);
      throw CudaError(e, "the NVIDIA driver supports CUDA " + RuntimeVersions::format(drv) + " but GPUX was built with CUDA " +
                             RuntimeVersions::format(rt) + ". Update the GPU driver.");
    }
    return 0;
  }
  GPUX_CUDA_CHECK(e);
  return n;
}

DeviceInfo queryDevice(int i) {
  int n = deviceCount();
  if (i < 0 || i >= n)
    throw UsageError("device index " + std::to_string(i) + " out of range (found " + std::to_string(n) + " CUDA device(s))");
  cudaDeviceProp p{};
  GPUX_CUDA_CHECK(cudaGetDeviceProperties(&p, i));
  DeviceInfo d;
  d.index = i;
  d.name = p.name;
  char uuid[64];
  const unsigned char* u = reinterpret_cast<const unsigned char*>(p.uuid.bytes);
  std::snprintf(uuid, sizeof uuid,
                "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0], u[1],
                u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
  d.uuid = uuid;
  char bus[32] = {0};
  if (cudaDeviceGetPCIBusId(bus, sizeof bus, i) == cudaSuccess) d.pciBusId = bus;
  else (void)cudaGetLastError();
  d.ccMajor = attr(cudaDevAttrComputeCapabilityMajor, i);
  d.ccMinor = attr(cudaDevAttrComputeCapabilityMinor, i);
  d.architecture = architectureName(d.ccMajor, d.ccMinor);
  d.smCount = attr(cudaDevAttrMultiProcessorCount, i);
  d.coresPerSM = fp32CoresPerSM(d.ccMajor, d.ccMinor);
  d.warpSize = attr(cudaDevAttrWarpSize, i);
  d.maxThreadsPerBlock = attr(cudaDevAttrMaxThreadsPerBlock, i);
  d.maxThreadsPerSM = attr(cudaDevAttrMaxThreadsPerMultiProcessor, i);
  d.maxBlocksPerSM = attr(cudaDevAttrMaxBlocksPerMultiprocessor, i);
  d.maxBlockDim[0] = attr(cudaDevAttrMaxBlockDimX, i);
  d.maxBlockDim[1] = attr(cudaDevAttrMaxBlockDimY, i);
  d.maxBlockDim[2] = attr(cudaDevAttrMaxBlockDimZ, i);
  d.maxGridDim[0] = attr(cudaDevAttrMaxGridDimX, i);
  d.maxGridDim[1] = attr(cudaDevAttrMaxGridDimY, i);
  d.maxGridDim[2] = attr(cudaDevAttrMaxGridDimZ, i);
  d.sharedPerBlock = static_cast<size_t>(attr(cudaDevAttrMaxSharedMemoryPerBlock, i));
  d.sharedPerBlockOptin = static_cast<size_t>(attr(cudaDevAttrMaxSharedMemoryPerBlockOptin, i));
  d.sharedPerSM = static_cast<size_t>(attr(cudaDevAttrMaxSharedMemoryPerMultiprocessor, i));
  d.regsPerBlock = attr(cudaDevAttrMaxRegistersPerBlock, i);
  d.regsPerSM = attr(cudaDevAttrMaxRegistersPerMultiprocessor, i);
  d.l2Bytes = static_cast<size_t>(attr(cudaDevAttrL2CacheSize, i));
  d.totalMemBytes = p.totalGlobalMem;
  d.memBusWidthBits = attr(cudaDevAttrGlobalMemoryBusWidth, i);
  d.memClockKHz = attr(cudaDevAttrMemoryClockRate, i);
  d.smClockKHz = attr(cudaDevAttrClockRate, i);
  d.asyncEngines = attr(cudaDevAttrAsyncEngineCount, i);
  d.concurrentKernels = attr(cudaDevAttrConcurrentKernels, i) != 0;
  d.cooperativeLaunch = attr(cudaDevAttrCooperativeLaunch, i) != 0;
  d.managedMemory = attr(cudaDevAttrManagedMemory, i) != 0;
  d.concurrentManagedAccess = attr(cudaDevAttrConcurrentManagedAccess, i) != 0;
#if CUDART_VERSION >= 11020
  d.memoryPools = attr(cudaDevAttrMemoryPoolsSupported, i) != 0;
#endif
  d.integrated = attr(cudaDevAttrIntegrated, i) != 0;
  d.eccEnabled = attr(cudaDevAttrEccEnabled, i) != 0;
  d.unifiedAddressing = attr(cudaDevAttrUnifiedAddressing, i) != 0;
  d.tccDriver = attr(cudaDevAttrTccDriver, i) != 0;
  // Tensor Cores exist from Volta (7.0) on, but some SKUs (e.g. GTX 16-series, cc 7.5) omit them.
  d.tensorCoresByArch = d.ccMajor >= 7;
  return d;
}

std::vector<DeviceInfo> queryAllDevices() {
  std::vector<DeviceInfo> v;
  int n = deviceCount();
  for (int i = 0; i < n; ++i) v.push_back(queryDevice(i));
  return v;
}

RuntimeVersions runtimeVersions() {
  RuntimeVersions r;
  if (cudaDriverGetVersion(&r.driverApi) != cudaSuccess) { (void)cudaGetLastError(); r.driverApi = 0; }
  if (cudaRuntimeGetVersion(&r.runtime) != cudaSuccess) { (void)cudaGetLastError(); r.runtime = 0; }
  return r;
}

void memoryInfo(size_t& freeBytes, size_t& totalBytes) {
  GPUX_CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
}

void selectDevice(int index) {
  int n = deviceCount();
  if (n == 0) throw Error("no CUDA-capable NVIDIA GPU detected (check the driver with nvidia-smi)");
  if (index < 0 || index >= n)
    throw UsageError("device index " + std::to_string(index) + " out of range (found " + std::to_string(n) + ")");
  GPUX_CUDA_CHECK(cudaSetDevice(index));
}

}  // namespace gpux
