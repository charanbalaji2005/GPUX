#include "gpux/device.hpp"

#include "gpux/gpu_runtime.hpp"

#include <cstdio>

#include "gpux/error.hpp"

namespace gpux {

namespace {
#if defined(GPUX_BACKEND_HIP)
constexpr const char* kSmiTool = "amd-smi";
#else
constexpr const char* kSmiTool = "nvidia-smi";
#endif

int attr(gpuDeviceAttr a, int dev) {
  int v = 0;
  if (gpuDeviceGetAttribute(&v, a, dev) != gpuSuccess) {
    (void)gpuGetLastError();  // attribute unknown to this driver: report as 0 ("N/A")
    return 0;
  }
  return v;
}
}  // namespace

#if defined(GPUX_BACKEND_HIP)
// "gfx1100:sramecc-:xnack-" -> "gfx1100"
std::string amdTarget(const char* gcnArchName) {
  std::string t = gcnArchName ? gcnArchName : "";
  const auto colon = t.find(':');
  return colon == std::string::npos ? t : t.substr(0, colon);
}

std::string amdFamily(const std::string& gfx) {
  auto starts = [&](const char* p) { return gfx.rfind(p, 0) == 0; };
  if (starts("gfx94") || starts("gfx95")) return "CDNA 3";
  if (starts("gfx90a")) return "CDNA 2";
  if (starts("gfx908")) return "CDNA";
  if (starts("gfx12")) return "RDNA 4";
  if (starts("gfx11")) return "RDNA 3";
  if (starts("gfx103")) return "RDNA 2";
  if (starts("gfx101")) return "RDNA";
  if (starts("gfx9")) return "GCN 5 (Vega)";
  return "AMD " + gfx;
}
#endif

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
  gpuError_t e = gpuGetDeviceCount(&n);
  if (e == gpuErrorNoDevice || e == gpuErrorInsufficientDriver) {
    (void)gpuGetLastError();
    if (e == gpuErrorInsufficientDriver) {
      int drv = 0;
      if (gpuDriverGetVersion(&drv) != gpuSuccess) (void)gpuGetLastError();
      if (drv == 0)
        throw GpuError(e, std::string("no ") + GPUX_VENDOR_NAME + " GPU driver found. Install the driver (check with " +
                              kSmiTool + ").");
      int rt = 0;
      (void)gpuRuntimeGetVersion(&rt);
      throw GpuError(e, std::string("the ") + GPUX_VENDOR_NAME + " driver supports " + GPUX_BACKEND_NAME + " " +
                            RuntimeVersions::format(drv) + " but GPUX was built with " + GPUX_BACKEND_NAME + " " +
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
    throw UsageError("device index " + std::to_string(i) + " out of range (found " + std::to_string(n) + " GPU device(s))");
  gpuDeviceProp p{};
  GPUX_CUDA_CHECK(gpuGetDeviceProperties(&p, i));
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
  if (gpuDeviceGetPCIBusId(bus, sizeof bus, i) == gpuSuccess) d.pciBusId = bus;
  else (void)gpuGetLastError();
  d.ccMajor = attr(gpuDevAttrComputeCapabilityMajor, i);
  d.ccMinor = attr(gpuDevAttrComputeCapabilityMinor, i);
  d.backend = GPUX_BACKEND_NAME;
  d.vendor = GPUX_VENDOR_NAME;
  d.smCount = attr(gpuDevAttrMultiProcessorCount, i);
#if defined(GPUX_BACKEND_HIP)
  d.target = amdTarget(p.gcnArchName);
  d.architecture = amdFamily(d.target);
  // 64 FP32 lanes per compute unit; RDNA 3/4 can dual-issue FP32, which doubles the peak.
  d.coresPerSM = (d.target.rfind("gfx11", 0) == 0 || d.target.rfind("gfx12", 0) == 0) ? 128 : 64;
#else
  d.target = "sm_" + std::to_string(d.ccMajor) + std::to_string(d.ccMinor);
  d.architecture = architectureName(d.ccMajor, d.ccMinor);
  d.coresPerSM = fp32CoresPerSM(d.ccMajor, d.ccMinor);
#endif
  d.warpSize = attr(gpuDevAttrWarpSize, i);
  d.maxThreadsPerBlock = attr(gpuDevAttrMaxThreadsPerBlock, i);
  d.maxThreadsPerSM = attr(gpuDevAttrMaxThreadsPerMultiProcessor, i);
  d.maxBlocksPerSM = attr(gpuDevAttrMaxBlocksPerMultiprocessor, i);
  d.maxBlockDim[0] = attr(gpuDevAttrMaxBlockDimX, i);
  d.maxBlockDim[1] = attr(gpuDevAttrMaxBlockDimY, i);
  d.maxBlockDim[2] = attr(gpuDevAttrMaxBlockDimZ, i);
  d.maxGridDim[0] = attr(gpuDevAttrMaxGridDimX, i);
  d.maxGridDim[1] = attr(gpuDevAttrMaxGridDimY, i);
  d.maxGridDim[2] = attr(gpuDevAttrMaxGridDimZ, i);
  d.sharedPerBlock = static_cast<size_t>(attr(gpuDevAttrMaxSharedMemoryPerBlock, i));
  d.sharedPerBlockOptin = static_cast<size_t>(attr(gpuDevAttrMaxSharedMemoryPerBlockOptin, i));
  d.sharedPerSM = static_cast<size_t>(attr(gpuDevAttrMaxSharedMemoryPerMultiprocessor, i));
  d.regsPerBlock = attr(gpuDevAttrMaxRegistersPerBlock, i);
  d.regsPerSM = attr(gpuDevAttrMaxRegistersPerMultiprocessor, i);
  d.l2Bytes = static_cast<size_t>(attr(gpuDevAttrL2CacheSize, i));
  d.totalMemBytes = p.totalGlobalMem;
  d.memBusWidthBits = attr(gpuDevAttrGlobalMemoryBusWidth, i);
  d.memClockKHz = attr(gpuDevAttrMemoryClockRate, i);
  d.smClockKHz = attr(gpuDevAttrClockRate, i);
  d.asyncEngines = attr(gpuDevAttrAsyncEngineCount, i);
  d.concurrentKernels = attr(gpuDevAttrConcurrentKernels, i) != 0;
  d.cooperativeLaunch = attr(gpuDevAttrCooperativeLaunch, i) != 0;
  d.managedMemory = attr(gpuDevAttrManagedMemory, i) != 0;
  d.concurrentManagedAccess = attr(gpuDevAttrConcurrentManagedAccess, i) != 0;
#if defined(GPUX_BACKEND_HIP) || CUDART_VERSION >= 11020
  d.memoryPools = attr(gpuDevAttrMemoryPoolsSupported, i) != 0;
#endif
  d.integrated = attr(gpuDevAttrIntegrated, i) != 0;
  d.eccEnabled = attr(gpuDevAttrEccEnabled, i) != 0;
  d.unifiedAddressing = attr(gpuDevAttrUnifiedAddressing, i) != 0;
  d.tccDriver = attr(gpuDevAttrTccDriver, i) != 0;
#if defined(GPUX_BACKEND_HIP)
  // Matrix cores: CDNA (MFMA) and RDNA 3+ (WMMA).
  d.tensorCoresByArch = d.architecture.rfind("CDNA", 0) == 0 || d.architecture == "RDNA 3" || d.architecture == "RDNA 4";
#else
  // Tensor Cores exist from Volta (7.0) on, but some SKUs (e.g. GTX 16-series, cc 7.5) omit them.
  d.tensorCoresByArch = d.ccMajor >= 7;
#endif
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
  if (gpuDriverGetVersion(&r.driverApi) != gpuSuccess) { (void)gpuGetLastError(); r.driverApi = 0; }
  if (gpuRuntimeGetVersion(&r.runtime) != gpuSuccess) { (void)gpuGetLastError(); r.runtime = 0; }
  return r;
}

void memoryInfo(size_t& freeBytes, size_t& totalBytes) {
  GPUX_CUDA_CHECK(gpuMemGetInfo(&freeBytes, &totalBytes));
}

void selectDevice(int index) {
  int n = deviceCount();
  if (n == 0)
    throw Error(std::string("no ") + GPUX_VENDOR_NAME + " GPU detected by the " + GPUX_BACKEND_NAME +
                " runtime (check the driver with " + kSmiTool + ")");
  if (index < 0 || index >= n)
    throw UsageError("device index " + std::to_string(index) + " out of range (found " + std::to_string(n) + ")");
  GPUX_CUDA_CHECK(gpuSetDevice(index));
}

}  // namespace gpux
