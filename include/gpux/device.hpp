#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace gpux {

/// Static capabilities of one GPU (queried via the CUDA or HIP runtime).
/// "SM" fields mean streaming multiprocessors on NVIDIA and compute units on AMD;
/// warpSize is 32 on NVIDIA and 32 or 64 (wavefront) on AMD.
struct DeviceInfo {
  int index = 0;
  std::string name;
  std::string backend;     ///< "CUDA" or "HIP"
  std::string vendor;      ///< "NVIDIA" or "AMD"
  std::string target;      ///< compiler target: "sm_89", "gfx1100", ...
  std::string uuid;        ///< "GPU-xxxxxxxx-..." (same format as nvidia-smi)
  std::string pciBusId;    ///< "0000:01:00.0"
  std::string architecture;
  int ccMajor = 0, ccMinor = 0;
  int smCount = 0;
  int coresPerSM = 0;      ///< FP32 lanes per SM derived from architecture; 0 = unknown
  int warpSize = 32;
  int maxThreadsPerBlock = 0;
  int maxThreadsPerSM = 0;
  int maxBlocksPerSM = 0;
  int maxBlockDim[3] = {0, 0, 0};
  int maxGridDim[3] = {0, 0, 0};
  size_t sharedPerBlock = 0;
  size_t sharedPerBlockOptin = 0;
  size_t sharedPerSM = 0;
  int regsPerBlock = 0;
  int regsPerSM = 0;
  size_t l2Bytes = 0;
  size_t totalMemBytes = 0;
  int memBusWidthBits = 0;
  int memClockKHz = 0;     ///< 0 if not reported
  int smClockKHz = 0;      ///< peak SM clock reported by the runtime; 0 if not reported
  int asyncEngines = 0;
  bool concurrentKernels = false;
  bool cooperativeLaunch = false;
  bool managedMemory = false;
  bool concurrentManagedAccess = false;
  bool memoryPools = false;  ///< gpuMallocAsync supported
  bool integrated = false;
  bool eccEnabled = false;
  bool unifiedAddressing = false;
  bool tensorCoresByArch = false;  ///< architecture generation includes Tensor Cores
  bool tccDriver = false;

  int computeCapability() const { return ccMajor * 10 + ccMinor; }
  /// Theoretical DRAM bandwidth (GB/s) from bus width and memory clock; 0 if unknown.
  double theoreticalBandwidthGBs() const;
  /// Theoretical FP32 peak (GFLOP/s) = SMs * cores/SM * 2 * clock; 0 if unknown.
  double theoreticalFp32Gflops() const;
};

struct RuntimeVersions {
  int driverApi = 0;   ///< gpuDriverGetVersion, e.g. 12040
  int runtime = 0;     ///< gpuRuntimeGetVersion
  static std::string format(int v);  ///< 12040 -> "12.4"
};

int deviceCount();
DeviceInfo queryDevice(int index);
std::vector<DeviceInfo> queryAllDevices();
RuntimeVersions runtimeVersions();
std::string architectureName(int major, int minor);
int fp32CoresPerSM(int major, int minor);
/// Free / total device memory of the *current* device.
void memoryInfo(size_t& freeBytes, size_t& totalBytes);
/// Makes `index` current and validates it.
void selectDevice(int index);

}  // namespace gpux
