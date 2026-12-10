#include "gpux/cost_model.hpp"

#include <algorithm>
#include <cmath>

#include "gpux/gpu_runtime.hpp"

#include "gpux/error.hpp"

namespace gpux {

Prediction predict(const Workload& w, const LaunchConfig& cfg, const DeviceInfo& dev) {
  Prediction p;
  ResourceInfo r;
  try {
    r = w.resources(cfg);
  } catch (const Error& e) {
    p.reason = e.what();
    return p;
  }
  if (!r.kernel || r.threadsPerBlock <= 0) { p.reason = "no kernel for configuration"; return p; }

  gpuFuncAttributes a{};
  gpuError_t e = gpuFuncGetAttributes(&a, r.kernel);
  if (e != gpuSuccess) {
    (void)gpuGetLastError();
    p.reason = std::string("kernel not runnable on this GPU (") + gpuGetErrorString(e) + ")";
    return p;
  }
  p.registersPerThread = a.numRegs;
  p.staticSmemBytes = a.sharedSizeBytes;
  if (r.threadsPerBlock > dev.maxThreadsPerBlock) { p.reason = "block exceeds device thread limit"; return p; }
  if (r.threadsPerBlock > a.maxThreadsPerBlock) { p.reason = "block exceeds kernel thread limit (register pressure)"; return p; }
  if (a.sharedSizeBytes + r.dynamicSmemBytes > dev.sharedPerBlock) { p.reason = "shared memory per block exceeded"; return p; }
  if (r.gridBlocks == 0) { p.reason = "empty grid"; return p; }

  int active = 0;
  e = gpuOccupancyMaxActiveBlocksPerMultiprocessor(&active, r.kernel, r.threadsPerBlock, r.dynamicSmemBytes);
  if (e != gpuSuccess || active <= 0) {
    (void)gpuGetLastError();
    p.reason = "zero occupancy (resources exceed one SM)";
    return p;
  }
  p.activeBlocksPerSM = active;
  const double maxThreads = dev.maxThreadsPerSM > 0 ? dev.maxThreadsPerSM : 2048.0;
  p.occupancy = std::min(1.0, active * static_cast<double>(r.threadsPerBlock) / maxThreads);

  const double slots = static_cast<double>(active) * std::max(1, dev.smCount);
  const double blocks = static_cast<double>(r.gridBlocks);
  const double waves = std::ceil(blocks / slots);
  p.waveEfficiency = blocks / (waves * slots);

  // Roofline: time is bounded by DRAM traffic or (instruction-weighted) FP32 work.
  const Traffic t = w.modeledTraffic(cfg);
  double bw = dev.theoreticalBandwidthGBs();
  if (bw <= 0) bw = 200.0;  // conservative default when the driver does not report clocks
  double peak = dev.theoreticalFp32Gflops();
  if (peak <= 0) peak = std::max(1, dev.smCount) * 128.0 * 2.0 * 1.5;
  const double tMem = t.bytes / (bw * 1e9) * 1e3;
  const double tComp = t.flops / (peak * 1e9) * 1e3;
  // Latency hiding saturates around 50% theoretical occupancy.
  const double hiding = std::min(1.0, 0.4 + 1.2 * p.occupancy);
  const double launchMs = 0.004 * r.launches;
  p.ms = std::max(tMem, tComp) / (hiding * std::max(p.waveEfficiency, 0.05)) + launchMs;
  p.boundMs = std::max(tMem, tComp) + launchMs;
  p.feasible = true;
  return p;
}

}  // namespace gpux
