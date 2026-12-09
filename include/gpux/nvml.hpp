#pragma once
// NVML is loaded dynamically at runtime (libnvidia-ml.so.1 / nvml.dll), so the
// binary has no link-time NVML dependency and degrades gracefully to "N/A".
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "gpux/device.hpp"

namespace gpux {

struct Telemetry {
  bool valid = false;
  std::optional<double> temperatureC;
  std::optional<double> powerW;
  std::optional<double> powerLimitW;
  std::optional<unsigned> smClockMHz, memClockMHz, graphicsClockMHz;
  std::optional<unsigned> maxSmClockMHz, maxMemClockMHz;
  std::optional<unsigned> utilGpuPct, utilMemPct;
  std::optional<unsigned long long> memUsedBytes, memTotalBytes;
  std::optional<unsigned long long> throttleReasons;  ///< NVML clock-event bitmask
  std::optional<unsigned> fanPct;
  std::optional<int> pstate;
  std::optional<unsigned> pcieGen, pcieWidth;
};

class Nvml {
 public:
  static Nvml& instance();
  bool available() const { return ok_; }
  const std::string& error() const { return err_; }
  std::string driverVersion() const;
  Telemetry sample(const DeviceInfo& dev) const;
  /// Total energy since driver load in millijoules (Volta+ and driver support).
  std::optional<unsigned long long> energyMilliJoules(const DeviceInfo& dev) const;

  ~Nvml();
  Nvml(const Nvml&) = delete;
  Nvml& operator=(const Nvml&) = delete;

 private:
  Nvml();
  void* handleFor(const DeviceInfo& dev) const;
  bool ok_ = false;
  std::string err_;
  void* lib_ = nullptr;
  struct Fns;
  Fns* fn_ = nullptr;
};

/// Human-readable names of the bits set in an NVML throttle/clock-event mask.
std::vector<std::string> decodeThrottleReasons(unsigned long long mask);
/// True if any bit indicates thermal or power capping (not idle / app clocks).
bool isPerformanceLimiting(unsigned long long mask);

}  // namespace gpux
