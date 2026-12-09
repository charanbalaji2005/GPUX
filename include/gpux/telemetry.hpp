#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "gpux/nvml.hpp"

namespace gpux {

struct TimedTelemetry {
  double tSeconds = 0.0;  ///< seconds since sampler start
  Telemetry t;
};

/// Background NVML sampling thread.
class TelemetrySampler {
 public:
  TelemetrySampler(const DeviceInfo& dev, int intervalMs);
  ~TelemetrySampler();
  void start();
  void stop();
  std::vector<TimedTelemetry> samples() const;
  /// Trapezoidal integral of power over the samples (joules); 0 if no power data.
  double integratedEnergyJ() const;

 private:
  void loop();
  DeviceInfo dev_;
  int intervalMs_;
  std::thread th_;
  std::atomic<bool> running_{false};
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::vector<TimedTelemetry> samples_;
  std::chrono::steady_clock::time_point t0_;
};

}  // namespace gpux
