#pragma once
#include "gpux/gpu_runtime.hpp"

#include <optional>
#include <string>
#include <vector>

#include "gpux/device.hpp"
#include "gpux/stats.hpp"
#include "gpux/workload.hpp"

namespace gpux {

struct BenchOptions {
  int warmup = 5;              ///< minimum warm-up launches
  double warmupMinMs = 50.0;   ///< keep warming up until this much GPU time elapsed (clock ramp-up)
  int iterations = 30;         ///< timed launches
  bool validate = true;
  bool measureEnergy = false;
  double energyMinSeconds = 1.0;  ///< energy is measured over a separate run of at least this long
};

struct EnergyResult {
  std::optional<double> joulesPerRun;
  std::optional<double> avgPowerW;
  std::string source;  ///< "nvml-energy-counter", "nvml-power-samples (estimated)" or "unavailable"
};

struct BenchResult {
  LaunchConfig config;
  Summary ms;                 ///< kernel time per run (CUDA events), milliseconds
  Validation validation;
  bool validated = false;
  double gflops = 0.0;        ///< from algorithmic flops and median time
  double gbps = 0.0;          ///< effective bandwidth from algorithmic bytes and median time
  EnergyResult energy;
};

/// Per-run kernel times (ms), measured with CUDA events after warm-up.
std::vector<double> timeRuns(Workload& w, const LaunchConfig& cfg, int warmup, double warmupMinMs,
                             int iterations, gpuStream_t stream);

/// Full benchmark of one configuration: warm-up, timing, statistics, optional validation/energy.
BenchResult benchmarkConfig(Workload& w, const DeviceInfo& dev, const LaunchConfig& cfg,
                            const BenchOptions& opt, gpuStream_t stream);

/// Poison outputs, run once, validate against the CPU reference.
Validation runAndValidate(Workload& w, const LaunchConfig& cfg, gpuStream_t stream);

/// Energy per run over a window of at least `minSeconds`.
EnergyResult measureEnergy(Workload& w, const DeviceInfo& dev, const LaunchConfig& cfg,
                           double minSeconds, gpuStream_t stream);

/// End-to-end latency (H2D upload + kernel + D2H download), steady_clock, ms per repetition.
std::vector<double> timeEndToEnd(Workload& w, const LaunchConfig& cfg, int iterations,
                                 gpuStream_t stream);

}  // namespace gpux
