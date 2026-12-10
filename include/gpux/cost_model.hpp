#pragma once
#include <string>

#include "gpux/device.hpp"
#include "gpux/workload.hpp"

namespace gpux {

/// Static (no-execution) estimate for one configuration.
struct Prediction {
  bool feasible = false;
  std::string reason;          ///< why infeasible
  double ms = 0.0;             ///< modelled time (only meaningful for ranking)
  double boundMs = 0.0;        ///< roofline lower bound: modelled traffic at peak rates, no occupancy/wave penalty
  double occupancy = 0.0;      ///< active warps / max warps per SM (theoretical)
  int activeBlocksPerSM = 0;
  double waveEfficiency = 0.0; ///< useful fraction of the last partial wave
  int registersPerThread = 0;
  size_t staticSmemBytes = 0;
};

/// Roofline time estimate corrected for theoretical occupancy and wave quantisation.
/// Uses gpuFuncGetAttributes and gpuOccupancyMaxActiveBlocksPerMultiprocessor,
/// so it also detects configurations the device or binary cannot run.
Prediction predict(const Workload& w, const LaunchConfig& cfg, const DeviceInfo& dev);

}  // namespace gpux
