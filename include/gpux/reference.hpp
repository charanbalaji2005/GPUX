#pragma once
// Established vendor libraries (NVIDIA: cuBLAS/CUB/Thrust, AMD: hipBLAS/hipCUB/rocThrust)
// used ONLY as external reference points.
// They are never used inside GPUX's own kernels or optimizer.
#include <optional>
#include <string>

#include "gpux/stats.hpp"
#include "gpux/workload.hpp"

namespace gpux {

struct ReferenceResult {
  bool available = false;
  std::string library;  ///< e.g. "cuBLAS sgemm", "CUB DeviceReduce::Sum"
  Summary ms;
  bool validated = false;
  Validation validation;  ///< library output checked with the same CPU reference
  std::string note;
};

/// Times the library equivalent of `w` on the same device inputs, if one exists.
ReferenceResult benchmarkReference(Workload& w, int warmup, int iterations);

}  // namespace gpux
