#pragma once
// Shared helpers for workload implementations (internal).
#include "gpux/gpu_runtime.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/format.hpp"
#include "gpux/device.hpp"
#include "gpux/error.hpp"
#if defined(__CUDACC__) || defined(__HIPCC__)
#include "gpux/gpu_device.hpp"
#endif
#include "gpux/memory.hpp"
#include "gpux/stats.hpp"
#include "gpux/workload.hpp"

namespace gpux {
namespace kern {

// Parallel loop over independent iterations for CPU reference code (OpenMP when
// available, serial otherwise). Only for loops whose iterations write disjoint data.
#if defined(_OPENMP)
#define GPUX_OMP_FOR _Pragma("omp parallel for schedule(static)")
#else
#define GPUX_OMP_FOR
#endif

constexpr double kUnitRoundoff = 5.9604644775390625e-08;  // 2^-24, FP32 unit roundoff

inline size_t ceilDiv(size_t a, size_t b) { return (a + b - 1) / b; }

class WorkloadBase : public Workload {
 protected:
  DeviceInfo dev_;
  uint64_t seed_ = 0;
  LaunchConfig last_;
  bool ran_ = false;

  void beginSetup(size_t size, uint64_t seed, const DeviceInfo& dev) {
    if (size < minSize() || size > maxSize())
      throw UsageError(name() + ": size " + std::to_string(size) + " out of range [" +
                       std::to_string(minSize()) + ", " + std::to_string(maxSize()) + "] (" +
                       sizeMeaning() + ")");
    release();
    size_t freeB = 0, totalB = 0;
    memoryInfo(freeB, totalB);
    const size_t need = deviceBytesRequired(size);
    const size_t reserve = 64ull << 20;  // headroom for context / library workspaces
    if (need + reserve > freeB)
      throw Error(name() + ": needs " + fmtBytes(static_cast<double>(need)) + " of device memory but only " +
                  fmtBytes(static_cast<double>(freeB)) + " is free. Use a smaller --size, or the out-of-core "
                  "'gpux memory --stream' path for data larger than VRAM.");
    dev_ = dev;
    seed_ = seed;
    size_ = size;
    ran_ = false;
  }

  /// Grid size for grid-stride kernels: blocksPerSM * SMs, capped by useful work.
  size_t strideGrid(int blocksPerSM, int block, size_t work) const {
    size_t g = static_cast<size_t>(dev_.smCount > 0 ? dev_.smCount : 1) * static_cast<size_t>(blocksPerSM);
    size_t useful = ceilDiv(work, static_cast<size_t>(block));
    if (useful < 1) useful = 1;
    if (g > useful) g = useful;
    const size_t maxGrid = dev_.maxGridDim[0] > 0 ? static_cast<size_t>(dev_.maxGridDim[0]) : 65535u;
    return g > maxGrid ? maxGrid : (g < 1 ? 1 : g);
  }

  size_t checkedGrid1D(size_t blocks) const {
    const size_t maxGrid = dev_.maxGridDim[0] > 0 ? static_cast<size_t>(dev_.maxGridDim[0]) : 65535u;
    if (blocks > maxGrid) throw Error(name() + ": grid too large for device");
    return blocks < 1 ? 1 : blocks;
  }

  [[noreturn]] void unknownVariant(const LaunchConfig& c) const {
    throw UsageError(name() + ": unsupported configuration '" + c.str() + "'");
  }

  void requireRun() const {
    if (!ran_) throw Error(name() + ": validate() called before run()");
  }
};

/// Records a Validation result from per-element error ratios.
struct ErrorTracker {
  Validation v;
  size_t failures = 0;
  std::string firstFailure;
  void check(size_t index, double got, double expected, double tol) {
    ++v.checked;
    double err = std::isfinite(got) ? std::fabs(got - expected) : INFINITY;
    if (err > v.maxAbsError) v.maxAbsError = err;
    double ratio = tol > 0 ? err / tol : (err == 0 ? 0.0 : INFINITY);
    if (ratio > v.maxErrorOverTol) v.maxErrorOverTol = ratio;
    if (!(err <= tol)) {
      if (failures == 0)
        firstFailure = "index " + std::to_string(index) + ": got " + std::to_string(got) + ", expected " +
                       std::to_string(expected) + " (tolerance " + std::to_string(tol) + ")";
      ++failures;
    }
  }
  Validation finish() {
    v.ok = failures == 0 && v.checked > 0;
    if (failures) v.detail = std::to_string(failures) + " mismatches; first at " + firstFailure;
    else v.detail = "all " + std::to_string(v.checked) + " checked elements within tolerance";
    return v;
  }
};

}  // namespace kern

std::unique_ptr<Workload> makeMatmulWorkload();
std::unique_ptr<Workload> makeReductionWorkload();
std::unique_ptr<Workload> makeTransposeWorkload();
std::unique_ptr<Workload> makeSaxpyWorkload();
std::unique_ptr<Workload> makeHistogramWorkload();
std::unique_ptr<Workload> makeScanWorkload();
// GPUX 2.0 workloads (a factory returning nullptr = not implemented in this build)
std::unique_ptr<Workload> makeGemvWorkload();
std::unique_ptr<Workload> makeRadixSortWorkload();
std::unique_ptr<Workload> makeBitonicSortWorkload();
std::unique_ptr<Workload> makeGatherWorkload();
std::unique_ptr<Workload> makeScatterWorkload();
std::unique_ptr<Workload> makeConv2dWorkload();
std::unique_ptr<Workload> makeSobelWorkload();
std::unique_ptr<Workload> makeJacobiWorkload();
std::unique_ptr<Workload> makeHeat3dWorkload();
std::unique_ptr<Workload> makeNbodyWorkload();
std::unique_ptr<Workload> makeSpmvWorkload();
std::unique_ptr<Workload> makeCgWorkload();
std::unique_ptr<Workload> makeBfsWorkload();
std::unique_ptr<Workload> makePagerankWorkload();
std::unique_ptr<Workload> makeSsspWorkload();
std::unique_ptr<Workload> makeFftWorkload();
std::unique_ptr<Workload> makeIntegrateWorkload();

}  // namespace gpux
