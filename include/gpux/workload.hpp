#pragma once
// A Workload is one GPU operation (e.g. matmul) with several kernel variants
// and a parameter space. The optimizer only talks to this interface, so new
// operations (including user kernels via the SDK) plug in by implementing it.
#include "gpux/gpu_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gpux/device.hpp"

namespace gpux {

/// One point in a workload's configuration space.
struct LaunchConfig {
  std::string variant;  ///< kernel variant name, e.g. "tiled"
  int block = 256;      ///< threads per block (or block edge for 2-D kernels; see variant docs)
  int param = 0;        ///< variant-specific: tile, items/thread, blocks/SM, block rows, ...

  std::string str() const;                       ///< "tiled:16:16"
  static LaunchConfig parse(const std::string&);  ///< inverse of str(); throws UsageError
  bool operator==(const LaunchConfig& o) const {
    return variant == o.variant && block == o.block && param == o.param;
  }
  bool operator!=(const LaunchConfig& o) const { return !(*this == o); }
};

/// Result of comparing a GPU result against an independent CPU reference.
struct Validation {
  bool ok = false;
  size_t checked = 0;        ///< number of output elements compared
  double maxAbsError = 0.0;
  double maxErrorOverTol = 0.0;  ///< max |err|/tolerance (<= 1 means pass)
  std::string detail;
};

/// Resources of the primary kernel of a configuration (for occupancy modelling).
struct ResourceInfo {
  const void* kernel = nullptr;  ///< device function used for gpuFuncGetAttributes / occupancy
  int threadsPerBlock = 0;
  size_t dynamicSmemBytes = 0;
  size_t gridBlocks = 0;         ///< blocks launched by the primary kernel
  int launches = 1;              ///< kernel launches per run()
};

/// Floating point operations and DRAM bytes moved by one run().
struct Traffic {
  double flops = 0.0;
  double bytes = 0.0;
};

class Workload {
 public:
  virtual ~Workload() = default;

  virtual std::string name() const = 0;
  virtual std::string description() const = 0;
  virtual std::string sizeMeaning() const = 0;  ///< e.g. "matrix dimension N"
  /// Group shown by 'gpux list': linear-algebra, primitives, sorting, memory, image,
  /// stencil, physics, sparse, solver, graph, spectral, numerical.
  virtual std::string category() const { return "general"; }
  /// One-line description of a variant's optimisation technique (compare / benchmark output).
  virtual std::string technique(const std::string& /*variant*/) const { return ""; }
  virtual size_t defaultSize() const = 0;
  virtual size_t minSize() const { return 1; }
  virtual size_t maxSize() const = 0;
  /// Sizes for the correctness suite: edge cases that are not multiples of any tile or block.
  virtual std::vector<size_t> testSizes() const;
  /// Small size for quick functional tests (well under a millisecond per run).
  virtual size_t quickSize() const;
  /// Moderate size for timing tests (roughly a millisecond per run).
  virtual size_t testSize() const;
  /// Device memory needed by setup(size) (inputs, outputs and scratch).
  virtual size_t deviceBytesRequired(size_t size) const = 0;
  /// Device memory used by one configuration at the current size: the buffers
  /// from setup() plus any per-configuration workspace. GARA-X uses it as the
  /// memory term M of its cost function. Default: no per-configuration workspace.
  virtual size_t footprintBytes(const LaunchConfig& /*cfg*/) const { return deviceBytesRequired(size_); }

  /// Allocate, generate deterministic inputs from `seed`, upload them.
  virtual void setup(size_t size, uint64_t seed, const DeviceInfo& dev) = 0;
  /// Release all device and host memory.
  virtual void release() = 0;
  size_t size() const { return size_; }

  virtual std::vector<LaunchConfig> candidates() const = 0;
  virtual LaunchConfig baseline() const = 0;   ///< naive reference kernel
  virtual LaunchConfig handTuned() const = 0;  ///< sensible fixed default ("fixed" strategy)
  virtual ResourceInfo resources(const LaunchConfig& cfg) const = 0;
  /// Minimum algorithmic work - used for reported GFLOP/s and effective bandwidth.
  virtual Traffic algorithmicTraffic() const = 0;
  /// Estimated DRAM traffic and work of a concrete variant (cost model input).
  virtual Traffic modeledTraffic(const LaunchConfig& cfg) const = 0;

  /// Enqueue one complete execution on `stream` (asynchronous).
  virtual void run(const LaunchConfig& cfg, gpuStream_t stream) = 0;
  /// Overwrite outputs with a NaN/garbage pattern so stale results cannot pass validation.
  virtual void poisonOutputs(gpuStream_t stream) = 0;
  /// Download outputs (synchronous) and compare with an independent CPU reference.
  virtual Validation validate() = 0;
  /// Host->device input copy and device->host output copy (for end-to-end timing).
  virtual void uploadInputs(gpuStream_t stream) = 0;
  virtual void downloadOutputs(gpuStream_t stream) = 0;

  /// Raw device pointers for interop (e.g. timing a library reference on identical inputs).
  virtual const void* deviceInput(int /*index*/) const { return nullptr; }
  virtual void* deviceOutput(int /*index*/) const { return nullptr; }

 protected:
  size_t size_ = 0;
};

std::vector<std::string> workloadNames();
/// Create a workload by name; throws UsageError for unknown names.
std::unique_ptr<Workload> makeWorkload(const std::string& name);

}  // namespace gpux
