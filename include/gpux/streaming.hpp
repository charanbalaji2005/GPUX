#pragma once
// Out-of-core processing: datasets larger than VRAM are streamed through a
// small ring of pinned host buffers and device buffers, overlapping PCIe
// transfers with computation across several CUDA streams. VRAM is NOT
// increased; only a bounded working set is resident at any time.
#include <cstdint>
#include <string>
#include <vector>

#include "gpux/device.hpp"

namespace gpux {

struct StreamOptions {
  uint64_t totalBytes = 0;       ///< logical dataset size (synthetic source)
  std::string filePath;          ///< if set, stream this file instead
  size_t chunkBytes = 0;         ///< 0 = automatic from free VRAM
  int streams = 3;               ///< pipeline depth (1 = no overlap)
  bool pinned = true;            ///< pageable staging when false (baseline)
  bool verify = true;            ///< compare GPU histogram with CPU-computed expectation
};

struct StreamResult {
  uint64_t bytesProcessed = 0;
  size_t chunkBytes = 0;
  size_t chunks = 0;
  int streams = 0;
  bool pinned = false;
  double seconds = 0.0;
  double throughputGBs = 0.0;      ///< bytes / wall time (GB = 1e9)
  size_t peakDeviceBytes = 0;      ///< device memory held by the pipeline
  bool verified = false;
  bool correct = false;
  uint64_t checksum = 0;           ///< sum of all bytes (from GPU histogram)
  std::vector<unsigned long long> histogram;  ///< 256-bin byte histogram
  std::string source;              ///< "synthetic" or file path
};

/// Byte-histogram + checksum over the dataset, computed on the GPU chunk by chunk.
StreamResult streamProcess(const DeviceInfo& dev, const StreamOptions& opt);

struct TransferResult {
  std::string kind;     ///< "H2D pageable", "H2D pinned", ...
  size_t bytes = 0;
  double medianMs = 0;
  double gbps = 0;      ///< GB/s (1e9)
};
/// Measured PCIe and on-device copy bandwidth.
std::vector<TransferResult> measureTransfers(size_t bytes, int iterations);

struct PoolBenchResult {
  std::string allocator;
  size_t operations = 0;
  double seconds = 0;
  double usPerOp = 0;
  std::string note;
};
/// Allocation-churn benchmark: cudaMalloc/cudaFree vs DevicePool vs cudaMallocAsync.
std::vector<PoolBenchResult> benchmarkAllocators(const DeviceInfo& dev, int operations, uint64_t seed);

}  // namespace gpux
