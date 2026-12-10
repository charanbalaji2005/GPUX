// Transfer-bandwidth and allocator benchmarks (real measurements).
#include <algorithm>
#include <cmath>
#include <chrono>
#include <vector>

#include "gpux/memory.hpp"
#include "gpux/stats.hpp"
#include "gpux/streaming.hpp"

namespace gpux {

std::vector<TransferResult> measureTransfers(size_t bytes, int iterations) {
  if (bytes == 0) throw UsageError("transfer size must be > 0");
  iterations = std::max(iterations, 3);
  std::vector<unsigned char> pageable(bytes, 0x5A);
  PinnedBuffer<unsigned char> pinned(bytes);
  std::fill(pinned.get(), pinned.get() + bytes, static_cast<unsigned char>(0xA5));
  DeviceBuffer<unsigned char> d1(bytes), d2(bytes);
  Stream s;
  Event a, b;

  auto timeCopy = [&](void* dst, const void* src, gpuMemcpyKind kind) {
    GPUX_CUDA_CHECK(gpuMemcpyAsync(dst, src, bytes, kind, s));  // warm-up
    s.synchronize();
    std::vector<double> t;
    for (int i = 0; i < iterations; ++i) {
      a.record(s);
      GPUX_CUDA_CHECK(gpuMemcpyAsync(dst, src, bytes, kind, s));
      b.record(s);
      b.synchronize();
      t.push_back(b.elapsedSince(a));
    }
    return summarize(t).median;
  };

  std::vector<TransferResult> out;
  auto add = [&](const char* kind, double ms, double factor) {
    TransferResult r;
    r.kind = kind;
    r.bytes = bytes;
    r.medianMs = ms;
    r.gbps = ms > 0 ? factor * static_cast<double>(bytes) / (ms * 1e6) : 0.0;
    out.push_back(r);
  };
  add("host->device (pageable)", timeCopy(d1.get(), pageable.data(), gpuMemcpyHostToDevice), 1.0);
  add("host->device (pinned)", timeCopy(d1.get(), pinned.get(), gpuMemcpyHostToDevice), 1.0);
  add("device->host (pageable)", timeCopy(pageable.data(), d1.get(), gpuMemcpyDeviceToHost), 1.0);
  add("device->host (pinned)", timeCopy(pinned.get(), d1.get(), gpuMemcpyDeviceToHost), 1.0);
  add("device->device (read+write)", timeCopy(d2.get(), d1.get(), gpuMemcpyDeviceToDevice), 2.0);
  return out;
}

std::vector<PoolBenchResult> benchmarkAllocators(const DeviceInfo& dev, int operations, uint64_t seed) {
  operations = std::max(operations, 16);
  // Log-uniform sizes between 4 KiB and 32 MiB, sliding window of 16 live blocks.
  std::vector<size_t> sizes(static_cast<size_t>(operations));
  std::vector<size_t> victims(static_cast<size_t>(operations));
  Rng rng(seed);
  for (int i = 0; i < operations; ++i) {
    const double l = 12.0 + 13.0 * rng.uniform(0.0f, 1.0f);
    sizes[static_cast<size_t>(i)] = static_cast<size_t>(std::pow(2.0, l));
    victims[static_cast<size_t>(i)] = static_cast<size_t>(rng.below(16));
  }
  constexpr size_t kWindow = 16;
  std::vector<PoolBenchResult> out;
  using clock = std::chrono::steady_clock;

  {  // gpuMalloc / gpuFree
    std::vector<void*> live(kWindow, nullptr);
    auto t0 = clock::now();
    for (size_t i = 0; i < sizes.size(); ++i) {
      void*& slot = live[victims[i]];
      if (slot) GPUX_CUDA_CHECK(gpuFree(slot));
      GPUX_CUDA_CHECK(gpuMalloc(&slot, sizes[i]));
    }
    for (void* p : live) if (p) GPUX_CUDA_CHECK(gpuFree(p));
    GPUX_CUDA_CHECK(gpuDeviceSynchronize());
    double sec = std::chrono::duration<double>(clock::now() - t0).count();
    out.push_back({GPUX_API_PREFIX "Malloc/" GPUX_API_PREFIX "Free", sizes.size(), sec, sec * 1e6 / sizes.size(), "driver allocation each time"});
  }
  {  // GPUX DevicePool
    DevicePool pool;
    std::vector<void*> live(kWindow, nullptr);
    auto t0 = clock::now();
    for (size_t i = 0; i < sizes.size(); ++i) {
      void*& slot = live[victims[i]];
      if (slot) pool.release(slot);
      slot = pool.allocate(sizes[i]);
    }
    for (void* p : live) if (p) pool.release(p);
    GPUX_CUDA_CHECK(gpuDeviceSynchronize());
    double sec = std::chrono::duration<double>(clock::now() - t0).count();
    auto st = pool.stats();
    out.push_back({"gpux::DevicePool", sizes.size(), sec, sec * 1e6 / sizes.size(),
                   "hit rate " + std::to_string(st.allocations ? 100 * st.cacheHits / st.allocations : 0) +
                       "%, peak " + std::to_string(st.peakBytes >> 20) + " MiB"});
  }
#if CUDART_VERSION >= 11020
  if (dev.memoryPools) {  // stream-ordered allocator
    Stream s;
    gpuMemPool_t mp;
    GPUX_CUDA_CHECK(gpuDeviceGetDefaultMemPool(&mp, dev.index));
    uint64_t threshold = UINT64_MAX;
    GPUX_CUDA_CHECK(gpuMemPoolSetAttribute(mp, gpuMemPoolAttrReleaseThreshold, &threshold));
    std::vector<void*> live(kWindow, nullptr);
    auto t0 = clock::now();
    for (size_t i = 0; i < sizes.size(); ++i) {
      void*& slot = live[victims[i]];
      if (slot) GPUX_CUDA_CHECK(gpuFreeAsync(slot, s));
      GPUX_CUDA_CHECK(gpuMallocAsync(&slot, sizes[i], s));
    }
    for (void* p : live) if (p) GPUX_CUDA_CHECK(gpuFreeAsync(p, s));
    s.synchronize();
    double sec = std::chrono::duration<double>(clock::now() - t0).count();
    GPUX_CUDA_CHECK(gpuMemPoolTrimTo(mp, 0));
    uint64_t zero = 0;
    GPUX_CUDA_CHECK(gpuMemPoolSetAttribute(mp, gpuMemPoolAttrReleaseThreshold, &zero));
    out.push_back({GPUX_API_PREFIX "MallocAsync (stream-ordered)", sizes.size(), sec, sec * 1e6 / sizes.size(),
                   "driver memory pool, release threshold = max"});
  } else {
    out.push_back({GPUX_API_PREFIX "MallocAsync (stream-ordered)", 0, 0, 0, "not supported on this device/driver"});
  }
#endif
  return out;
}

}  // namespace gpux
