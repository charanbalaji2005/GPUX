#include <algorithm>

#include "gpux/memory.hpp"

namespace gpux {

size_t DevicePool::sizeClass(size_t bytes) {
  if (bytes == 0) bytes = 1;
  constexpr size_t kSmallLimit = size_t{1} << 20;  // 1 MiB
  constexpr size_t kGranule = size_t{2} << 20;     // 2 MiB
  if (bytes <= kSmallLimit) {
    size_t c = 512;
    while (c < bytes) c <<= 1;
    return c;
  }
  if (bytes > std::numeric_limits<size_t>::max() - kGranule) throw Error("DevicePool: request too large");
  return (bytes + kGranule - 1) / kGranule * kGranule;
}

void* DevicePool::allocate(size_t bytes) {
  const size_t cls = sizeClass(bytes);
  std::lock_guard<std::mutex> lk(mu_);
  ++st_.allocations;
  auto it = free_.find(cls);
  void* p = nullptr;
  if (it != free_.end()) {
    p = it->second;
    free_.erase(it);
    st_.bytesCached -= cls;
    ++st_.cacheHits;
  } else {
    gpuError_t e = gpuMalloc(&p, cls);
    if (e == gpuErrorMemoryAllocation && !free_.empty()) {
      (void)gpuGetLastError();
      for (auto& kv : free_) gpuFree(kv.second);  // give cached blocks back, then retry once
      free_.clear();
      st_.bytesCached = 0;
      ++st_.oomRecoveries;
      e = gpuMalloc(&p, cls);
    }
    if (e != gpuSuccess) throwCuda(e, GPUX_API_PREFIX "Malloc (DevicePool)", __FILE__, __LINE__);
    ++st_.driverAllocs;
  }
  live_[p] = cls;
  st_.bytesInUse += cls;
  st_.peakBytes = std::max(st_.peakBytes, st_.bytesInUse + st_.bytesCached);
  return p;
}

void DevicePool::release(void* ptr) {
  if (!ptr) return;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = live_.find(ptr);
  if (it == live_.end()) throw Error("DevicePool::release: pointer not owned by this pool");
  const size_t cls = it->second;
  live_.erase(it);
  st_.bytesInUse -= cls;
  if (st_.bytesCached + cls > maxCached_) {
    gpuFree(ptr);
  } else {
    free_.emplace(cls, ptr);
    st_.bytesCached += cls;
  }
}

void DevicePool::trim() {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto& kv : free_) gpuFree(kv.second);
  free_.clear();
  st_.bytesCached = 0;
}

DevicePool::Stats DevicePool::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return st_;
}

DevicePool::~DevicePool() {
  for (auto& kv : free_) gpuFree(kv.second);
  for (auto& kv : live_) gpuFree(kv.first);  // blocks never released by the owner
}

}  // namespace gpux
