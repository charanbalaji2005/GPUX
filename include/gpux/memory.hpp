#pragma once
// RAII wrappers for CUDA resources and a caching device-memory pool.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "gpux/error.hpp"

namespace gpux {

namespace detail {
inline size_t checkedBytes(size_t count, size_t elemSize) {
  if (elemSize != 0 && count > std::numeric_limits<size_t>::max() / elemSize)
    throw Error("allocation size overflow");
  return count * elemSize;
}
}  // namespace detail

/// Owning device allocation (cudaMalloc / cudaFree).
template <class T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t count) { allocate(count); }
  ~DeviceBuffer() { reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), count_(o.count_) { o.ptr_ = nullptr; o.count_ = 0; }
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      reset();
      std::swap(ptr_, o.ptr_);
      std::swap(count_, o.count_);
    }
    return *this;
  }

  void allocate(size_t count) {
    reset();
    if (count == 0) return;
    void* p = nullptr;
    GPUX_CUDA_CHECK(cudaMalloc(&p, detail::checkedBytes(count, sizeof(T))));
    ptr_ = static_cast<T*>(p);
    count_ = count;
  }
  void reset() noexcept {
    if (ptr_) cudaFree(ptr_);  // errors ignored: destructors must not throw
    ptr_ = nullptr;
    count_ = 0;
  }
  void upload(const T* host, size_t count, cudaStream_t s = nullptr) {
    if (count > count_) throw Error("DeviceBuffer::upload out of bounds");
    GPUX_CUDA_CHECK(cudaMemcpyAsync(ptr_, host, count * sizeof(T), cudaMemcpyHostToDevice, s));
  }
  void download(T* host, size_t count, cudaStream_t s = nullptr) const {
    if (count > count_) throw Error("DeviceBuffer::download out of bounds");
    GPUX_CUDA_CHECK(cudaMemcpyAsync(host, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost, s));
  }
  void fillBytes(int byteValue, cudaStream_t s = nullptr) {
    if (ptr_) GPUX_CUDA_CHECK(cudaMemsetAsync(ptr_, byteValue, bytes(), s));
  }

  T* get() const noexcept { return ptr_; }
  size_t size() const noexcept { return count_; }
  size_t bytes() const noexcept { return count_ * sizeof(T); }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }

 private:
  T* ptr_ = nullptr;
  size_t count_ = 0;
};

/// Owning page-locked host allocation (cudaMallocHost / cudaFreeHost).
template <class T>
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  explicit PinnedBuffer(size_t count) { allocate(count); }
  ~PinnedBuffer() { reset(); }
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;
  PinnedBuffer(PinnedBuffer&& o) noexcept : ptr_(o.ptr_), count_(o.count_) { o.ptr_ = nullptr; o.count_ = 0; }
  PinnedBuffer& operator=(PinnedBuffer&& o) noexcept {
    if (this != &o) {
      reset();
      std::swap(ptr_, o.ptr_);
      std::swap(count_, o.count_);
    }
    return *this;
  }
  void allocate(size_t count) {
    reset();
    if (count == 0) return;
    void* p = nullptr;
    GPUX_CUDA_CHECK(cudaMallocHost(&p, detail::checkedBytes(count, sizeof(T))));
    ptr_ = static_cast<T*>(p);
    count_ = count;
  }
  void reset() noexcept {
    if (ptr_) cudaFreeHost(ptr_);
    ptr_ = nullptr;
    count_ = 0;
  }
  T* get() const noexcept { return ptr_; }
  T& operator[](size_t i) const noexcept { return ptr_[i]; }
  size_t size() const noexcept { return count_; }
  size_t bytes() const noexcept { return count_ * sizeof(T); }

 private:
  T* ptr_ = nullptr;
  size_t count_ = 0;
};

/// Owning CUDA stream (non-blocking with respect to the legacy default stream).
class Stream {
 public:
  Stream() { GPUX_CUDA_CHECK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking)); }
  ~Stream() { if (s_) cudaStreamDestroy(s_); }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
  Stream(Stream&& o) noexcept : s_(o.s_) { o.s_ = nullptr; }
  Stream& operator=(Stream&& o) noexcept { std::swap(s_, o.s_); return *this; }
  cudaStream_t get() const noexcept { return s_; }
  operator cudaStream_t() const noexcept { return s_; }
  void synchronize() const { GPUX_CUDA_CHECK(cudaStreamSynchronize(s_)); }

 private:
  cudaStream_t s_ = nullptr;
};

/// Owning CUDA event.
class Event {
 public:
  explicit Event(unsigned flags = cudaEventDefault) { GPUX_CUDA_CHECK(cudaEventCreateWithFlags(&e_, flags)); }
  ~Event() { if (e_) cudaEventDestroy(e_); }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
  Event(Event&& o) noexcept : e_(o.e_) { o.e_ = nullptr; }
  Event& operator=(Event&& o) noexcept { std::swap(e_, o.e_); return *this; }
  cudaEvent_t get() const noexcept { return e_; }
  operator cudaEvent_t() const noexcept { return e_; }
  void record(cudaStream_t s) { GPUX_CUDA_CHECK(cudaEventRecord(e_, s)); }
  void synchronize() const { GPUX_CUDA_CHECK(cudaEventSynchronize(e_)); }
  /// Milliseconds between `start` and this event (both must have completed).
  float elapsedSince(const Event& start) const {
    float ms = 0.0f;
    GPUX_CUDA_CHECK(cudaEventElapsedTime(&ms, start.e_, e_));
    return ms;
  }

 private:
  cudaEvent_t e_ = nullptr;
};

/// Thread-safe caching device allocator.
///
/// Allocations are rounded up to a size class (powers of two up to 1 MiB,
/// then 2 MiB granules) and recycled on release instead of returned to the
/// driver, which removes cudaMalloc/cudaFree latency and implicit device
/// synchronisation from hot loops. Memory is returned by trim() or destruction.
class DevicePool {
 public:
  struct Stats {
    size_t allocations = 0;   ///< allocate() calls
    size_t cacheHits = 0;     ///< served from the free list
    size_t driverAllocs = 0;  ///< cudaMalloc calls
    size_t bytesInUse = 0;    ///< bytes handed out (size-class rounded)
    size_t bytesCached = 0;   ///< bytes held in free lists
    size_t peakBytes = 0;     ///< peak of inUse + cached
    size_t oomRecoveries = 0; ///< cudaMalloc failures recovered by trimming
  };

  explicit DevicePool(size_t maxCachedBytes = std::numeric_limits<size_t>::max())
      : maxCached_(maxCachedBytes) {}
  ~DevicePool();
  DevicePool(const DevicePool&) = delete;
  DevicePool& operator=(const DevicePool&) = delete;

  void* allocate(size_t bytes);
  void release(void* ptr);
  /// Return all cached (free) blocks to the driver.
  void trim();
  Stats stats() const;
  static size_t sizeClass(size_t bytes);

 private:
  mutable std::mutex mu_;
  std::multimap<size_t, void*> free_;
  std::map<void*, size_t> live_;
  size_t maxCached_;
  Stats st_;
};

/// RAII handle for a block borrowed from a DevicePool.
class PooledBlock {
 public:
  PooledBlock(DevicePool& pool, size_t bytes) : pool_(&pool), ptr_(pool.allocate(bytes)), bytes_(bytes) {}
  ~PooledBlock() { if (ptr_) pool_->release(ptr_); }
  PooledBlock(const PooledBlock&) = delete;
  PooledBlock& operator=(const PooledBlock&) = delete;
  PooledBlock(PooledBlock&& o) noexcept : pool_(o.pool_), ptr_(o.ptr_), bytes_(o.bytes_) { o.ptr_ = nullptr; }
  void* get() const noexcept { return ptr_; }
  size_t bytes() const noexcept { return bytes_; }

 private:
  DevicePool* pool_;
  void* ptr_;
  size_t bytes_;
};

}  // namespace gpux
