// Out-of-core streaming pipeline (see include/gpux/streaming.hpp).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <vector>

#include "core/format.hpp"
#include "gpux/memory.hpp"
#include "gpux/stats.hpp"
#include "gpux/streaming.hpp"

namespace gpux {
namespace {

__global__ void byteHistogram(const unsigned char* __restrict__ data, size_t n,
                              unsigned long long* __restrict__ hist) {
  __shared__ unsigned local[256];
  for (int b = threadIdx.x; b < 256; b += blockDim.x) local[b] = 0;
  __syncthreads();
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t n16 = n / 16;
  const uint4* d16 = reinterpret_cast<const uint4*>(data);
  for (size_t i = tid; i < n16; i += stride) {
    const uint4 v = d16[i];
    const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      atomicAdd(&local[w[k] & 0xFF], 1u);
      atomicAdd(&local[(w[k] >> 8) & 0xFF], 1u);
      atomicAdd(&local[(w[k] >> 16) & 0xFF], 1u);
      atomicAdd(&local[w[k] >> 24], 1u);
    }
  }
  for (size_t i = n16 * 16 + tid; i < n; i += stride) atomicAdd(&local[data[i]], 1u);
  __syncthreads();
  for (int b = threadIdx.x; b < 256; b += blockDim.x)
    if (local[b]) atomicAdd(&hist[b], static_cast<unsigned long long>(local[b]));
}

void cpuHistogram(const unsigned char* p, size_t n, std::vector<unsigned long long>& h) {
  for (size_t i = 0; i < n; ++i) ++h[p[i]];
}

struct Slot {
  DeviceBuffer<unsigned char> dev;
  PinnedBuffer<unsigned char> pinned;
  std::vector<unsigned char> pageable;
  std::unique_ptr<Stream> stream;
  std::unique_ptr<Event> done;
  bool inFlight = false;
  unsigned char* host() { return pinned.size() ? pinned.get() : pageable.data(); }
};

}  // namespace

StreamResult streamProcess(const DeviceInfo& dev, const StreamOptions& opt) {
  StreamResult res;
  const int S = std::clamp(opt.streams, 1, 16);
  std::ifstream file;
  uint64_t total = opt.totalBytes;
  if (!opt.filePath.empty()) {
    file.open(opt.filePath, std::ios::binary | std::ios::ate);
    if (!file) throw UsageError("cannot open file '" + opt.filePath + "'");
    total = static_cast<uint64_t>(file.tellg());
    file.seekg(0);
    res.source = opt.filePath;
  } else {
    res.source = "synthetic (deterministic bytes, reused staging buffers)";
  }
  if (total == 0) throw UsageError("nothing to process: dataset size is 0 bytes");

  size_t freeB = 0, totalB = 0;
  memoryInfo(freeB, totalB);
  size_t chunk = opt.chunkBytes;
  if (chunk == 0) {
    chunk = static_cast<size_t>(static_cast<double>(freeB) * 0.25 / S);
    chunk = std::clamp<size_t>(chunk, size_t{8} << 20, size_t{256} << 20);
    chunk = chunk / (size_t{1} << 20) * (size_t{1} << 20);
  }
  chunk = static_cast<size_t>(std::min<uint64_t>(chunk, total));
  chunk = std::max<size_t>(chunk, 1);
  if (static_cast<double>(chunk) * S + (64 << 20) > static_cast<double>(freeB))
    throw Error("chunk size " + fmtBytes(static_cast<double>(chunk)) + " x " + std::to_string(S) +
                " streams exceeds free VRAM (" + fmtBytes(static_cast<double>(freeB)) + "); use --chunk");

  std::vector<Slot> slots(static_cast<size_t>(S));
  for (auto& sl : slots) {
    sl.dev.allocate(chunk);
    if (opt.pinned) sl.pinned.allocate(chunk);
    else sl.pageable.resize(chunk);
    sl.stream = std::make_unique<Stream>();
    sl.done = std::make_unique<Event>(cudaEventDisableTiming);
  }
  DeviceBuffer<unsigned long long> dHist(256);
  GPUX_CUDA_CHECK(cudaMemset(dHist.get(), 0, dHist.bytes()));

  const bool synthetic = opt.filePath.empty();
  std::vector<std::vector<unsigned long long>> slotHist;
  if (synthetic) {  // fill each staging buffer once with distinct deterministic content
    for (int k = 0; k < S; ++k) {
      Rng rng(0x5EED0000ull + static_cast<uint64_t>(k));
      unsigned char* h = slots[static_cast<size_t>(k)].host();
      for (size_t i = 0; i < chunk; i += 8) {
        uint64_t r = rng.next();
        for (size_t j = 0; j < 8 && i + j < chunk; ++j) h[i + j] = static_cast<unsigned char>(r >> (8 * j));
      }
      if (opt.verify) {
        slotHist.emplace_back(256, 0);
        cpuHistogram(h, chunk, slotHist.back());
      }
    }
  }

  std::vector<unsigned long long> expected(256, 0);
  const int threads = 256;
  const unsigned grid = static_cast<unsigned>(std::max(1, dev.smCount) * 4);
  const size_t nChunks = static_cast<size_t>((total + chunk - 1) / chunk);

  auto t0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < nChunks; ++i) {
    Slot& sl = slots[i % static_cast<size_t>(S)];
    const size_t m = static_cast<size_t>(std::min<uint64_t>(chunk, total - static_cast<uint64_t>(i) * chunk));
    if (sl.inFlight) sl.done->synchronize();  // staging + device buffer of this slot are free again
    if (!synthetic) {
      file.read(reinterpret_cast<char*>(sl.host()), static_cast<std::streamsize>(m));
      if (static_cast<size_t>(file.gcount()) != m) throw Error("short read from '" + opt.filePath + "'");
      if (opt.verify) cpuHistogram(sl.host(), m, expected);
    } else if (opt.verify) {
      const size_t k = i % static_cast<size_t>(S);
      if (m == chunk) for (int b = 0; b < 256; ++b) expected[static_cast<size_t>(b)] += slotHist[k][static_cast<size_t>(b)];
      else cpuHistogram(sl.host(), m, expected);
    }
    GPUX_CUDA_CHECK(cudaMemcpyAsync(sl.dev.get(), sl.host(), m, cudaMemcpyHostToDevice, *sl.stream));
    byteHistogram<<<grid, threads, 0, *sl.stream>>>(sl.dev.get(), m, dHist.get());
    GPUX_CHECK_LAUNCH();
    sl.done->record(*sl.stream);
    sl.inFlight = true;
  }
  GPUX_CUDA_CHECK(cudaDeviceSynchronize());
  res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  res.histogram.assign(256, 0);
  GPUX_CUDA_CHECK(cudaMemcpy(res.histogram.data(), dHist.get(), dHist.bytes(), cudaMemcpyDeviceToHost));
  uint64_t count = 0;
  for (int b = 0; b < 256; ++b) {
    res.checksum += static_cast<uint64_t>(b) * res.histogram[static_cast<size_t>(b)];
    count += res.histogram[static_cast<size_t>(b)];
  }
  res.bytesProcessed = total;
  res.chunkBytes = chunk;
  res.chunks = nChunks;
  res.streams = S;
  res.pinned = opt.pinned;
  res.throughputGBs = res.seconds > 0 ? static_cast<double>(total) / res.seconds / 1e9 : 0.0;
  res.peakDeviceBytes = chunk * static_cast<size_t>(S) + dHist.bytes();
  res.verified = opt.verify;
  res.correct = count == total && (!opt.verify || res.histogram == expected);
  return res;
}

}  // namespace gpux
