// 256-bin histogram of 32-bit keys in [0, 256).
//
// Variants
//   global : one global-memory atomicAdd per element (heavy contention on hot bins)
//   shared : per-block privatised histogram in shared memory, merged with 256
//            global atomics per block; grid-stride, param = blocks per SM
//   shared4: as shared with 128-bit uint4 loads, param = blocks per SM
#include "kernels/common.hpp"

namespace gpux {
namespace {
constexpr int kBins = 256;

__global__ void histGlobal(const unsigned* __restrict__ in, unsigned* __restrict__ hist, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(&hist[in[i] & (kBins - 1)], 1u);
}

template <bool VEC4>
__global__ void histShared(const unsigned* __restrict__ in, unsigned* __restrict__ hist, size_t n) {
  __shared__ unsigned local[kBins];
  for (int b = threadIdx.x; b < kBins; b += blockDim.x) local[b] = 0;
  __syncthreads();
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (VEC4) {
    const size_t n4 = n / 4;
    const uint4* in4 = reinterpret_cast<const uint4*>(in);
    for (size_t i = tid; i < n4; i += stride) {
      const uint4 v = in4[i];
      atomicAdd(&local[v.x & (kBins - 1)], 1u);
      atomicAdd(&local[v.y & (kBins - 1)], 1u);
      atomicAdd(&local[v.z & (kBins - 1)], 1u);
      atomicAdd(&local[v.w & (kBins - 1)], 1u);
    }
    for (size_t i = n4 * 4 + tid; i < n; i += stride) atomicAdd(&local[in[i] & (kBins - 1)], 1u);
  } else {
    for (size_t i = tid; i < n; i += stride) atomicAdd(&local[in[i] & (kBins - 1)], 1u);
  }
  __syncthreads();
  for (int b = threadIdx.x; b < kBins; b += blockDim.x)
    if (local[b]) atomicAdd(&hist[b], local[b]);
}

class HistogramWorkload final : public kern::WorkloadBase {
 public:
  std::string name() const override { return "histogram"; }
  std::string description() const override { return "256-bin histogram of 32-bit keys (skewed distribution)"; }
  std::string sizeMeaning() const override { return "number of elements"; }
  size_t defaultSize() const override { return size_t{1} << 25; }
  size_t maxSize() const override { return size_t{1} << 29; }  // counts fit in uint32
  std::string category() const override { return "primitives"; }
  std::string technique(const std::string& v) const override {
    if (v == "global") return "global-memory atomics";
    if (v == "shared") return "privatised shared-memory histogram";
    if (v == "shared4") return "privatised shared-memory histogram + vector loads";
    return "";
  }
  size_t deviceBytesRequired(size_t n) const override { return n * sizeof(unsigned) + kBins * sizeof(unsigned); }

  void setup(size_t size, uint64_t seed, const DeviceInfo& dev) override {
    beginSetup(size, seed, dev);
    hIn_.resize(size);
    expected_.assign(kBins, 0);
    Rng rng(seed);
    for (auto& v : hIn_) {
      const uint64_t r = rng.next();
      unsigned key = static_cast<unsigned>(r & 0xFF);
      if (((r >> 8) & 3) == 0) key &= 0x0F;  // 25% of keys hit 16 hot bins (atomic contention)
      v = key;
      ++expected_[key];
    }
    dIn_.allocate(size);
    dHist_.allocate(kBins);
    uploadInputs(nullptr);
    GPUX_CUDA_CHECK(gpuStreamSynchronize(nullptr));
  }
  void release() override { dIn_.reset(); dHist_.reset(); hIn_.clear(); hIn_.shrink_to_fit(); }

  std::vector<LaunchConfig> candidates() const override {
    std::vector<LaunchConfig> v;
    for (int b : {128, 256, 512, 1024}) v.push_back({"global", b, 0});
    for (const char* var : {"shared", "shared4"})
      for (int b : {128, 256, 512, 1024})
        for (int k : {1, 2, 4, 8, 16}) v.push_back({var, b, k});
    return v;
  }
  LaunchConfig baseline() const override { return {"global", 256, 0}; }
  LaunchConfig handTuned() const override { return {"shared", 256, 4}; }

  size_t gridFor(const LaunchConfig& c) const {
    if (c.variant == "global") return checkedGrid1D(kern::ceilDiv(size_, c.block));
    return strideGrid(c.param, c.block, c.variant == "shared4" ? kern::ceilDiv(size_, 4) : size_);
  }
  ResourceInfo resources(const LaunchConfig& c) const override {
    check(c);
    ResourceInfo r;
    r.threadsPerBlock = c.block;
    r.gridBlocks = gridFor(c);
    r.launches = 2;
    if (c.variant == "global") r.kernel = reinterpret_cast<const void*>(&histGlobal);
    else if (c.variant == "shared") r.kernel = reinterpret_cast<const void*>(&histShared<false>);
    else r.kernel = reinterpret_cast<const void*>(&histShared<true>);
    return r;
  }
  Traffic algorithmicTraffic() const override { return {0.0, 4.0 * size_}; }
  Traffic modeledTraffic(const LaunchConfig& c) const override {
    const double n = static_cast<double>(size_);
    Traffic t{0.0, 4.0 * n};
    // global atomics serialise in L2: weight them heavily; shared atomics are cheaper.
    if (c.variant == "global") { t.bytes += 8.0 * n; t.flops = n * 32.0; }
    else if (c.variant == "shared") t.flops = n * 4.0;
    else t.flops = n * 3.0;
    return t;
  }

  void run(const LaunchConfig& c, gpuStream_t s) override {
    check(c);
    GPUX_CUDA_CHECK(gpuMemsetAsync(dHist_.get(), 0, kBins * sizeof(unsigned), s));
    const unsigned grid = static_cast<unsigned>(gridFor(c));
    if (c.variant == "global") histGlobal<<<grid, c.block, 0, s>>>(dIn_.get(), dHist_.get(), size_);
    else if (c.variant == "shared") histShared<false><<<grid, c.block, 0, s>>>(dIn_.get(), dHist_.get(), size_);
    else histShared<true><<<grid, c.block, 0, s>>>(dIn_.get(), dHist_.get(), size_);
    GPUX_CHECK_LAUNCH();
    last_ = c;
    ran_ = true;
  }
  void poisonOutputs(gpuStream_t s) override { dHist_.fillBytes(0xFF, s); }

  Validation validate() override {
    requireRun();
    std::vector<unsigned> got(kBins);
    dHist_.download(got.data(), kBins, nullptr);
    GPUX_CUDA_CHECK(gpuStreamSynchronize(nullptr));
    kern::ErrorTracker tr;
    for (int b = 0; b < kBins; ++b) tr.check(static_cast<size_t>(b), got[b], static_cast<double>(expected_[b]), 0.0);
    return tr.finish();
  }

  void uploadInputs(gpuStream_t s) override { dIn_.upload(hIn_.data(), size_, s); }
  void downloadOutputs(gpuStream_t s) override { dHist_.download(hHist_, kBins, s); }
  const void* deviceInput(int i) const override { return i == 0 ? dIn_.get() : nullptr; }
  void* deviceOutput(int i) const override { return i == 0 ? dHist_.get() : nullptr; }

 private:
  void check(const LaunchConfig& c) const {
    if (c.variant != "global" && c.variant != "shared" && c.variant != "shared4") unknownVariant(c);
    if (c.block < 32 || c.block > 1024 || c.block % 32) unknownVariant(c);
    if (c.variant != "global" && (c.param < 1 || c.param > 1024)) unknownVariant(c);
  }
  std::vector<unsigned> hIn_;
  std::vector<uint64_t> expected_;
  unsigned hHist_[kBins] = {};
  DeviceBuffer<unsigned> dIn_, dHist_;
};

}  // namespace

std::unique_ptr<Workload> makeHistogramWorkload() { return std::make_unique<HistogramWorkload>(); }

}  // namespace gpux
