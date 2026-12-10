// Inclusive prefix sum (scan) of 32-bit integers, any length, multi-level.
//
// Structure (both variants): scan each tile and emit its total -> recursively
// scan the tile totals -> add the scanned totals back as offsets.
// Variants
//   hillis : Hillis-Steele scan in double-buffered shared memory, 1 item/thread
//            (O(n log n) work), param = 1
//   warp   : each thread scans `param` consecutive items in registers, then a
//            warp-shuffle scan of thread totals and a scan of warp totals
//            (work-efficient), param = items per thread (1, 4, 8)
#include "kernels/common.hpp"

namespace gpux {
namespace {

__global__ void scanHillis(const int* in, int* out, int* blockSums, size_t n) {
  extern __shared__ int buf[];  // 2 * blockDim.x
  const int tid = threadIdx.x, B = blockDim.x;
  const size_t i = static_cast<size_t>(blockIdx.x) * B + tid;
  int cur = 0;
  buf[tid] = i < n ? in[i] : 0;
  __syncthreads();
  for (int off = 1; off < B; off <<= 1) {
    const int nxt = 1 - cur;
    int v = buf[cur * B + tid];
    if (tid >= off) v += buf[cur * B + tid - off];
    buf[nxt * B + tid] = v;
    __syncthreads();
    cur = nxt;
  }
  if (i < n) out[i] = buf[cur * B + tid];
  if (tid == B - 1) blockSums[blockIdx.x] = buf[cur * B + tid];
}

template <int ITEMS>
__global__ void scanWarp(const int* in, int* out, int* blockSums, size_t n) {
  __shared__ int warpTotals[dev::kMaxWarpsPerBlock];
  const int tid = threadIdx.x;
  const size_t base = (static_cast<size_t>(blockIdx.x) * blockDim.x + tid) * ITEMS;
  int v[ITEMS];
  int run = 0;
#pragma unroll
  for (int k = 0; k < ITEMS; ++k) {
    const size_t idx = base + k;
    run += idx < n ? in[idx] : 0;
    v[k] = run;  // thread-local inclusive scan
  }
  const int lane = dev::laneId(), warp = dev::warpId();
  const int x = dev::warpInclusiveScan(run);
  if (lane == GPUX_WARP_SIZE - 1) warpTotals[warp] = x;
  __syncthreads();
  if (warp == 0) {
    const int nw = dev::warpsPerBlock();
    int t = lane < nw ? warpTotals[lane] : 0;
    t = dev::warpInclusiveScan(t);
    if (lane < nw) warpTotals[lane] = t;
  }
  __syncthreads();
  const int prefix = x - run + (warp > 0 ? warpTotals[warp - 1] : 0);  // exclusive prefix of this thread
#pragma unroll
  for (int k = 0; k < ITEMS; ++k) {
    const size_t idx = base + k;
    if (idx < n) out[idx] = v[k] + prefix;
  }
  if (tid == static_cast<int>(blockDim.x) - 1) blockSums[blockIdx.x] = prefix + run;
}

__global__ void addOffsets(int* data, const int* scannedSums, size_t n, size_t tile) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const size_t b = i / tile;
    if (b > 0) data[i] += scannedSums[b - 1];
  }
}

class ScanWorkload final : public kern::WorkloadBase {
 public:
  std::string name() const override { return "scan"; }
  std::string description() const override { return "INT32 inclusive prefix sum (multi-level)"; }
  std::string sizeMeaning() const override { return "number of elements"; }
  size_t defaultSize() const override { return size_t{1} << 25; }
  size_t maxSize() const override { return size_t{1} << 28; }  // max total 3*2^28 fits in int32
  std::string category() const override { return "primitives"; }
  std::string technique(const std::string& v) const override {
    if (v == "hillis") return "Hillis-Steele shared-memory scan";
    if (v == "warp") return "register + warp-shuffle work-efficient scan";
    return "";
  }
  size_t deviceBytesRequired(size_t n) const override {
    size_t bytes = 2 * n * sizeof(int);
    for (size_t s = n; s > 1;) { s = kern::ceilDiv(s, kMinTile); bytes += s * sizeof(int); }
    return bytes + 256;
  }

  void setup(size_t size, uint64_t seed, const DeviceInfo& dev) override {
    beginSetup(size, seed, dev);
    hIn_.resize(size);
    Rng rng(seed);
    for (auto& v : hIn_) v = static_cast<int>(rng.below(4));
    dIn_.allocate(size);
    dOut_.allocate(size);
    levels_.clear();
    for (size_t s = size;;) {
      s = kern::ceilDiv(s, kMinTile);
      levels_.emplace_back(s);
      if (s <= 1) break;
    }
    uploadInputs(nullptr);
    GPUX_CUDA_CHECK(gpuStreamSynchronize(nullptr));
  }
  void release() override {
    dIn_.reset(); dOut_.reset(); levels_.clear();
    hIn_.clear(); hIn_.shrink_to_fit(); hOut_.clear(); hOut_.shrink_to_fit();
  }

  std::vector<LaunchConfig> candidates() const override {
    std::vector<LaunchConfig> v;
    for (int b : {256, 512, 1024}) v.push_back({"hillis", b, 1});
    for (int b : {256, 512, 1024})
      for (int it : {1, 4, 8}) v.push_back({"warp", b, it});
    return v;
  }
  LaunchConfig baseline() const override { return {"hillis", 512, 1}; }
  LaunchConfig handTuned() const override { return {"warp", 256, 4}; }

  ResourceInfo resources(const LaunchConfig& c) const override {
    check(c);
    ResourceInfo r;
    r.threadsPerBlock = c.block;
    const size_t tile = static_cast<size_t>(c.block) * c.param;
    r.gridBlocks = kern::ceilDiv(size_, tile);
    r.launches = 1;
    for (size_t s = r.gridBlocks; s > 1; s = kern::ceilDiv(s, tile)) r.launches += 2;
    if (c.variant == "hillis") { r.kernel = reinterpret_cast<const void*>(&scanHillis); r.dynamicSmemBytes = 2 * c.block * sizeof(int); }
    else if (c.param == 1) r.kernel = reinterpret_cast<const void*>(&scanWarp<1>);
    else if (c.param == 4) r.kernel = reinterpret_cast<const void*>(&scanWarp<4>);
    else r.kernel = reinterpret_cast<const void*>(&scanWarp<8>);
    return r;
  }
  Traffic algorithmicTraffic() const override { return {static_cast<double>(size_), 8.0 * size_}; }
  Traffic modeledTraffic(const LaunchConfig& c) const override {
    const double n = static_cast<double>(size_);
    Traffic t{n, 8.0 * n};
    if (size_ > static_cast<size_t>(c.block) * c.param) t.bytes += 8.0 * n;  // offset pass
    if (c.variant == "hillis") t.flops = n * 3.0 * std::log2(static_cast<double>(c.block));
    else t.flops = n * (2.0 + 10.0 / c.param);
    return t;
  }

  void run(const LaunchConfig& c, gpuStream_t s) override {
    check(c);
    scanLevel(c, dIn_.get(), dOut_.get(), size_, 0, s);
    last_ = c;
    ran_ = true;
  }
  void poisonOutputs(gpuStream_t s) override { dOut_.fillBytes(0xFF, s); }

  Validation validate() override {
    requireRun();
    hOut_.resize(size_);
    dOut_.download(hOut_.data(), size_, nullptr);
    GPUX_CUDA_CHECK(gpuStreamSynchronize(nullptr));
    kern::ErrorTracker tr;
    long long acc = 0;
    for (size_t i = 0; i < size_; ++i) {
      acc += hIn_[i];
      tr.check(i, hOut_[i], static_cast<double>(acc), 0.0);
    }
    return tr.finish();
  }

  void uploadInputs(gpuStream_t s) override { dIn_.upload(hIn_.data(), size_, s); }
  void downloadOutputs(gpuStream_t s) override {
    hOut_.resize(size_);
    dOut_.download(hOut_.data(), size_, s);
  }
  const void* deviceInput(int i) const override { return i == 0 ? dIn_.get() : nullptr; }
  void* deviceOutput(int i) const override { return i == 0 ? dOut_.get() : nullptr; }

 private:
  static constexpr size_t kMinTile = 256;  // smallest tile among candidates -> sizes scratch levels

  void check(const LaunchConfig& c) const {
    if (c.block < 256 || c.block > 1024 || (c.block & (c.block - 1)) != 0) unknownVariant(c);
    if (c.variant == "hillis" && c.param != 1) unknownVariant(c);
    if (c.variant == "warp" && c.param != 1 && c.param != 4 && c.param != 8) unknownVariant(c);
    if (c.variant != "hillis" && c.variant != "warp") unknownVariant(c);
  }

  void scanLevel(const LaunchConfig& c, const int* in, int* out, size_t n, size_t level, gpuStream_t s) {
    const size_t tile = static_cast<size_t>(c.block) * c.param;
    const size_t blocks = kern::ceilDiv(n, tile);
    if (level >= levels_.size() || blocks > levels_[level].size()) throw Error("scan: scratch level overflow");
    int* sums = levels_[level].get();
    const unsigned grid = static_cast<unsigned>(checkedGrid1D(blocks));
    if (c.variant == "hillis") scanHillis<<<grid, c.block, 2 * c.block * sizeof(int), s>>>(in, out, sums, n);
    else if (c.param == 1) scanWarp<1><<<grid, c.block, 0, s>>>(in, out, sums, n);
    else if (c.param == 4) scanWarp<4><<<grid, c.block, 0, s>>>(in, out, sums, n);
    else scanWarp<8><<<grid, c.block, 0, s>>>(in, out, sums, n);
    GPUX_CHECK_LAUNCH();
    if (blocks > 1) {
      scanLevel(c, sums, sums, blocks, level + 1, s);  // in-place: each block reads its tile before writing
      const unsigned g2 = static_cast<unsigned>(strideGrid(8, 256, n));
      addOffsets<<<g2, 256, 0, s>>>(out, sums, n, tile);
      GPUX_CHECK_LAUNCH();
    }
  }

  std::vector<int> hIn_, hOut_;
  DeviceBuffer<int> dIn_, dOut_;
  std::vector<DeviceBuffer<int>> levels_;
};

}  // namespace

std::unique_ptr<Workload> makeScanWorkload() { return std::make_unique<ScanWorkload>(); }

}  // namespace gpux
