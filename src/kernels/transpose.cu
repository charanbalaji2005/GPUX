// Out-of-place FP32 matrix transpose (square N x N, row-major).
//
// Variants (32x32 tiles, thread block = 32 x param threads; param = rows per pass)
//   naive  : coalesced reads, strided (uncoalesced) writes
//   tiled  : stage through shared memory so both reads and writes are coalesced
//            (column reads of the tile cause 32-way shared-memory bank conflicts)
//   padded : tiled with a +1 padding column, removing the bank conflicts
#include "kernels/common.hpp"

namespace gpux {
namespace {
constexpr int kTile = 32;

__global__ void transposeNaive(const float* __restrict__ in, float* __restrict__ out, int n) {
  const int x = blockIdx.x * kTile + threadIdx.x;
  for (int j = threadIdx.y; j < kTile; j += blockDim.y) {
    const int y = blockIdx.y * kTile + j;
    if (x < n && y < n) out[static_cast<size_t>(x) * n + y] = in[static_cast<size_t>(y) * n + x];
  }
}

template <int PAD>
__global__ void transposeTiled(const float* __restrict__ in, float* __restrict__ out, int n) {
  __shared__ float tile[kTile][kTile + PAD];
  int x = blockIdx.x * kTile + threadIdx.x;
  for (int j = threadIdx.y; j < kTile; j += blockDim.y) {
    const int y = blockIdx.y * kTile + j;
    if (x < n && y < n) tile[j][threadIdx.x] = in[static_cast<size_t>(y) * n + x];
  }
  __syncthreads();
  x = blockIdx.y * kTile + threadIdx.x;
  for (int j = threadIdx.y; j < kTile; j += blockDim.y) {
    const int y = blockIdx.x * kTile + j;
    if (x < n && y < n) out[static_cast<size_t>(y) * n + x] = tile[threadIdx.x][j];
  }
}

class TransposeWorkload final : public kern::WorkloadBase {
 public:
  std::string name() const override { return "transpose"; }
  std::string description() const override { return "FP32 out-of-place matrix transpose"; }
  std::string sizeMeaning() const override { return "matrix dimension N (N x N)"; }
  size_t defaultSize() const override { return 8192; }
  size_t maxSize() const override { return 32768; }
  std::string category() const override { return "linear-algebra"; }
  std::vector<size_t> testSizes() const override { return {1, 2, 7, 31, 33, 64, 100, 257}; }
  size_t quickSize() const override { return 64; }
  size_t testSize() const override { return 512; }
  std::string technique(const std::string& v) const override {
    if (v == "naive") return "direct copy with strided stores";
    if (v == "tiled") return "shared-memory staging (coalesced both ways)";
    if (v == "padded") return "shared-memory staging + bank-conflict padding";
    return "";
  }
  size_t deviceBytesRequired(size_t n) const override { return 2 * n * n * sizeof(float); }

  void setup(size_t size, uint64_t seed, const DeviceInfo& dev) override {
    beginSetup(size, seed, dev);
    hIn_.resize(size * size);
    Rng rng(seed);
    for (auto& x : hIn_) x = rng.uniform(-1.0f, 1.0f);
    dIn_.allocate(size * size);
    dOut_.allocate(size * size);
    uploadInputs(nullptr);
    GPUX_CUDA_CHECK(gpuStreamSynchronize(nullptr));
  }
  void release() override {
    dIn_.reset(); dOut_.reset();
    hIn_.clear(); hIn_.shrink_to_fit(); hOut_.clear(); hOut_.shrink_to_fit();
  }

  std::vector<LaunchConfig> candidates() const override {
    std::vector<LaunchConfig> v;
    for (const char* var : {"naive", "tiled", "padded"})
      for (int r : {4, 8, 16, 32}) v.push_back({var, 32 * r, r});
    return v;
  }
  LaunchConfig baseline() const override { return {"naive", 256, 8}; }
  LaunchConfig handTuned() const override { return {"padded", 256, 8}; }

  ResourceInfo resources(const LaunchConfig& c) const override {
    check(c);
    ResourceInfo r;
    r.threadsPerBlock = c.block;
    const size_t g = kern::ceilDiv(size_, kTile);
    r.gridBlocks = g * g;
    if (c.variant == "naive") r.kernel = reinterpret_cast<const void*>(&transposeNaive);
    else if (c.variant == "tiled") r.kernel = reinterpret_cast<const void*>(&transposeTiled<0>);
    else r.kernel = reinterpret_cast<const void*>(&transposeTiled<1>);
    return r;
  }

  Traffic algorithmicTraffic() const override {
    const double e = static_cast<double>(size_) * size_;
    return {0.0, 8.0 * e};
  }
  Traffic modeledTraffic(const LaunchConfig& c) const override {
    const double e = static_cast<double>(size_) * size_;
    Traffic t;
    // naive: each 4-byte strided store touches its own 32-byte sector (partially merged in L2).
    if (c.variant == "naive") { t.bytes = 4.0 * e + 4.0 * e * 4.0; t.flops = e * 2.0; }
    else if (c.variant == "tiled") { t.bytes = 8.0 * e; t.flops = e * 64.0; }  // 32-way bank-conflict replay weight
    else { t.bytes = 8.0 * e; t.flops = e * 2.0; }
    return t;
  }

  void run(const LaunchConfig& c, gpuStream_t s) override {
    check(c);
    const unsigned g = static_cast<unsigned>(kern::ceilDiv(size_, kTile));
    dim3 grid(g, g), block(kTile, c.param);
    const int n = static_cast<int>(size_);
    if (c.variant == "naive") transposeNaive<<<grid, block, 0, s>>>(dIn_.get(), dOut_.get(), n);
    else if (c.variant == "tiled") transposeTiled<0><<<grid, block, 0, s>>>(dIn_.get(), dOut_.get(), n);
    else transposeTiled<1><<<grid, block, 0, s>>>(dIn_.get(), dOut_.get(), n);
    GPUX_CHECK_LAUNCH();
    last_ = c;
    ran_ = true;
  }

  void poisonOutputs(gpuStream_t s) override { dOut_.fillBytes(0xFF, s); }

  Validation validate() override {
    requireRun();
    const size_t n = size_;
    hOut_.resize(n * n);
    dOut_.download(hOut_.data(), n * n, nullptr);
    GPUX_CUDA_CHECK(gpuStreamSynchronize(nullptr));
    kern::ErrorTracker tr;
    for (size_t r = 0; r < n; ++r)
      for (size_t c = 0; c < n; ++c) tr.check(r * n + c, hOut_[r * n + c], hIn_[c * n + r], 0.0);
    return tr.finish();
  }

  void uploadInputs(gpuStream_t s) override { dIn_.upload(hIn_.data(), hIn_.size(), s); }
  void downloadOutputs(gpuStream_t s) override {
    hOut_.resize(size_ * size_);
    dOut_.download(hOut_.data(), hOut_.size(), s);
  }
  const void* deviceInput(int i) const override { return i == 0 ? dIn_.get() : nullptr; }
  void* deviceOutput(int i) const override { return i == 0 ? dOut_.get() : nullptr; }

 private:
  void check(const LaunchConfig& c) const {
    if (c.variant != "naive" && c.variant != "tiled" && c.variant != "padded") unknownVariant(c);
    if (c.param < 1 || c.param > 32 || (32 % c.param) != 0 || c.block != 32 * c.param) unknownVariant(c);
  }
  std::vector<float> hIn_, hOut_;
  DeviceBuffer<float> dIn_, dOut_;
};

}  // namespace

std::unique_ptr<Workload> makeTransposeWorkload() { return std::make_unique<TransposeWorkload>(); }

}  // namespace gpux
