// Parallel sum reduction of FP32 values.
//
// Variants (each block produces one partial sum, combined with one atomicAdd per block)
//   naive   : interleaved shared-memory tree with divergent modulo branch, 1 element/thread
//   seq     : sequential addressing (no divergence / bank conflicts) + grid-stride accumulation
//   warp    : grid-stride accumulation + warp shuffles (__shfl_down_sync), 1 shared slot per warp
//   warp4   : as warp, with 128-bit float4 vectorised loads
// block = threads per block (power of two), param = blocks per SM for grid-stride variants
#include "kernels/common.hpp"

namespace gpux {
namespace {

__global__ void reduceNaive(const float* __restrict__ in, float* __restrict__ out, size_t n) {
  extern __shared__ float s[];
  const unsigned tid = threadIdx.x;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
  s[tid] = i < n ? in[i] : 0.0f;
  __syncthreads();
  for (unsigned st = 1; st < blockDim.x; st *= 2) {
    if (tid % (2 * st) == 0) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, s[0]);
}

__global__ void reduceSeq(const float* __restrict__ in, float* __restrict__ out, size_t n) {
  extern __shared__ float s[];
  const unsigned tid = threadIdx.x;
  float sum = 0.0f;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) sum += in[i];
  s[tid] = sum;
  __syncthreads();
  for (unsigned st = blockDim.x / 2; st > 0; st >>= 1) {
    if (tid < st) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, s[0]);
}

__device__ __forceinline__ float warpSum(float v) { return dev::warpReduceSum(v); }

template <bool VEC4>
__global__ void reduceWarp(const float* __restrict__ in, float* __restrict__ out, size_t n) {
  __shared__ float warpSums[dev::kMaxWarpsPerBlock];
  float sum = 0.0f;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  if (VEC4) {
    const size_t n4 = n / 4;  // gpuMalloc guarantees >= 256-byte alignment
    const float4* in4 = reinterpret_cast<const float4*>(in);
    for (size_t i = tid; i < n4; i += stride) {
      const float4 v = in4[i];
      sum += (v.x + v.y) + (v.z + v.w);
    }
    for (size_t i = n4 * 4 + tid; i < n; i += stride) sum += in[i];
  } else {
    for (size_t i = tid; i < n; i += stride) sum += in[i];
  }
  sum = warpSum(sum);
  const int lane = dev::laneId(), warp = dev::warpId();
  if (lane == 0) warpSums[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    sum = lane < dev::warpsPerBlock() ? warpSums[lane] : 0.0f;
    sum = warpSum(sum);
    if (lane == 0) atomicAdd(out, sum);
  }
}

class ReductionWorkload final : public kern::WorkloadBase {
 public:
  std::string name() const override { return "reduction"; }
  std::string description() const override { return "FP32 parallel sum reduction"; }
  std::string sizeMeaning() const override { return "number of elements"; }
  size_t defaultSize() const override { return size_t{1} << 25; }
  size_t maxSize() const override { return size_t{1} << 30; }
  std::string category() const override { return "primitives"; }
  std::string technique(const std::string& v) const override {
    if (v == "naive") return "interleaved shared-memory tree (divergent)";
    if (v == "seq") return "sequential addressing + grid-stride accumulation";
    if (v == "warp") return "warp-shuffle reduction + grid-stride";
    if (v == "warp4") return "warp-shuffle reduction + 128-bit vector loads";
    return "";
  }
  size_t deviceBytesRequired(size_t n) const override { return n * sizeof(float) + 256; }

  void setup(size_t size, uint64_t seed, const DeviceInfo& dev) override {
    beginSetup(size, seed, dev);
    hIn_.resize(size);
    Rng rng(seed);
    exact_ = 0.0;
    for (auto& x : hIn_) { x = rng.uniform(0.0f, 1.0f); exact_ += x; }
    dIn_.allocate(size);
    dOut_.allocate(1);
    uploadInputs(nullptr);
    GPUX_CUDA_CHECK(gpuStreamSynchronize(nullptr));
  }
  void release() override { dIn_.reset(); dOut_.reset(); hIn_.clear(); hIn_.shrink_to_fit(); }

  std::vector<LaunchConfig> candidates() const override {
    std::vector<LaunchConfig> v;
    for (int b : {128, 256, 512, 1024}) v.push_back({"naive", b, 0});
    for (const char* var : {"seq", "warp", "warp4"})
      for (int b : {128, 256, 512, 1024})
        for (int k : {1, 2, 4, 8, 16, 32}) v.push_back({var, b, k});
    return v;
  }
  LaunchConfig baseline() const override { return {"naive", 256, 0}; }
  LaunchConfig handTuned() const override { return {"warp", 256, 4}; }

  size_t gridFor(const LaunchConfig& c) const {
    if (c.variant == "naive") return checkedGrid1D(kern::ceilDiv(size_, c.block));
    const size_t work = c.variant == "warp4" ? kern::ceilDiv(size_, 4) : size_;
    return strideGrid(c.param, c.block, work);
  }

  ResourceInfo resources(const LaunchConfig& c) const override {
    checkBlock(c);
    ResourceInfo r;
    r.threadsPerBlock = c.block;
    r.gridBlocks = gridFor(c);
    if (c.variant == "naive") { r.kernel = reinterpret_cast<const void*>(&reduceNaive); r.dynamicSmemBytes = c.block * sizeof(float); }
    else if (c.variant == "seq") { r.kernel = reinterpret_cast<const void*>(&reduceSeq); r.dynamicSmemBytes = c.block * sizeof(float); }
    else if (c.variant == "warp") r.kernel = reinterpret_cast<const void*>(&reduceWarp<false>);
    else if (c.variant == "warp4") r.kernel = reinterpret_cast<const void*>(&reduceWarp<true>);
    else unknownVariant(c);
    r.launches = 2;  // memset + kernel
    return r;
  }

  Traffic algorithmicTraffic() const override { return {static_cast<double>(size_), 4.0 * size_}; }
  Traffic modeledTraffic(const LaunchConfig& c) const override {
    const double n = static_cast<double>(size_);
    Traffic t{n, 4.0 * n};
    const double logB = std::log2(static_cast<double>(c.block));
    // Instruction weight per element: tree steps executed per element dominate for 1 element/thread.
    if (c.variant == "naive") t.flops = n * (4.0 + 3.0 * logB);
    else if (c.variant == "seq") t.flops = n * 2.0;
    else if (c.variant == "warp") t.flops = n * 1.5;
    else t.flops = n * 1.0;
    return t;
  }

  void run(const LaunchConfig& c, gpuStream_t s) override {
    checkBlock(c);
    GPUX_CUDA_CHECK(gpuMemsetAsync(dOut_.get(), 0, sizeof(float), s));
    const unsigned grid = static_cast<unsigned>(gridFor(c));
    const size_t smem = c.block * sizeof(float);
    if (c.variant == "naive") reduceNaive<<<grid, c.block, smem, s>>>(dIn_.get(), dOut_.get(), size_);
    else if (c.variant == "seq") reduceSeq<<<grid, c.block, smem, s>>>(dIn_.get(), dOut_.get(), size_);
    else if (c.variant == "warp") reduceWarp<false><<<grid, c.block, 0, s>>>(dIn_.get(), dOut_.get(), size_);
    else if (c.variant == "warp4") reduceWarp<true><<<grid, c.block, 0, s>>>(dIn_.get(), dOut_.get(), size_);
    else unknownVariant(c);
    GPUX_CHECK_LAUNCH();
    last_ = c;
    ran_ = true;
  }

  void poisonOutputs(gpuStream_t s) override { dOut_.fillBytes(0xFF, s); }

  Validation validate() override {
    requireRun();
    float got = 0.0f;
    dOut_.download(&got, 1, nullptr);
    GPUX_CUDA_CHECK(gpuStreamSynchronize(nullptr));
    // Rigorous bound: the deepest addition chain is the per-thread sequential
    // sum plus the block tree, warp tree and atomic accumulation across blocks.
    const size_t grid = gridFor(last_);
    const double threads = static_cast<double>(grid) * last_.block;
    const double perThread = std::ceil(static_cast<double>(size_) / threads) + 2.0;
    const double depth = perThread + std::log2(static_cast<double>(last_.block)) + 5.0 + static_cast<double>(grid);
    const double tol = 1.01 * depth * kern::kUnitRoundoff * exact_ + 1e-6;  // inputs >= 0: sum|x| == sum
    kern::ErrorTracker tr;
    tr.check(0, got, exact_, tol);
    return tr.finish();
  }

  void uploadInputs(gpuStream_t s) override { dIn_.upload(hIn_.data(), hIn_.size(), s); }
  void downloadOutputs(gpuStream_t s) override { dOut_.download(&hOut_, 1, s); }
  const void* deviceInput(int i) const override { return i == 0 ? dIn_.get() : nullptr; }
  void* deviceOutput(int i) const override { return i == 0 ? dOut_.get() : nullptr; }

 private:
  void checkBlock(const LaunchConfig& c) const {
    if (c.block < 32 || c.block > 1024 || (c.block & (c.block - 1)) != 0) unknownVariant(c);
    if (c.variant != "naive" && (c.param < 1 || c.param > 1024)) unknownVariant(c);
  }
  std::vector<float> hIn_;
  float hOut_ = 0.0f;
  double exact_ = 0.0;
  DeviceBuffer<float> dIn_, dOut_;
};

}  // namespace

std::unique_ptr<Workload> makeReductionWorkload() { return std::make_unique<ReductionWorkload>(); }

}  // namespace gpux
