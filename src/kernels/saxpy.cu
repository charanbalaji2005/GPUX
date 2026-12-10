// z = a * x + y (FP32, out-of-place) - a purely bandwidth-bound element-wise kernel.
//
// Variants
//   scalar : one element per thread, grid covers the array
//   stride : grid-stride loop, param = blocks per SM
//   vec4   : grid-stride loop with 128-bit float4 loads/stores, param = blocks per SM
#include "kernels/common.hpp"

namespace gpux {
namespace {

__global__ void saxpyScalar(float a, const float* __restrict__ x, const float* __restrict__ y,
                            float* __restrict__ z, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) z[i] = fmaf(a, x[i], y[i]);
}

__global__ void saxpyStride(float a, const float* __restrict__ x, const float* __restrict__ y,
                            float* __restrict__ z, size_t n) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
    z[i] = fmaf(a, x[i], y[i]);
}

__global__ void saxpyVec4(float a, const float* __restrict__ x, const float* __restrict__ y,
                          float* __restrict__ z, size_t n) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t n4 = n / 4;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  const float4* y4 = reinterpret_cast<const float4*>(y);
  float4* z4 = reinterpret_cast<float4*>(z);
  for (size_t i = tid; i < n4; i += stride) {
    const float4 xv = x4[i], yv = y4[i];
    z4[i] = make_float4(fmaf(a, xv.x, yv.x), fmaf(a, xv.y, yv.y), fmaf(a, xv.z, yv.z), fmaf(a, xv.w, yv.w));
  }
  for (size_t i = n4 * 4 + tid; i < n; i += stride) z[i] = fmaf(a, x[i], y[i]);
}

class SaxpyWorkload final : public kern::WorkloadBase {
 public:
  std::string name() const override { return "saxpy"; }
  std::string description() const override { return "FP32 element-wise z = a*x + y (bandwidth bound)"; }
  std::string sizeMeaning() const override { return "number of elements"; }
  size_t defaultSize() const override { return size_t{1} << 25; }
  size_t maxSize() const override { return size_t{1} << 29; }
  std::string category() const override { return "memory"; }
  std::string technique(const std::string& v) const override {
    if (v == "scalar") return "one element per thread";
    if (v == "stride") return "grid-stride loop";
    if (v == "vec4") return "grid-stride loop + 128-bit vector access";
    return "";
  }
  size_t deviceBytesRequired(size_t n) const override { return 3 * n * sizeof(float); }

  void setup(size_t size, uint64_t seed, const DeviceInfo& dev) override {
    beginSetup(size, seed, dev);
    hX_.resize(size);
    hY_.resize(size);
    Rng rng(seed);
    for (auto& v : hX_) v = rng.uniform(-1.0f, 1.0f);
    for (auto& v : hY_) v = rng.uniform(-1.0f, 1.0f);
    dX_.allocate(size);
    dY_.allocate(size);
    dZ_.allocate(size);
    uploadInputs(nullptr);
    GPUX_CUDA_CHECK(gpuStreamSynchronize(nullptr));
  }
  void release() override {
    dX_.reset(); dY_.reset(); dZ_.reset();
    hX_.clear(); hX_.shrink_to_fit(); hY_.clear(); hY_.shrink_to_fit(); hZ_.clear(); hZ_.shrink_to_fit();
  }

  std::vector<LaunchConfig> candidates() const override {
    std::vector<LaunchConfig> v;
    for (int b : {128, 256, 512, 1024}) v.push_back({"scalar", b, 0});
    for (const char* var : {"stride", "vec4"})
      for (int b : {128, 256, 512, 1024})
        for (int k : {1, 2, 4, 8, 16, 32}) v.push_back({var, b, k});
    return v;
  }
  LaunchConfig baseline() const override { return {"scalar", 256, 0}; }
  LaunchConfig handTuned() const override { return {"vec4", 256, 8}; }

  size_t gridFor(const LaunchConfig& c) const {
    if (c.variant == "scalar") return checkedGrid1D(kern::ceilDiv(size_, c.block));
    return strideGrid(c.param, c.block, c.variant == "vec4" ? kern::ceilDiv(size_, 4) : size_);
  }

  ResourceInfo resources(const LaunchConfig& c) const override {
    check(c);
    ResourceInfo r;
    r.threadsPerBlock = c.block;
    r.gridBlocks = gridFor(c);
    if (c.variant == "scalar") r.kernel = reinterpret_cast<const void*>(&saxpyScalar);
    else if (c.variant == "stride") r.kernel = reinterpret_cast<const void*>(&saxpyStride);
    else r.kernel = reinterpret_cast<const void*>(&saxpyVec4);
    return r;
  }
  Traffic algorithmicTraffic() const override { return {2.0 * size_, 12.0 * size_}; }
  Traffic modeledTraffic(const LaunchConfig& c) const override {
    Traffic t = algorithmicTraffic();
    t.flops = static_cast<double>(size_) * (c.variant == "vec4" ? 1.0 : (c.variant == "stride" ? 2.0 : 3.0));
    return t;
  }

  void run(const LaunchConfig& c, gpuStream_t s) override {
    check(c);
    const unsigned grid = static_cast<unsigned>(gridFor(c));
    if (c.variant == "scalar") saxpyScalar<<<grid, c.block, 0, s>>>(kA, dX_.get(), dY_.get(), dZ_.get(), size_);
    else if (c.variant == "stride") saxpyStride<<<grid, c.block, 0, s>>>(kA, dX_.get(), dY_.get(), dZ_.get(), size_);
    else saxpyVec4<<<grid, c.block, 0, s>>>(kA, dX_.get(), dY_.get(), dZ_.get(), size_);
    GPUX_CHECK_LAUNCH();
    last_ = c;
    ran_ = true;
  }
  void poisonOutputs(gpuStream_t s) override { dZ_.fillBytes(0xFF, s); }

  Validation validate() override {
    requireRun();
    hZ_.resize(size_);
    dZ_.download(hZ_.data(), size_, nullptr);
    GPUX_CUDA_CHECK(gpuStreamSynchronize(nullptr));
    kern::ErrorTracker tr;
    for (size_t i = 0; i < size_; ++i) {
      const double ax = static_cast<double>(kA) * hX_[i];
      const double exact = ax + hY_[i];
      tr.check(i, hZ_[i], exact, 3.0 * kern::kUnitRoundoff * (std::fabs(ax) + std::fabs(hY_[i])) + 1e-30);
    }
    return tr.finish();
  }

  void uploadInputs(gpuStream_t s) override {
    dX_.upload(hX_.data(), size_, s);
    dY_.upload(hY_.data(), size_, s);
  }
  void downloadOutputs(gpuStream_t s) override {
    hZ_.resize(size_);
    dZ_.download(hZ_.data(), size_, s);
  }
  const void* deviceInput(int i) const override { return i == 0 ? dX_.get() : (i == 1 ? dY_.get() : nullptr); }
  void* deviceOutput(int i) const override { return i == 0 ? dZ_.get() : nullptr; }

 private:
  static constexpr float kA = 1.7f;
  void check(const LaunchConfig& c) const {
    if (c.variant != "scalar" && c.variant != "stride" && c.variant != "vec4") unknownVariant(c);
    if (c.block < 32 || c.block > 1024 || c.block % 32) unknownVariant(c);
    if (c.variant != "scalar" && (c.param < 1 || c.param > 1024)) unknownVariant(c);
  }
  std::vector<float> hX_, hY_, hZ_;
  DeviceBuffer<float> dX_, dY_, dZ_;
};

}  // namespace

std::unique_ptr<Workload> makeSaxpyWorkload() { return std::make_unique<SaxpyWorkload>(); }

}  // namespace gpux
