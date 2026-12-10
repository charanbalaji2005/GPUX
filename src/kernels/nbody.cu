// All-pairs gravitational N-body acceleration with Plummer softening (G = 1):
//   a_i = sum_j m_j (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^(3/2)
// Bodies are float4 (x, y, z, mass); the output is float4 (ax, ay, az, 0). One run() is one
// force evaluation (no time integration): N^2 interactions, compute bound for large N.
// The j = i term is exactly zero (r_j - r_i = 0) and is not special-cased. Every variant
// accumulates the interactions of a body in ascending j order with one accumulator per
// component; out-of-range bodies in a partial tile are zero-mass padding (contribute +0).
//
// Variants (LaunchConfig {variant, block, param}; 1-D thread blocks of `block` threads)
//   naive  : one body per thread, every thread streams all N bodies from global memory.
//            param = 0 (unused).
//   tiled  : bodies are staged through shared memory in tiles of `block` bodies (one load per
//            thread per tile), then every thread reads the tile from shared memory.
//            param = tile = block size; inner loop not unrolled.
//   unroll : tiled, with the inner loop unrolled param times (4/8/16) to cut loop overhead
//            and expose independent shared-memory loads. Tile = block size.
//   multi  : tiled + several bodies per thread: each thread owns param (2/4) bodies, strided
//            by `block` for coalescing, and reuses every shared-memory body for all of them.
//            Tile = block size, inner loop unrolled by 4.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kernels/common.hpp"
#include "kernels/stencil_common.hpp"

namespace gpux {
namespace {

constexpr float kEps2 = 0.0025f;  // softening eps = 0.05 (positions in [-1, 1)^3)

__device__ __forceinline__ void interact(const float4 bi, const float4 bj, float& ax, float& ay, float& az) {
  const float dx = bj.x - bi.x, dy = bj.y - bi.y, dz = bj.z - bi.z;
  const float r2 = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, kEps2)));
  const float inv = rsqrtf(r2);
  const float s = bj.w * (inv * inv * inv);
  ax = fmaf(dx, s, ax);
  ay = fmaf(dy, s, ay);
  az = fmaf(dz, s, az);
}

__global__ void nbodyNaive(const float4* pos, float4* acc, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float4 bi = pos[i];
  float ax = 0.0f, ay = 0.0f, az = 0.0f;
  for (int j = 0; j < n; ++j) interact(bi, pos[j], ax, ay, az);
  acc[i] = make_float4(ax, ay, az, 0.0f);
}

// Dynamic shared memory: blockDim.x float4. U = inner-loop unroll factor (1 = not unrolled).
template <int U>
__global__ void nbodyTiled(const float4* __restrict__ pos, float4* __restrict__ acc, int n) {
  extern __shared__ float4 tile[];
  const int B = blockDim.x;
  const int i = blockIdx.x * B + threadIdx.x;
  const float4 bi = i < n ? pos[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float ax = 0.0f, ay = 0.0f, az = 0.0f;
  for (int base = 0; base < n; base += B) {
    const int j = base + threadIdx.x;
    tile[threadIdx.x] = j < n ? pos[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __syncthreads();
#pragma unroll U
    for (int k = 0; k < B; ++k) interact(bi, tile[k], ax, ay, az);
    __syncthreads();
  }
  if (i < n) acc[i] = make_float4(ax, ay, az, 0.0f);
}

template <int P>
__global__ void nbodyMulti(const float4* __restrict__ pos, float4* __restrict__ acc, int n) {
  extern __shared__ float4 tile[];
  const int B = blockDim.x;
  const int first = blockIdx.x * B * P + threadIdx.x;
  float4 bi[P];
  float ax[P], ay[P], az[P];
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int i = first + p * B;
    bi[p] = i < n ? pos[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    ax[p] = ay[p] = az[p] = 0.0f;
  }
  for (int base = 0; base < n; base += B) {
    const int j = base + threadIdx.x;
    tile[threadIdx.x] = j < n ? pos[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __syncthreads();
#pragma unroll 4
    for (int k = 0; k < B; ++k) {
      const float4 bj = tile[k];
#pragma unroll
      for (int p = 0; p < P; ++p) interact(bi[p], bj, ax[p], ay[p], az[p]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int p = 0; p < P; ++p) {
    const int i = first + p * B;
    if (i < n) acc[i] = make_float4(ax[p], ay[p], az[p], 0.0f);
  }
}

class NbodyWorkload final : public kern::WorkloadBase {
 public:
  std::string name() const override { return "nbody"; }
  std::string description() const override {
    return "All-pairs gravitational N-body accelerations with softening (one force evaluation, FP32)";
  }
  std::string sizeMeaning() const override { return "number of bodies N"; }
  std::string category() const override { return "physics"; }
  std::string technique(const std::string& v) const override {
    if (v == "naive") return "one body per thread, all bodies read from global memory";
    if (v == "tiled") return "shared-memory tiles of bodies";
    if (v == "unroll") return "shared-memory tiles + unrolled inner loop";
    if (v == "multi") return "shared-memory tiles + several bodies per thread (register blocking)";
    return "";
  }
  size_t defaultSize() const override { return 65536; }
  size_t maxSize() const override { return 131072; }
  std::vector<size_t> testSizes() const override { return {1, 2, 7, 31, 33, 100, 257, 1000}; }
  size_t quickSize() const override { return 1024; }
  size_t testSize() const override { return 8192; }
  size_t deviceBytesRequired(size_t n) const override { return 2 * n * sizeof(float4); }

  void setup(size_t size, uint64_t seed, const DeviceInfo& dev) override {
    beginSetup(size, seed, dev);
    Rng rng(seed);
    hPos_.resize(size);
    const float mScale = 1.0f / static_cast<float>(size);  // total mass ~ 1
    for (auto& b : hPos_) {
      b.x = rng.uniform(-1.0f, 1.0f);
      b.y = rng.uniform(-1.0f, 1.0f);
      b.z = rng.uniform(-1.0f, 1.0f);
      b.w = rng.uniform(0.5f, 1.5f) * mScale;
    }
    dPos_.allocate(size);
    dAcc_.allocate(size);
    uploadInputs(nullptr);
    GPUX_GPU_CHECK(gpuStreamSynchronize(nullptr));
  }
  void release() override {
    dPos_.reset(); dAcc_.reset();
    hPos_.clear(); hPos_.shrink_to_fit(); hAcc_.clear(); hAcc_.shrink_to_fit();
  }

  std::vector<LaunchConfig> candidates() const override {
    std::vector<LaunchConfig> v;
    for (int b : {64, 128, 256, 512}) v.push_back({"naive", b, 0});
    for (int b : {64, 128, 256, 512, 1024}) v.push_back({"tiled", b, b});
    for (int b : {64, 128, 256, 512})
      for (int u : {4, 8, 16}) v.push_back({"unroll", b, u});
    for (int b : {64, 128, 256, 512})
      for (int p : {2, 4}) v.push_back({"multi", b, p});
    return v;
  }
  LaunchConfig baseline() const override { return {"naive", 256, 0}; }
  LaunchConfig handTuned() const override { return {"tiled", 256, 256}; }

  ResourceInfo resources(const LaunchConfig& c) const override {
    check(c);
    ResourceInfo r;
    r.threadsPerBlock = c.block;
    r.gridBlocks = gridFor(c);
    r.dynamicSmemBytes = c.variant == "naive" ? 0 : static_cast<size_t>(c.block) * sizeof(float4);
    r.kernel = kernelFor(c);
    return r;
  }

  // 20 flops per interaction (the usual convention: 3 sub, 6 for r^2, rsqrt, 2 mul, 1 mul, 6 fma).
  static constexpr double kFlopsPerInteraction = 20.0;
  Traffic algorithmicTraffic() const override {
    const double n = static_cast<double>(size_);
    return {kFlopsPerInteraction * n * n, 32.0 * n};
  }
  // Compute bound: flops are issue-slot weighted per interaction (20 + load/loop overhead:
  // a global load per interaction for naive, a shared load for tiled, less loop overhead when
  // unrolled, one shared load per P interactions for multi). Bytes: every block streams all
  // N bodies through L2 (counted at 1/4 weight, L2 being several times faster than DRAM).
  Traffic modeledTraffic(const LaunchConfig& c) const override {
    const double n = static_cast<double>(size_);
    const double blocks = static_cast<double>(gridFor(c));
    Traffic t;
    t.bytes = 32.0 * n + 0.25 * 16.0 * n * blocks;
    double overhead = 0.0;
    if (c.variant == "naive") overhead = 8.0;
    else if (c.variant == "tiled") overhead = 5.0;
    else if (c.variant == "unroll") overhead = 2.0 + 2.0 / c.param;
    else overhead = 2.0 / c.param + 0.5;
    t.flops = (kFlopsPerInteraction + overhead) * n * n;
    return t;
  }

  void run(const LaunchConfig& c, gpuStream_t s) override {
    check(c);
    const unsigned g = static_cast<unsigned>(gridFor(c));
    const int n = static_cast<int>(size_);
    const size_t sm = static_cast<size_t>(c.block) * sizeof(float4);
    const float4* p = dPos_.get();
    float4* a = dAcc_.get();
    if (c.variant == "naive") nbodyNaive<<<g, c.block, 0, s>>>(p, a, n);
    else if (c.variant == "tiled") nbodyTiled<1><<<g, c.block, sm, s>>>(p, a, n);
    else if (c.variant == "unroll") {
      if (c.param == 4) nbodyTiled<4><<<g, c.block, sm, s>>>(p, a, n);
      else if (c.param == 8) nbodyTiled<8><<<g, c.block, sm, s>>>(p, a, n);
      else nbodyTiled<16><<<g, c.block, sm, s>>>(p, a, n);
    } else {
      if (c.param == 2) nbodyMulti<2><<<g, c.block, sm, s>>>(p, a, n);
      else nbodyMulti<4><<<g, c.block, sm, s>>>(p, a, n);
    }
    GPUX_CHECK_LAUNCH();
    last_ = c;
    ran_ = true;
  }
  void poisonOutputs(gpuStream_t s) override { dAcc_.fillBytes(0xFF, s); }

  Validation validate() override {
    requireRun();
    const size_t n = size_;
    hAcc_.resize(n);
    dAcc_.download(hAcc_.data(), n, nullptr);
    GPUX_GPU_CHECK(gpuStreamSynchronize(nullptr));
    // Deterministic sample of up to 256 bodies spread over [0, N-1] (all bodies if N <= 256),
    // each checked against an O(N) double-precision sum.
    // Tolerance (per component, rigorous to first order for the GPU's ascending-j recursive
    // summation): each accumulation step rounds once, |err| <= u |s_k| for partial sum s_k,
    // and each FP32 term t_j = m_j d inv^3 carries a relative error <= ~22u (difference,
    // r^2, rsqrt <= 2 ulp, cube, mass product); we use 32u. So
    //   tol = u * (sum_k |s_k| + 32 sum_j |t_j|).
    const size_t samples = std::min<size_t>(n, 256);
    std::vector<size_t> idx(samples);
    for (size_t k = 0; k < samples; ++k) idx[k] = samples == n ? k : (k * (n - 1)) / (samples - 1);
    std::vector<double> ref(3 * samples), tol(3 * samples);
    const double u = kern::kUnitRoundoff, eps2 = kEps2;
    const int ns = static_cast<int>(samples);
    const bool par = samples * n >= stencil::kParallelWork;
    GPUX_OMP_FOR_IF(par)
    for (int k = 0; k < ns; ++k) {
      const float4 bi = hPos_[idx[static_cast<size_t>(k)]];
      double s[3] = {0, 0, 0}, sumPartial[3] = {0, 0, 0}, sumTerms[3] = {0, 0, 0};
      for (size_t j = 0; j < n; ++j) {
        const float4 bj = hPos_[j];
        const double d[3] = {static_cast<double>(bj.x) - bi.x, static_cast<double>(bj.y) - bi.y,
                             static_cast<double>(bj.z) - bi.z};
        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + eps2;
        const double w = static_cast<double>(bj.w) / (r2 * std::sqrt(r2));
        for (int c = 0; c < 3; ++c) {
          const double t = d[c] * w;
          s[c] += t;
          sumPartial[c] += std::fabs(s[c]);
          sumTerms[c] += std::fabs(t);
        }
      }
      for (int c = 0; c < 3; ++c) {
        ref[3 * static_cast<size_t>(k) + c] = s[c];
        tol[3 * static_cast<size_t>(k) + c] = u * (sumPartial[c] + 32.0 * sumTerms[c]) + 1e-30;
      }
    }
    kern::ErrorTracker tr;
    for (size_t k = 0; k < samples; ++k) {
      const float4 g = hAcc_[idx[k]];
      tr.check(3 * idx[k] + 0, g.x, ref[3 * k + 0], tol[3 * k + 0]);
      tr.check(3 * idx[k] + 1, g.y, ref[3 * k + 1], tol[3 * k + 1]);
      tr.check(3 * idx[k] + 2, g.z, ref[3 * k + 2], tol[3 * k + 2]);
      tr.check(3 * idx[k] + 2, g.w, 0.0, 0.0);
    }
    return tr.finish();
  }

  void uploadInputs(gpuStream_t s) override { dPos_.upload(hPos_.data(), hPos_.size(), s); }
  void downloadOutputs(gpuStream_t s) override {
    hAcc_.resize(size_);
    dAcc_.download(hAcc_.data(), hAcc_.size(), s);
  }
  const void* deviceInput(int i) const override { return i == 0 ? dPos_.get() : nullptr; }
  void* deviceOutput(int i) const override { return i == 0 ? dAcc_.get() : nullptr; }

 private:
  void check(const LaunchConfig& c) const {
    const int b = c.block, p = c.param;
    if (b < 32 || b > 1024 || b % 32) unknownVariant(c);
    if (c.variant == "naive") {
      if (p != 0) unknownVariant(c);
    } else if (c.variant == "tiled") {
      if (p != b) unknownVariant(c);
    } else if (c.variant == "unroll") {
      if (p != 4 && p != 8 && p != 16) unknownVariant(c);
    } else if (c.variant == "multi") {
      if (p != 2 && p != 4) unknownVariant(c);
    } else {
      unknownVariant(c);
    }
  }
  size_t gridFor(const LaunchConfig& c) const {
    const size_t per = static_cast<size_t>(c.block) * (c.variant == "multi" ? static_cast<size_t>(c.param) : 1u);
    return checkedGrid1D(kern::ceilDiv(size_, per));
  }
  static const void* kernelFor(const LaunchConfig& c) {
    if (c.variant == "naive") return reinterpret_cast<const void*>(&nbodyNaive);
    if (c.variant == "tiled") return reinterpret_cast<const void*>(&nbodyTiled<1>);
    if (c.variant == "unroll") {
      if (c.param == 4) return reinterpret_cast<const void*>(&nbodyTiled<4>);
      if (c.param == 8) return reinterpret_cast<const void*>(&nbodyTiled<8>);
      return reinterpret_cast<const void*>(&nbodyTiled<16>);
    }
    return c.param == 2 ? reinterpret_cast<const void*>(&nbodyMulti<2>) : reinterpret_cast<const void*>(&nbodyMulti<4>);
  }

  std::vector<float4> hPos_, hAcc_;
  DeviceBuffer<float4> dPos_, dAcc_;
};

}  // namespace

std::unique_ptr<Workload> makeNbodyWorkload() { return std::make_unique<NbodyWorkload>(); }

}  // namespace gpux
