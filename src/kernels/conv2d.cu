// 2-D convolution of an N x N FP32 image with a fixed, seeded, non-separable 5x5 filter
// (correlation form: out[y][x] = sum_{dy,dx} w[dy+2][dx+2] * in[y+dy][x+dx]) with
// clamp-to-edge borders.
//
// Variants (LaunchConfig {variant, block, param}; block = total threads per block)
//   naive    : one output per thread, every tap reads the input AND the filter weight from
//              global memory. Thread block = param x (block/param); param = block width.
//   argfilter: same mapping, but the 25 weights are passed by value as a kernel-argument
//              struct (constant/kernarg memory), removing 25 global loads per output.
//              param = block width.
//   tiled    : the (T+4)^2 input tile with its 2-pixel halo is staged once in shared memory
//              and reused by all 25 taps of all T*T outputs; weights by value.
//              param = output tile edge T (8/16/32); thread block = T x (block/T), each thread
//              computes every (block/T)-th row of its tile column.
//   regblock : shared-memory tile + register blocking: thread block = 32 x (block/32), each
//              thread computes param consecutive outputs of one column, sliding down the tile
//              so every 5-wide shared-memory row read feeds up to 5 outputs (5(R+4)/R shared
//              loads per output instead of 25). param = outputs per thread R (2/4/8).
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

using stencil::clampi;
constexpr int kRad = 2;
constexpr int kDiam = 2 * kRad + 1;
constexpr int kTaps = kDiam * kDiam;
constexpr int kRegWidth = 32;  // output columns per block in the regblock variant

struct Filter {
  float w[kTaps];
};

__global__ void conv2dNaive(const float* in, float* out, const float* w, int n) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= n || y >= n) return;
  float acc = 0.0f;
  for (int dy = -kRad; dy <= kRad; ++dy) {
    const int yy = clampi(y + dy, 0, n - 1);
    for (int dx = -kRad; dx <= kRad; ++dx) {
      const int xx = clampi(x + dx, 0, n - 1);
      acc = fmaf(w[(dy + kRad) * kDiam + dx + kRad], in[static_cast<size_t>(yy) * n + xx], acc);
    }
  }
  out[static_cast<size_t>(y) * n + x] = acc;
}

__global__ void conv2dArgFilter(const float* __restrict__ in, float* __restrict__ out, Filter f, int n) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= n || y >= n) return;
  float acc = 0.0f;
#pragma unroll
  for (int dy = -kRad; dy <= kRad; ++dy) {
    const float* row = in + static_cast<size_t>(clampi(y + dy, 0, n - 1)) * n;
#pragma unroll
    for (int dx = -kRad; dx <= kRad; ++dx)
      acc = fmaf(f.w[(dy + kRad) * kDiam + dx + kRad], row[clampi(x + dx, 0, n - 1)], acc);
  }
  out[static_cast<size_t>(y) * n + x] = acc;
}

template <int T>
__global__ void conv2dTiled(const float* __restrict__ in, float* __restrict__ out, Filter f, int n) {
  constexpr int P = T + 2 * kRad;
  __shared__ float tile[P][P];
  const int x0 = blockIdx.x * T, y0 = blockIdx.y * T;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nt = blockDim.x * blockDim.y;
  for (int i = tid; i < P * P; i += nt) {
    const int ly = i / P, lx = i - ly * P;
    const int gy = clampi(y0 + ly - kRad, 0, n - 1), gx = clampi(x0 + lx - kRad, 0, n - 1);
    tile[ly][lx] = in[static_cast<size_t>(gy) * n + gx];
  }
  __syncthreads();
  const int lx = threadIdx.x, x = x0 + lx;
  if (x >= n) return;
  for (int ly = threadIdx.y; ly < T; ly += blockDim.y) {
    const int y = y0 + ly;
    if (y >= n) break;
    float acc = 0.0f;
#pragma unroll
    for (int dy = 0; dy < kDiam; ++dy)
#pragma unroll
      for (int dx = 0; dx < kDiam; ++dx) acc = fmaf(f.w[dy * kDiam + dx], tile[ly + dy][lx + dx], acc);
    out[static_cast<size_t>(y) * n + x] = acc;
  }
}

// Dynamic shared memory: (blockDim.y*R + 4) rows x (32 + 4) columns.
template <int R>
__global__ void conv2dRegBlock(const float* __restrict__ in, float* __restrict__ out, Filter f, int n) {
  extern __shared__ float smem[];
  constexpr int P = kRegWidth + 2 * kRad;
  const int rows = blockDim.y * R;  // output rows of this block
  const int x0 = blockIdx.x * kRegWidth, y0 = blockIdx.y * rows;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nt = blockDim.x * blockDim.y;
  const int cells = (rows + 2 * kRad) * P;
  for (int i = tid; i < cells; i += nt) {
    const int ly = i / P, lx = i - ly * P;
    const int gy = clampi(y0 + ly - kRad, 0, n - 1), gx = clampi(x0 + lx - kRad, 0, n - 1);
    smem[i] = in[static_cast<size_t>(gy) * n + gx];
  }
  __syncthreads();
  const int lx = threadIdx.x, x = x0 + lx;
  const int ly0 = threadIdx.y * R;
  if (x >= n || y0 + ly0 >= n) return;
  float acc[R];
#pragma unroll
  for (int i = 0; i < R; ++i) acc[i] = 0.0f;
  // Input row j of the thread's (R+4)-row window contributes filter row (j - i) to output i.
#pragma unroll
  for (int j = 0; j < R + 2 * kRad; ++j) {
    const float* s = smem + (ly0 + j) * P + lx;
    float v[kDiam];
#pragma unroll
    for (int dx = 0; dx < kDiam; ++dx) v[dx] = s[dx];
#pragma unroll
    for (int i = 0; i < R; ++i) {
      const int fr = j - i;
      if (fr >= 0 && fr < kDiam) {
#pragma unroll
        for (int dx = 0; dx < kDiam; ++dx) acc[i] = fmaf(f.w[fr * kDiam + dx], v[dx], acc[i]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < R; ++i) {
    const int y = y0 + ly0 + i;
    if (y < n) out[static_cast<size_t>(y) * n + x] = acc[i];
  }
}

class Conv2dWorkload final : public kern::WorkloadBase {
 public:
  std::string name() const override { return "conv2d"; }
  std::string description() const override {
    return "FP32 2-D convolution, 5x5 non-separable filter, clamp-to-edge borders";
  }
  std::string sizeMeaning() const override { return "image edge N (N x N pixels)"; }
  std::string category() const override { return "image"; }
  std::string technique(const std::string& v) const override {
    if (v == "naive") return "one output per thread, weights and pixels from global memory";
    if (v == "argfilter") return "filter weights passed by value (constant/kernarg memory)";
    if (v == "tiled") return "shared-memory input tile with halo + by-value weights";
    if (v == "regblock") return "shared-memory tile + several outputs per thread (register blocking)";
    return "";
  }
  size_t defaultSize() const override { return 8192; }
  size_t maxSize() const override { return 16384; }
  std::vector<size_t> testSizes() const override { return {1, 2, 3, 7, 31, 33, 100, 257}; }
  size_t quickSize() const override { return 256; }
  size_t testSize() const override { return 1024; }
  size_t deviceBytesRequired(size_t n) const override { return 2 * n * n * sizeof(float) + kTaps * sizeof(float); }

  void setup(size_t size, uint64_t seed, const DeviceInfo& dev) override {
    beginSetup(size, seed, dev);
    Rng rng(seed);
    for (auto& w : filter_.w) w = rng.uniform(-1.0f, 1.0f);
    hIn_.resize(size * size);
    for (auto& v : hIn_) v = rng.uniform(0.0f, 1.0f);
    dIn_.allocate(size * size);
    dOut_.allocate(size * size);
    dW_.allocate(kTaps);
    dW_.upload(filter_.w, kTaps, nullptr);
    uploadInputs(nullptr);
    GPUX_GPU_CHECK(gpuStreamSynchronize(nullptr));
  }
  void release() override {
    dIn_.reset(); dOut_.reset(); dW_.reset();
    hIn_.clear(); hIn_.shrink_to_fit(); hOut_.clear(); hOut_.shrink_to_fit();
  }

  std::vector<LaunchConfig> candidates() const override {
    std::vector<LaunchConfig> v;
    for (const char* var : {"naive", "argfilter"})
      for (int b : {128, 256, 512})
        for (int bx : {16, 32}) v.push_back({var, b, bx});
    v.push_back({"tiled", 64, 8});
    for (int b : {64, 128, 256}) v.push_back({"tiled", b, 16});
    for (int b : {128, 256, 512, 1024}) v.push_back({"tiled", b, 32});
    for (int b : {64, 128, 256, 512})
      for (int r : {2, 4, 8}) v.push_back({"regblock", b, r});
    return v;
  }
  LaunchConfig baseline() const override { return {"naive", 256, 32}; }
  LaunchConfig handTuned() const override { return {"tiled", 256, 32}; }

  ResourceInfo resources(const LaunchConfig& c) const override {
    check(c);
    ResourceInfo r;
    r.threadsPerBlock = c.block;
    const dim3 g = gridFor(c);
    r.gridBlocks = static_cast<size_t>(g.x) * g.y;
    r.dynamicSmemBytes = smemFor(c);
    r.kernel = kernelFor(c);
    return r;
  }

  Traffic algorithmicTraffic() const override {
    const double e = static_cast<double>(size_) * static_cast<double>(size_);
    return {2.0 * kTaps * e, 8.0 * e};
  }
  // Bytes: input reads inflated by the halo footprint of one block (re-read from DRAM when
  // neighbouring blocks are not co-resident in L2) + output writes. Flops are weighted by
  // issue slots: 2 per FMA, 2 per load instruction, 1 per clamp/index operation.
  Traffic modeledTraffic(const LaunchConfig& c) const override {
    const double e = static_cast<double>(size_) * static_cast<double>(size_);
    Traffic t;
    if (c.variant == "naive" || c.variant == "argfilter") {
      const double bx = c.param, by = static_cast<double>(c.block) / c.param;
      t.bytes = 4.0 * e * (bx + 4) * (by + 4) / (bx * by) + 4.0 * e;
      const double loads = c.variant == "naive" ? 2.0 * kTaps : kTaps;
      t.flops = e * (2.0 * kTaps + 2.0 * loads + 2.0 * kTaps);
    } else if (c.variant == "tiled") {
      const double tt = c.param, halo = (tt + 4) * (tt + 4) / (tt * tt);
      t.bytes = 4.0 * e * halo + 4.0 * e;
      t.flops = e * (2.0 * kTaps + 2.0 * kTaps + 8.0 * halo);
    } else {
      const double rows = static_cast<double>(c.block) / kRegWidth * c.param;
      const double halo = (kRegWidth + 4.0) * (rows + 4) / (kRegWidth * rows);
      t.bytes = 4.0 * e * halo + 4.0 * e;
      t.flops = e * (2.0 * kTaps + 2.0 * kDiam * (c.param + 4.0) / c.param + 8.0 * halo);
    }
    return t;
  }

  void run(const LaunchConfig& c, gpuStream_t s) override {
    check(c);
    const dim3 g = gridFor(c);
    const int n = static_cast<int>(size_);
    if (c.variant == "naive") {
      conv2dNaive<<<g, dim3(c.param, c.block / c.param), 0, s>>>(dIn_.get(), dOut_.get(), dW_.get(), n);
    } else if (c.variant == "argfilter") {
      conv2dArgFilter<<<g, dim3(c.param, c.block / c.param), 0, s>>>(dIn_.get(), dOut_.get(), filter_, n);
    } else if (c.variant == "tiled") {
      const dim3 b(c.param, c.block / c.param);
      if (c.param == 8) conv2dTiled<8><<<g, b, 0, s>>>(dIn_.get(), dOut_.get(), filter_, n);
      else if (c.param == 16) conv2dTiled<16><<<g, b, 0, s>>>(dIn_.get(), dOut_.get(), filter_, n);
      else conv2dTiled<32><<<g, b, 0, s>>>(dIn_.get(), dOut_.get(), filter_, n);
    } else {
      const dim3 b(kRegWidth, c.block / kRegWidth);
      const size_t sm = smemFor(c);
      if (c.param == 2) conv2dRegBlock<2><<<g, b, sm, s>>>(dIn_.get(), dOut_.get(), filter_, n);
      else if (c.param == 4) conv2dRegBlock<4><<<g, b, sm, s>>>(dIn_.get(), dOut_.get(), filter_, n);
      else conv2dRegBlock<8><<<g, b, sm, s>>>(dIn_.get(), dOut_.get(), filter_, n);
    }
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
    GPUX_GPU_CHECK(gpuStreamSynchronize(nullptr));
    // Independent double-precision reference. Forward error of a 25-term FP32 dot product
    // (any summation order, with or without FMA): |err| <= 25 u sum|w_i x_i| (first order).
    const int ni = static_cast<int>(n);
    return stencil::validateRows(n, n, hOut_.data(), [&](size_t row, double* ref, double* tol) {
      const int y = static_cast<int>(row);
      for (int x = 0; x < ni; ++x) {
        double acc = 0.0, mag = 0.0;
        for (int dy = -kRad; dy <= kRad; ++dy)
          for (int dx = -kRad; dx <= kRad; ++dx) {
            const double p = static_cast<double>(filter_.w[(dy + kRad) * kDiam + dx + kRad]) *
                             hIn_[static_cast<size_t>(clampi(y + dy, 0, ni - 1)) * n + clampi(x + dx, 0, ni - 1)];
            acc += p;
            mag += std::fabs(p);
          }
        ref[x] = acc;
        tol[x] = kTaps * kern::kUnitRoundoff * mag + 1e-30;
      }
    });
  }

  void uploadInputs(gpuStream_t s) override { dIn_.upload(hIn_.data(), hIn_.size(), s); }
  void downloadOutputs(gpuStream_t s) override {
    hOut_.resize(size_ * size_);
    dOut_.download(hOut_.data(), hOut_.size(), s);
  }
  const void* deviceInput(int i) const override { return i == 0 ? dIn_.get() : (i == 1 ? dW_.get() : nullptr); }
  void* deviceOutput(int i) const override { return i == 0 ? dOut_.get() : nullptr; }

 private:
  void check(const LaunchConfig& c) const {
    const int b = c.block, p = c.param;
    if (b < 32 || b > 1024 || b % 32) unknownVariant(c);
    if (c.variant == "naive" || c.variant == "argfilter") {
      if ((p != 16 && p != 32 && p != 64) || b % p) unknownVariant(c);
    } else if (c.variant == "tiled") {
      if ((p != 8 && p != 16 && p != 32) || b % p || b > p * p) unknownVariant(c);
    } else if (c.variant == "regblock") {
      if (p != 2 && p != 4 && p != 8) unknownVariant(c);
    } else {
      unknownVariant(c);
    }
  }
  dim3 gridFor(const LaunchConfig& c) const {
    const size_t n = size_;
    size_t gx = 1, gy = 1;
    if (c.variant == "naive" || c.variant == "argfilter") {
      gx = kern::ceilDiv(n, static_cast<size_t>(c.param));
      gy = kern::ceilDiv(n, static_cast<size_t>(c.block / c.param));
    } else if (c.variant == "tiled") {
      gx = gy = kern::ceilDiv(n, static_cast<size_t>(c.param));
    } else {
      gx = kern::ceilDiv(n, static_cast<size_t>(kRegWidth));
      gy = kern::ceilDiv(n, static_cast<size_t>(c.block / kRegWidth * c.param));
    }
    return stencil::checkedGrid(gx, gy, 1, dev_, name());
  }
  static size_t smemFor(const LaunchConfig& c) {
    if (c.variant != "regblock") return 0;
    const size_t rows = static_cast<size_t>(c.block / kRegWidth) * c.param + 2 * kRad;
    return rows * (kRegWidth + 2 * kRad) * sizeof(float);
  }
  static const void* kernelFor(const LaunchConfig& c) {
    if (c.variant == "naive") return reinterpret_cast<const void*>(&conv2dNaive);
    if (c.variant == "argfilter") return reinterpret_cast<const void*>(&conv2dArgFilter);
    if (c.variant == "tiled") {
      if (c.param == 8) return reinterpret_cast<const void*>(&conv2dTiled<8>);
      if (c.param == 16) return reinterpret_cast<const void*>(&conv2dTiled<16>);
      return reinterpret_cast<const void*>(&conv2dTiled<32>);
    }
    if (c.param == 2) return reinterpret_cast<const void*>(&conv2dRegBlock<2>);
    if (c.param == 4) return reinterpret_cast<const void*>(&conv2dRegBlock<4>);
    return reinterpret_cast<const void*>(&conv2dRegBlock<8>);
  }

  Filter filter_{};
  std::vector<float> hIn_, hOut_;
  DeviceBuffer<float> dIn_, dOut_, dW_;
};

}  // namespace

std::unique_ptr<Workload> makeConv2dWorkload() { return std::make_unique<Conv2dWorkload>(); }

}  // namespace gpux
