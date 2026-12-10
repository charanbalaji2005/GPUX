// Sobel edge detection: N x N FP32 grayscale image -> gradient magnitude sqrt(gx^2 + gy^2)
// with the 3x3 Sobel operators and clamp-to-edge borders.
//   gx = [-1 0 1; -2 0 2; -1 0 1],  gy = [-1 -2 -1; 0 0 0; 1 2 1]  (rows top to bottom)
//
// Variants (LaunchConfig {variant, block, param}; block = total threads per block)
//   naive : one output per thread, 9 clamped global loads per output.
//           Thread block = param x (block/param); param = block width (16/32).
//   tiled : the (T+2)^2 input tile with a 1-pixel halo is staged in shared memory once and
//           read 9 times per output from there. param = output tile edge T (16/32); thread
//           block = T x (block/T), each thread computes every (block/T)-th row of its column.
//   multi : several outputs per thread. Thread block = 32 x (block/32); each thread walks
//           param consecutive rows of one column keeping a 3x3 window in registers, so it
//           loads only one new 3-pixel row per output (3 loads instead of 9).
//           param = rows per thread R (2/4/8/16).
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
constexpr int kMultiWidth = 32;  // block width of the multi variant

// Shared by all variants so they differ only in memory access, not arithmetic.
__device__ __forceinline__ float sobelMag(float p00, float p01, float p02, float p10, float p12, float p20,
                                          float p21, float p22) {
  const float gx = (p02 + 2.0f * p12 + p22) - (p00 + 2.0f * p10 + p20);
  const float gy = (p20 + 2.0f * p21 + p22) - (p00 + 2.0f * p01 + p02);
  return sqrtf(gx * gx + gy * gy);
}

__global__ void sobelNaive(const float* in, float* out, int n) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= n || y >= n) return;
  const int xl = clampi(x - 1, 0, n - 1), xr = clampi(x + 1, 0, n - 1);
  const size_t ru = static_cast<size_t>(clampi(y - 1, 0, n - 1)) * n;
  const size_t rc = static_cast<size_t>(y) * n;
  const size_t rd = static_cast<size_t>(clampi(y + 1, 0, n - 1)) * n;
  out[rc + x] = sobelMag(in[ru + xl], in[ru + x], in[ru + xr], in[rc + xl], in[rc + xr], in[rd + xl], in[rd + x],
                         in[rd + xr]);
}

template <int T>
__global__ void sobelTiled(const float* __restrict__ in, float* __restrict__ out, int n) {
  constexpr int P = T + 2;
  __shared__ float tile[P][P];
  const int x0 = blockIdx.x * T, y0 = blockIdx.y * T;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nt = blockDim.x * blockDim.y;
  for (int i = tid; i < P * P; i += nt) {
    const int ly = i / P, lx = i - ly * P;
    tile[ly][lx] = in[static_cast<size_t>(clampi(y0 + ly - 1, 0, n - 1)) * n + clampi(x0 + lx - 1, 0, n - 1)];
  }
  __syncthreads();
  const int lx = threadIdx.x, x = x0 + lx;
  if (x >= n) return;
  for (int ly = threadIdx.y; ly < T; ly += blockDim.y) {
    const int y = y0 + ly;
    if (y >= n) break;
    out[static_cast<size_t>(y) * n + x] =
        sobelMag(tile[ly][lx], tile[ly][lx + 1], tile[ly][lx + 2], tile[ly + 1][lx], tile[ly + 1][lx + 2],
                 tile[ly + 2][lx], tile[ly + 2][lx + 1], tile[ly + 2][lx + 2]);
  }
}

template <int R>
__global__ void sobelMulti(const float* __restrict__ in, float* __restrict__ out, int n) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y0 = (blockIdx.y * blockDim.y + threadIdx.y) * R;
  if (x >= n || y0 >= n) return;
  const int xl = clampi(x - 1, 0, n - 1), xr = clampi(x + 1, 0, n - 1);
  const float* r = in + static_cast<size_t>(clampi(y0 - 1, 0, n - 1)) * n;
  float a0 = r[xl], a1 = r[x], a2 = r[xr];  // row y-1
  r = in + static_cast<size_t>(y0) * n;
  float b0 = r[xl], b1 = r[x], b2 = r[xr];  // row y
#pragma unroll
  for (int i = 0; i < R; ++i) {
    const int y = y0 + i;
    if (y >= n) break;
    r = in + static_cast<size_t>(clampi(y + 1, 0, n - 1)) * n;
    const float c0 = r[xl], c1 = r[x], c2 = r[xr];  // row y+1
    out[static_cast<size_t>(y) * n + x] = sobelMag(a0, a1, a2, b0, b2, c0, c1, c2);
    a0 = b0; a1 = b1; a2 = b2;
    b0 = c0; b1 = c1; b2 = c2;
  }
}

class SobelWorkload final : public kern::WorkloadBase {
 public:
  std::string name() const override { return "sobel"; }
  std::string description() const override {
    return "FP32 Sobel gradient magnitude (3x3 operators, clamp-to-edge borders)";
  }
  std::string sizeMeaning() const override { return "image edge N (N x N pixels)"; }
  std::string category() const override { return "image"; }
  std::string technique(const std::string& v) const override {
    if (v == "naive") return "one output per thread, 9 global loads";
    if (v == "tiled") return "shared-memory input tile with halo";
    if (v == "multi") return "several rows per thread, sliding 3x3 register window";
    return "";
  }
  size_t defaultSize() const override { return 8192; }
  size_t maxSize() const override { return 16384; }
  std::vector<size_t> testSizes() const override { return {1, 2, 3, 7, 31, 33, 100, 257}; }
  size_t quickSize() const override { return 256; }
  size_t testSize() const override { return 2048; }
  size_t deviceBytesRequired(size_t n) const override { return 2 * n * n * sizeof(float); }

  void setup(size_t size, uint64_t seed, const DeviceInfo& dev) override {
    beginSetup(size, seed, dev);
    Rng rng(seed);
    hIn_.resize(size * size);
    for (auto& v : hIn_) v = rng.uniform(0.0f, 1.0f);
    dIn_.allocate(size * size);
    dOut_.allocate(size * size);
    uploadInputs(nullptr);
    GPUX_GPU_CHECK(gpuStreamSynchronize(nullptr));
  }
  void release() override {
    dIn_.reset(); dOut_.reset();
    hIn_.clear(); hIn_.shrink_to_fit(); hOut_.clear(); hOut_.shrink_to_fit();
  }

  std::vector<LaunchConfig> candidates() const override {
    std::vector<LaunchConfig> v;
    for (int b : {128, 256, 512})
      for (int bx : {16, 32}) v.push_back({"naive", b, bx});
    for (int b : {64, 128, 256}) v.push_back({"tiled", b, 16});
    for (int b : {128, 256, 512, 1024}) v.push_back({"tiled", b, 32});
    for (int b : {64, 128, 256, 512})
      for (int r : {2, 4, 8, 16}) v.push_back({"multi", b, r});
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
    r.kernel = kernelFor(c);
    return r;
  }

  // 2 x (5 add/sub + 2 mul) for gx, gy, then 2 mul + 1 add + sqrt.
  static constexpr double kFlopsPerPixel = 18.0;
  Traffic algorithmicTraffic() const override {
    const double e = static_cast<double>(size_) * static_cast<double>(size_);
    return {kFlopsPerPixel * e, 8.0 * e};
  }
  // Bytes: input re-read factor from the block halo footprint + output. Flops are issue-slot
  // weighted: 2 per load instruction, 1 per clamp/index operation.
  Traffic modeledTraffic(const LaunchConfig& c) const override {
    const double e = static_cast<double>(size_) * static_cast<double>(size_);
    Traffic t;
    if (c.variant == "naive") {
      const double bx = c.param, by = static_cast<double>(c.block) / c.param;
      t.bytes = 4.0 * e * (bx + 2) * (by + 2) / (bx * by) + 4.0 * e;
      t.flops = e * (kFlopsPerPixel + 2.0 * 8 + 10.0);
    } else if (c.variant == "tiled") {
      const double tt = c.param, halo = (tt + 2) * (tt + 2) / (tt * tt);
      t.bytes = 4.0 * e * halo + 4.0 * e;
      t.flops = e * (kFlopsPerPixel + 2.0 * 8 + 8.0 * halo);
    } else {
      const double r = c.param;
      t.bytes = 4.0 * e * (kMultiWidth + 2.0) * (r + 2) / (kMultiWidth * r) + 4.0 * e;
      t.flops = e * (kFlopsPerPixel + 2.0 * 3 * (r + 2) / r + 4.0);
    }
    return t;
  }

  void run(const LaunchConfig& c, gpuStream_t s) override {
    check(c);
    const dim3 g = gridFor(c);
    const int n = static_cast<int>(size_);
    if (c.variant == "naive") {
      sobelNaive<<<g, dim3(c.param, c.block / c.param), 0, s>>>(dIn_.get(), dOut_.get(), n);
    } else if (c.variant == "tiled") {
      const dim3 b(c.param, c.block / c.param);
      if (c.param == 16) sobelTiled<16><<<g, b, 0, s>>>(dIn_.get(), dOut_.get(), n);
      else sobelTiled<32><<<g, b, 0, s>>>(dIn_.get(), dOut_.get(), n);
    } else {
      const dim3 b(kMultiWidth, c.block / kMultiWidth);
      if (c.param == 2) sobelMulti<2><<<g, b, 0, s>>>(dIn_.get(), dOut_.get(), n);
      else if (c.param == 4) sobelMulti<4><<<g, b, 0, s>>>(dIn_.get(), dOut_.get(), n);
      else if (c.param == 8) sobelMulti<8><<<g, b, 0, s>>>(dIn_.get(), dOut_.get(), n);
      else sobelMulti<16><<<g, b, 0, s>>>(dIn_.get(), dOut_.get(), n);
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
    // Double-precision reference. gx and gy are 6-term FP32 sums with exact weights (+-1, +-2):
    // |err(g)| <= 5 u S_g with S_g = sum|w_i p_i| (any order). The magnitude inherits at most
    // err(gx) + err(gy), plus ~3 u |mag| for the squares, the sum and the IEEE sqrt.
    const int ni = static_cast<int>(n);
    const double u = kern::kUnitRoundoff;
    return stencil::validateRows(n, n, hOut_.data(), [&](size_t row, double* ref, double* tol) {
      const int y = static_cast<int>(row);
      const float* ru = hIn_.data() + static_cast<size_t>(clampi(y - 1, 0, ni - 1)) * n;
      const float* rc = hIn_.data() + static_cast<size_t>(y) * n;
      const float* rd = hIn_.data() + static_cast<size_t>(clampi(y + 1, 0, ni - 1)) * n;
      for (int x = 0; x < ni; ++x) {
        const int xl = clampi(x - 1, 0, ni - 1), xr = clampi(x + 1, 0, ni - 1);
        const double p00 = ru[xl], p01 = ru[x], p02 = ru[xr], p10 = rc[xl], p12 = rc[xr];
        const double p20 = rd[xl], p21 = rd[x], p22 = rd[xr];
        const double gx = (p02 + 2 * p12 + p22) - (p00 + 2 * p10 + p20);
        const double gy = (p20 + 2 * p21 + p22) - (p00 + 2 * p01 + p02);
        const double sx = std::fabs(p02) + 2 * std::fabs(p12) + std::fabs(p22) + std::fabs(p00) +
                          2 * std::fabs(p10) + std::fabs(p20);
        const double sy = std::fabs(p20) + 2 * std::fabs(p21) + std::fabs(p22) + std::fabs(p00) +
                          2 * std::fabs(p01) + std::fabs(p02);
        const double mag = std::sqrt(gx * gx + gy * gy);
        ref[x] = mag;
        tol[x] = 5.0 * u * (sx + sy) + 3.0 * u * mag + 1e-30;
      }
    });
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
    const int b = c.block, p = c.param;
    if (b < 32 || b > 1024 || b % 32) unknownVariant(c);
    if (c.variant == "naive") {
      if ((p != 16 && p != 32 && p != 64) || b % p) unknownVariant(c);
    } else if (c.variant == "tiled") {
      if ((p != 16 && p != 32) || b % p || b > p * p) unknownVariant(c);
    } else if (c.variant == "multi") {
      if (p != 2 && p != 4 && p != 8 && p != 16) unknownVariant(c);
    } else {
      unknownVariant(c);
    }
  }
  dim3 gridFor(const LaunchConfig& c) const {
    const size_t n = size_;
    size_t gx = 1, gy = 1;
    if (c.variant == "naive") {
      gx = kern::ceilDiv(n, static_cast<size_t>(c.param));
      gy = kern::ceilDiv(n, static_cast<size_t>(c.block / c.param));
    } else if (c.variant == "tiled") {
      gx = gy = kern::ceilDiv(n, static_cast<size_t>(c.param));
    } else {
      gx = kern::ceilDiv(n, static_cast<size_t>(kMultiWidth));
      gy = kern::ceilDiv(n, static_cast<size_t>(c.block / kMultiWidth * c.param));
    }
    return stencil::checkedGrid(gx, gy, 1, dev_, name());
  }
  static const void* kernelFor(const LaunchConfig& c) {
    if (c.variant == "naive") return reinterpret_cast<const void*>(&sobelNaive);
    if (c.variant == "tiled")
      return c.param == 16 ? reinterpret_cast<const void*>(&sobelTiled<16>) : reinterpret_cast<const void*>(&sobelTiled<32>);
    if (c.param == 2) return reinterpret_cast<const void*>(&sobelMulti<2>);
    if (c.param == 4) return reinterpret_cast<const void*>(&sobelMulti<4>);
    if (c.param == 8) return reinterpret_cast<const void*>(&sobelMulti<8>);
    return reinterpret_cast<const void*>(&sobelMulti<16>);
  }

  std::vector<float> hIn_, hOut_;
  DeviceBuffer<float> dIn_, dOut_;
};

}  // namespace

std::unique_ptr<Workload> makeSobelWorkload() { return std::make_unique<SobelWorkload>(); }

}  // namespace gpux
