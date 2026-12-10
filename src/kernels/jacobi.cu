// Jacobi iteration for the 2-D Laplace equation on an N x N grid with Dirichlet boundary
// values. The outermost ring of cells holds the fixed boundary values; every interior cell
// is replaced by the average of its 4 neighbours. One run() = kSweeps (= 8) sweeps.
// Inputs (seeded): boundary values and the initial interior guess, both uniform in [0, 1).
// run() always starts from the immutable initial grid: the first launch reads dInit_, then
// launches ping-pong between dTmp_ and dOut_, arranged so that the last one writes dOut_.
// Every launch writes every cell (boundary cells are copied), so no buffer needs priming.
//
// Variants (LaunchConfig {variant, block, param}; block = total threads per block)
//   naive    : one sweep per launch, one cell per thread, 5 global loads per cell.
//              Thread block = param x (block/param); param = block width (16/32).
//   tiled    : one sweep per launch; the (bx+2) x (by+2) tile with halo is staged in shared
//              memory. Thread block = param x (block/param); param = tile width bx (16/32/64).
//   regy     : one sweep per launch, register blocking along y: thread block = 32 x (block/32),
//              each thread walks param consecutive rows of one column keeping the north /
//              centre / south values in registers (3 loads per cell instead of 5).
//              param = rows per thread R (2/4/8/16).
//   temporal : temporal blocking, two sweeps per launch (kSweeps/2 launches): a (T+4)^2 tile
//              (halo of 2) is loaded once, the first sweep is computed on the (T+2)^2 region
//              in shared memory and the second on the T^2 output tile, halving DRAM traffic.
//              1-D thread block of `block` threads; param = output tile edge T (16/32/64).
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

constexpr int kSweeps = 8;  // Jacobi sweeps per run() (must be even for the temporal variant)
constexpr int kRegWidth = 32;

__device__ __forceinline__ float jacobiAvg(float w, float e, float s, float nn) { return 0.25f * ((w + e) + (s + nn)); }

__global__ void jacobiNaive(const float* src, float* dst, int n) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= n || y >= n) return;
  const size_t i = static_cast<size_t>(y) * n + x;
  if (x == 0 || y == 0 || x == n - 1 || y == n - 1) dst[i] = src[i];
  else dst[i] = jacobiAvg(src[i - 1], src[i + 1], src[i - n], src[i + n]);
}

// Dynamic shared memory: (blockDim.y + 2) x (blockDim.x + 2) floats.
__global__ void jacobiTiled(const float* __restrict__ src, float* __restrict__ dst, int n) {
  extern __shared__ float sm[];
  const int bx = blockDim.x, by = blockDim.y, P = bx + 2;
  const int x0 = blockIdx.x * bx, y0 = blockIdx.y * by;
  const int tid = threadIdx.y * bx + threadIdx.x, nt = bx * by;
  for (int i = tid; i < (by + 2) * P; i += nt) {
    const int ly = i / P, lx = i - ly * P;
    const int gx = x0 + lx - 1, gy = y0 + ly - 1;
    sm[i] = (gx >= 0 && gx < n && gy >= 0 && gy < n) ? src[static_cast<size_t>(gy) * n + gx] : 0.0f;
  }
  __syncthreads();
  const int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
  if (x >= n || y >= n) return;
  const int c = (threadIdx.y + 1) * P + threadIdx.x + 1;
  const size_t i = static_cast<size_t>(y) * n + x;
  if (x == 0 || y == 0 || x == n - 1 || y == n - 1) dst[i] = sm[c];
  else dst[i] = jacobiAvg(sm[c - 1], sm[c + 1], sm[c - P], sm[c + P]);
}

template <int R>
__global__ void jacobiRegY(const float* __restrict__ src, float* __restrict__ dst, int n) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y0 = (blockIdx.y * blockDim.y + threadIdx.y) * R;
  if (x >= n || y0 >= n) return;
  const bool edgeX = x == 0 || x == n - 1;
  float north = y0 > 0 ? src[static_cast<size_t>(y0 - 1) * n + x] : 0.0f;
  float centre = src[static_cast<size_t>(y0) * n + x];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int y = y0 + r;
    if (y >= n) break;
    const size_t i = static_cast<size_t>(y) * n + x;
    const float south = y + 1 < n ? src[i + n] : 0.0f;
    if (edgeX || y == 0 || y == n - 1) dst[i] = centre;
    else dst[i] = jacobiAvg(src[i - 1], src[i + 1], north, south);
    north = centre;
    centre = south;
  }
}

template <int T>
__global__ void jacobiTemporal(const float* __restrict__ src, float* __restrict__ dst, int n) {
  constexpr int P0 = T + 4, P1 = T + 2;
  __shared__ float s0[P0 * P0];  // src region, origin (x0-2, y0-2)
  __shared__ float s1[P1 * P1];  // after sweep 1, origin (x0-1, y0-1)
  const int x0 = blockIdx.x * T, y0 = blockIdx.y * T;
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int i = tid; i < P0 * P0; i += nt) {
    const int ly = i / P0, lx = i - ly * P0;
    const int gx = x0 + lx - 2, gy = y0 + ly - 2;
    s0[i] = (gx >= 0 && gx < n && gy >= 0 && gy < n) ? src[static_cast<size_t>(gy) * n + gx] : 0.0f;
  }
  __syncthreads();
  // Sweep 1 on the (T+2)^2 region. Cells outside the grid are never read by in-grid cells
  // of sweep 2 (only interior cells read neighbours, and those are inside the grid).
  for (int i = tid; i < P1 * P1; i += nt) {
    const int ly = i / P1, lx = i - ly * P1;
    const int gx = x0 + lx - 1, gy = y0 + ly - 1;
    const int c = (ly + 1) * P0 + lx + 1;
    float v = 0.0f;
    if (gx >= 0 && gx < n && gy >= 0 && gy < n) {
      if (gx == 0 || gy == 0 || gx == n - 1 || gy == n - 1) v = s0[c];
      else v = jacobiAvg(s0[c - 1], s0[c + 1], s0[c - P0], s0[c + P0]);
    }
    s1[i] = v;
  }
  __syncthreads();
  for (int i = tid; i < T * T; i += nt) {
    const int ly = i / T, lx = i - ly * T;
    const int gx = x0 + lx, gy = y0 + ly;
    if (gx >= n || gy >= n) continue;
    const int c = (ly + 1) * P1 + lx + 1;
    const size_t o = static_cast<size_t>(gy) * n + gx;
    if (gx == 0 || gy == 0 || gx == n - 1 || gy == n - 1) dst[o] = s1[c];
    else dst[o] = jacobiAvg(s1[c - 1], s1[c + 1], s1[c - P1], s1[c + P1]);
  }
}

class JacobiWorkload final : public kern::WorkloadBase {
 public:
  std::string name() const override { return "jacobi"; }
  std::string description() const override {
    return "2-D Laplace Jacobi solver, Dirichlet boundary, " + std::to_string(kSweeps) + " sweeps per run (FP32)";
  }
  std::string sizeMeaning() const override { return "grid edge N (N x N cells incl. boundary)"; }
  std::string category() const override { return "stencil"; }
  std::string technique(const std::string& v) const override {
    if (v == "naive") return "one sweep per launch, 5 global loads per cell";
    if (v == "tiled") return "shared-memory tile with halo";
    if (v == "regy") return "register blocking along y (rows reuse north/centre/south)";
    if (v == "temporal") return "temporal blocking: 2 sweeps per launch, halo of 2 in shared memory";
    return "";
  }
  size_t defaultSize() const override { return 4096; }
  size_t maxSize() const override { return 16384; }
  std::vector<size_t> testSizes() const override { return {1, 2, 3, 7, 31, 33, 100, 257}; }
  size_t quickSize() const override { return 256; }
  size_t testSize() const override { return 1024; }
  size_t deviceBytesRequired(size_t n) const override { return 3 * n * n * sizeof(float); }

  void setup(size_t size, uint64_t seed, const DeviceInfo& dev) override {
    beginSetup(size, seed, dev);
    Rng rng(seed);
    hInit_.resize(size * size);
    for (auto& v : hInit_) v = rng.uniform(0.0f, 1.0f);
    dInit_.allocate(size * size);
    dTmp_.allocate(size * size);
    dOut_.allocate(size * size);
    uploadInputs(nullptr);
    GPUX_GPU_CHECK(gpuStreamSynchronize(nullptr));
  }
  void release() override {
    dInit_.reset(); dTmp_.reset(); dOut_.reset();
    hInit_.clear(); hInit_.shrink_to_fit(); hOut_.clear(); hOut_.shrink_to_fit();
  }

  std::vector<LaunchConfig> candidates() const override {
    std::vector<LaunchConfig> v;
    for (int b : {128, 256, 512})
      for (int bx : {16, 32}) v.push_back({"naive", b, bx});
    for (int b : {128, 256, 512})
      for (int bx : {16, 32, 64}) v.push_back({"tiled", b, bx});
    for (int b : {64, 128, 256})
      for (int r : {2, 4, 8, 16}) v.push_back({"regy", b, r});
    for (int b : {128, 256}) v.push_back({"temporal", b, 16});
    for (int b : {128, 256, 512}) v.push_back({"temporal", b, 32});
    for (int b : {256, 512, 1024}) v.push_back({"temporal", b, 64});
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
    r.launches = launchesFor(c);
    return r;
  }

  Traffic algorithmicTraffic() const override {
    const double e = static_cast<double>(size_) * static_cast<double>(size_);
    return {4.0 * kSweeps * e, 8.0 * kSweeps * e};
  }
  // Per launch: input bytes inflated by the halo footprint of one block + output bytes.
  // Flops are issue-slot weighted: 4 per cell for the update, 2 per load instruction, plus
  // index/boundary logic; temporal blocking pays for the redundant halo sweep.
  Traffic modeledTraffic(const LaunchConfig& c) const override {
    const double e = static_cast<double>(size_) * static_cast<double>(size_);
    Traffic t;
    if (c.variant == "naive") {
      const double bx = c.param, by = static_cast<double>(c.block) / c.param;
      t.bytes = kSweeps * (4.0 * e * (bx + 2) * (by + 2) / (bx * by) + 4.0 * e);
      t.flops = kSweeps * e * (4.0 + 2.0 * 5 + 8.0);
    } else if (c.variant == "tiled") {
      const double bx = c.param, by = static_cast<double>(c.block) / c.param;
      const double halo = (bx + 2) * (by + 2) / (bx * by);
      t.bytes = kSweeps * (4.0 * e * halo + 4.0 * e);
      t.flops = kSweeps * e * (4.0 + 2.0 * 4 + 10.0 * halo);
    } else if (c.variant == "regy") {
      const double rows = static_cast<double>(c.block) / kRegWidth * c.param;
      t.bytes = kSweeps * (4.0 * e * (rows + 2) / rows + 4.0 * e);
      t.flops = kSweeps * e * (4.0 + 2.0 * 3 + 6.0);
    } else {
      const double tt = c.param;
      const double halo0 = (tt + 4) * (tt + 4) / (tt * tt), halo1 = (tt + 2) * (tt + 2) / (tt * tt);
      t.bytes = (kSweeps / 2) * (4.0 * e * halo0 + 4.0 * e);
      t.flops = (kSweeps / 2) * e * ((4.0 + 2.0 * 4 + 6.0) * (1.0 + halo1) + 8.0 * halo0);
    }
    return t;
  }

  void run(const LaunchConfig& c, gpuStream_t s) override {
    check(c);
    const dim3 g = gridFor(c);
    const int n = static_cast<int>(size_);
    const int launches = launchesFor(c);
    const size_t sm = smemFor(c);
    const float* src = dInit_.get();
    for (int l = 0; l < launches; ++l) {
      float* dst = stencil::pingPongDst(l, launches, dOut_.get(), dTmp_.get());
      if (c.variant == "naive") {
        jacobiNaive<<<g, dim3(c.param, c.block / c.param), 0, s>>>(src, dst, n);
      } else if (c.variant == "tiled") {
        jacobiTiled<<<g, dim3(c.param, c.block / c.param), sm, s>>>(src, dst, n);
      } else if (c.variant == "regy") {
        const dim3 b(kRegWidth, c.block / kRegWidth);
        if (c.param == 2) jacobiRegY<2><<<g, b, 0, s>>>(src, dst, n);
        else if (c.param == 4) jacobiRegY<4><<<g, b, 0, s>>>(src, dst, n);
        else if (c.param == 8) jacobiRegY<8><<<g, b, 0, s>>>(src, dst, n);
        else jacobiRegY<16><<<g, b, 0, s>>>(src, dst, n);
      } else {
        if (c.param == 16) jacobiTemporal<16><<<g, c.block, 0, s>>>(src, dst, n);
        else if (c.param == 32) jacobiTemporal<32><<<g, c.block, 0, s>>>(src, dst, n);
        else jacobiTemporal<64><<<g, c.block, 0, s>>>(src, dst, n);
      }
      GPUX_CHECK_LAUNCH();
      src = dst;
    }
    last_ = c;
    ran_ = true;
  }
  void poisonOutputs(gpuStream_t s) override {
    dOut_.fillBytes(0xFF, s);
    dTmp_.fillBytes(0xFF, s);
  }

  Validation validate() override {
    requireRun();
    const size_t n = size_;
    hOut_.resize(n * n);
    dOut_.download(hOut_.data(), n * n, nullptr);
    GPUX_GPU_CHECK(gpuStreamSynchronize(nullptr));
    // Independent double-precision reference, computed in row strips of `chunk` rows plus a
    // halo of kSweeps rows (each sweep invalidates one row at a strip's artificial edge, so
    // after kSweeps sweeps the strip's centre rows are exact). Memory stays O(chunk * N).
    // Tolerance: one FP32 update 0.25*((w+e)+(s+n)) has error <= 3u * max|value|, and the
    // Jacobi map is non-expansive in the max norm (a convex average), so after K sweeps the
    // error is <= K * 3u * M with M = max|initial value| (the maximum principle bounds all
    // iterates by M). We use 4u per sweep to cover second-order terms.
    double m = 0.0;
    for (float v : hInit_) m = std::max(m, static_cast<double>(std::fabs(v)));
    const double tol = kSweeps * 4.0 * kern::kUnitRoundoff * m + 1e-30;
    const int ni = static_cast<int>(n);
    const int chunk = 64;
    kern::ErrorTracker tr;
    std::vector<double> a, b;
    for (int r0 = 0; r0 < ni; r0 += chunk) {
      const int r1 = std::min(ni, r0 + chunk);
      const int lo = std::max(0, r0 - kSweeps), hi = std::min(ni, r1 + kSweeps);
      const int rows = hi - lo;
      a.assign(static_cast<size_t>(rows) * n, 0.0);
      b.assign(static_cast<size_t>(rows) * n, 0.0);
      for (size_t i = 0; i < a.size(); ++i) a[i] = hInit_[static_cast<size_t>(lo) * n + i];
      const bool par = static_cast<size_t>(rows) * n >= stencil::kParallelWork;
      for (int sweep = 0; sweep < kSweeps; ++sweep) {
        GPUX_OMP_FOR_IF(par)
        for (int ly = 0; ly < rows; ++ly) {
          const int y = lo + ly;
          const double* ac = a.data() + static_cast<size_t>(ly) * n;
          double* bc = b.data() + static_cast<size_t>(ly) * n;
          const bool stripEdge = ly == 0 || ly == rows - 1;  // neighbour row not in strip
          for (int x = 0; x < ni; ++x) {
            if (x == 0 || y == 0 || x == ni - 1 || y == ni - 1 || stripEdge) bc[x] = ac[x];
            else bc[x] = 0.25 * (ac[x - 1] + ac[x + 1] + ac[x - ni] + ac[x + ni]);
          }
        }
        std::swap(a, b);
      }
      for (int y = r0; y < r1; ++y)
        for (int x = 0; x < ni; ++x) {
          const size_t gi = static_cast<size_t>(y) * n + x;
          tr.check(gi, hOut_[gi], a[static_cast<size_t>(y - lo) * n + x], tol);
        }
    }
    return tr.finish();
  }

  void uploadInputs(gpuStream_t s) override { dInit_.upload(hInit_.data(), hInit_.size(), s); }
  void downloadOutputs(gpuStream_t s) override {
    hOut_.resize(size_ * size_);
    dOut_.download(hOut_.data(), hOut_.size(), s);
  }
  const void* deviceInput(int i) const override { return i == 0 ? dInit_.get() : nullptr; }
  void* deviceOutput(int i) const override { return i == 0 ? dOut_.get() : nullptr; }

 private:
  void check(const LaunchConfig& c) const {
    const int b = c.block, p = c.param;
    if (b < 32 || b > 1024 || b % 32) unknownVariant(c);
    if (c.variant == "naive") {
      if ((p != 16 && p != 32 && p != 64) || b % p) unknownVariant(c);
    } else if (c.variant == "tiled") {
      if ((p != 16 && p != 32 && p != 64) || b % p) unknownVariant(c);
    } else if (c.variant == "regy") {
      if (p != 2 && p != 4 && p != 8 && p != 16) unknownVariant(c);
    } else if (c.variant == "temporal") {
      if ((p != 16 && p != 32 && p != 64) || b > (p + 2) * (p + 2)) unknownVariant(c);
    } else {
      unknownVariant(c);
    }
  }
  static int launchesFor(const LaunchConfig& c) { return c.variant == "temporal" ? kSweeps / 2 : kSweeps; }
  dim3 gridFor(const LaunchConfig& c) const {
    const size_t n = size_;
    size_t gx = 1, gy = 1;
    if (c.variant == "naive" || c.variant == "tiled") {
      gx = kern::ceilDiv(n, static_cast<size_t>(c.param));
      gy = kern::ceilDiv(n, static_cast<size_t>(c.block / c.param));
    } else if (c.variant == "regy") {
      gx = kern::ceilDiv(n, static_cast<size_t>(kRegWidth));
      gy = kern::ceilDiv(n, static_cast<size_t>(c.block / kRegWidth * c.param));
    } else {
      gx = gy = kern::ceilDiv(n, static_cast<size_t>(c.param));
    }
    return stencil::checkedGrid(gx, gy, 1, dev_, name());
  }
  static size_t smemFor(const LaunchConfig& c) {
    if (c.variant != "tiled") return 0;
    return static_cast<size_t>(c.param + 2) * static_cast<size_t>(c.block / c.param + 2) * sizeof(float);
  }
  static const void* kernelFor(const LaunchConfig& c) {
    if (c.variant == "naive") return reinterpret_cast<const void*>(&jacobiNaive);
    if (c.variant == "tiled") return reinterpret_cast<const void*>(&jacobiTiled);
    if (c.variant == "regy") {
      if (c.param == 2) return reinterpret_cast<const void*>(&jacobiRegY<2>);
      if (c.param == 4) return reinterpret_cast<const void*>(&jacobiRegY<4>);
      if (c.param == 8) return reinterpret_cast<const void*>(&jacobiRegY<8>);
      return reinterpret_cast<const void*>(&jacobiRegY<16>);
    }
    if (c.param == 16) return reinterpret_cast<const void*>(&jacobiTemporal<16>);
    if (c.param == 32) return reinterpret_cast<const void*>(&jacobiTemporal<32>);
    return reinterpret_cast<const void*>(&jacobiTemporal<64>);
  }

  std::vector<float> hInit_, hOut_;
  DeviceBuffer<float> dInit_, dTmp_, dOut_;
};

}  // namespace

std::unique_ptr<Workload> makeJacobiWorkload() { return std::make_unique<JacobiWorkload>(); }

}  // namespace gpux
