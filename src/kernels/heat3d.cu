// Explicit 3-D heat equation, 7-point stencil, on an N^3 grid (x fastest, then y, then z):
//   u'(c) = u(c) + alpha * (sum of the 6 face neighbours - 6 u(c)),  alpha = 1/8 (stable: <= 1/6)
// The 6 boundary faces hold fixed (Dirichlet) values. One run() = kSteps (= 4) time steps.
// Inputs (seeded): the whole initial field, uniform in [0, 1) (the boundary faces keep theirs).
// run() always starts from the immutable initial field: the first launch reads dInit_, then
// launches ping-pong between dTmp_ and dOut_, arranged so that the last one writes dOut_.
// Every launch writes every cell (boundary cells are copied).
//
// Variants (LaunchConfig {variant, block, param}; block = total threads per block)
//   naive     : one cell per thread, 3-D thread blocks of 32 x (block/(32*param)) x param,
//               7 global loads per cell. param = block depth bz (1/2/4).
//   smem2d    : one z-slice per block: the (bx+2) x (by+2) x-y tile of that slice is staged
//               in shared memory, z-1/z+1 come from global memory (3 loads per cell).
//               Thread block = param x (block/param); param = tile width bx (16/32/64).
//   stream25d : 2.5-D blocking. Thread block = 32 x (block/32) tiles x-y and marches along z
//               through param consecutive planes, keeping z-1 / z / z+1 of its column in
//               registers and the current plane (+ halo ring) in shared memory: one new
//               global load per cell plus the tile's halo ring. param = planes per block (8..64).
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

constexpr int kSteps = 4;        // time steps per run()
constexpr float kAlpha = 0.125f;  // diffusion number alpha = k dt / dx^2
constexpr int kNaiveWidth = 32;
constexpr int kStreamWidth = 32;

// Shared by all variants so they differ only in memory access, not arithmetic.
__device__ __forceinline__ float heatUpdate(float c, float xm, float xp, float ym, float yp, float zm, float zp) {
  const float s = ((xm + xp) + (ym + yp)) + (zm + zp);
  return fmaf(kAlpha, s - 6.0f * c, c);
}

__device__ __forceinline__ bool onFace(int x, int y, int z, int n) {
  return x == 0 || y == 0 || z == 0 || x == n - 1 || y == n - 1 || z == n - 1;
}

__global__ void heatNaive(const float* src, float* dst, int n) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int z = blockIdx.z * blockDim.z + threadIdx.z;
  if (x >= n || y >= n || z >= n) return;
  const size_t nn = static_cast<size_t>(n) * n;
  const size_t i = static_cast<size_t>(z) * nn + static_cast<size_t>(y) * n + x;
  if (onFace(x, y, z, n)) dst[i] = src[i];
  else dst[i] = heatUpdate(src[i], src[i - 1], src[i + 1], src[i - n], src[i + n], src[i - nn], src[i + nn]);
}

// Dynamic shared memory: (blockDim.y + 2) x (blockDim.x + 2) floats.
__global__ void heatSmem2d(const float* __restrict__ src, float* __restrict__ dst, int n) {
  extern __shared__ float sm[];
  const int bx = blockDim.x, by = blockDim.y, P = bx + 2;
  const int x0 = blockIdx.x * bx, y0 = blockIdx.y * by, z = blockIdx.z;
  const size_t nn = static_cast<size_t>(n) * n;
  const float* plane = src + static_cast<size_t>(z) * nn;
  const int tid = threadIdx.y * bx + threadIdx.x, nt = bx * by;
  for (int i = tid; i < (by + 2) * P; i += nt) {
    const int ly = i / P, lx = i - ly * P;
    const int gx = x0 + lx - 1, gy = y0 + ly - 1;
    sm[i] = (gx >= 0 && gx < n && gy >= 0 && gy < n) ? plane[static_cast<size_t>(gy) * n + gx] : 0.0f;
  }
  __syncthreads();
  const int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
  if (x >= n || y >= n) return;
  const int c = (threadIdx.y + 1) * P + threadIdx.x + 1;
  const size_t i = static_cast<size_t>(z) * nn + static_cast<size_t>(y) * n + x;
  if (onFace(x, y, z, n)) dst[i] = sm[c];
  else dst[i] = heatUpdate(sm[c], sm[c - 1], sm[c + 1], sm[c - P], sm[c + P], src[i - nn], src[i + nn]);
}

// Dynamic shared memory: (blockDim.y + 2) x (kStreamWidth + 2) floats (one plane + halo ring).
__global__ void heatStream25d(const float* __restrict__ src, float* __restrict__ dst, int n, int zPerBlock) {
  extern __shared__ float sm[];
  constexpr int P = kStreamWidth + 2;
  const int by = blockDim.y;
  const int x0 = blockIdx.x * kStreamWidth, y0 = blockIdx.y * by;
  const int x = x0 + threadIdx.x, y = y0 + threadIdx.y;
  const bool inside = x < n && y < n;
  const int z0 = blockIdx.z * zPerBlock, z1 = min(n, z0 + zPerBlock);
  const size_t nn = static_cast<size_t>(n) * n;
  const size_t col = static_cast<size_t>(y) * n + x;
  const int c = (threadIdx.y + 1) * P + threadIdx.x + 1;
  const int tid = threadIdx.y * kStreamWidth + threadIdx.x, nt = kStreamWidth * by;
  const int ring = 2 * P + 2 * by;  // top + bottom rows, left + right columns

  float below = (inside && z0 > 0) ? src[static_cast<size_t>(z0 - 1) * nn + col] : 0.0f;
  float cur = inside ? src[static_cast<size_t>(z0) * nn + col] : 0.0f;
  for (int z = z0; z < z1; ++z) {
    const float above = (inside && z + 1 < n) ? src[static_cast<size_t>(z + 1) * nn + col] : 0.0f;
    __syncthreads();  // everyone is done reading the previous plane
    sm[c] = cur;
    const float* plane = src + static_cast<size_t>(z) * nn;
    for (int r = tid; r < ring; r += nt) {
      int lx, ly;
      if (r < P) { lx = r; ly = 0; }
      else if (r < 2 * P) { lx = r - P; ly = by + 1; }
      else if (r < 2 * P + by) { lx = 0; ly = r - 2 * P + 1; }
      else { lx = P - 1; ly = r - 2 * P - by + 1; }
      const int gx = x0 + lx - 1, gy = y0 + ly - 1;
      sm[ly * P + lx] = (gx >= 0 && gx < n && gy >= 0 && gy < n) ? plane[static_cast<size_t>(gy) * n + gx] : 0.0f;
    }
    __syncthreads();
    if (inside) {
      const size_t i = static_cast<size_t>(z) * nn + col;
      if (onFace(x, y, z, n)) dst[i] = cur;
      else dst[i] = heatUpdate(cur, sm[c - 1], sm[c + 1], sm[c - P], sm[c + P], below, above);
    }
    below = cur;
    cur = above;
  }
}

class Heat3dWorkload final : public kern::WorkloadBase {
 public:
  std::string name() const override { return "heat3d"; }
  std::string description() const override {
    return "3-D heat equation, explicit 7-point stencil, Dirichlet faces, " + std::to_string(kSteps) +
           " steps per run (FP32)";
  }
  std::string sizeMeaning() const override { return "grid edge N (N^3 cells incl. boundary)"; }
  std::string category() const override { return "stencil"; }
  std::string technique(const std::string& v) const override {
    if (v == "naive") return "3-D thread blocks, 7 global loads per cell";
    if (v == "smem2d") return "shared-memory x-y tile per z-slice";
    if (v == "stream25d") return "2.5-D blocking: march along z, z-neighbours in registers";
    return "";
  }
  size_t defaultSize() const override { return 256; }
  size_t maxSize() const override { return 512; }
  std::vector<size_t> testSizes() const override { return {1, 2, 3, 7, 31, 33, 45}; }
  size_t quickSize() const override { return 32; }
  size_t testSize() const override { return 128; }
  size_t deviceBytesRequired(size_t n) const override { return 3 * n * n * n * sizeof(float); }

  void setup(size_t size, uint64_t seed, const DeviceInfo& dev) override {
    beginSetup(size, seed, dev);
    const size_t cells = size * size * size;
    Rng rng(seed);
    hInit_.resize(cells);
    for (auto& v : hInit_) v = rng.uniform(0.0f, 1.0f);
    dInit_.allocate(cells);
    dTmp_.allocate(cells);
    dOut_.allocate(cells);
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
      for (int bz : {1, 2, 4}) v.push_back({"naive", b, bz});
    for (int b : {128, 256, 512})
      for (int bx : {16, 32, 64}) v.push_back({"smem2d", b, bx});
    for (int b : {128, 256, 512})
      for (int zc : {8, 16, 32, 64}) v.push_back({"stream25d", b, zc});
    return v;
  }
  LaunchConfig baseline() const override { return {"naive", 256, 1}; }
  LaunchConfig handTuned() const override { return {"stream25d", 256, 32}; }

  ResourceInfo resources(const LaunchConfig& c) const override {
    check(c);
    ResourceInfo r;
    r.threadsPerBlock = c.block;
    const dim3 g = gridFor(c);
    r.gridBlocks = static_cast<size_t>(g.x) * g.y * g.z;
    r.dynamicSmemBytes = smemFor(c);
    r.kernel = kernelFor(c);
    r.launches = kSteps;
    return r;
  }

  Traffic algorithmicTraffic() const override {
    const double e = cells();
    return {9.0 * kSteps * e, 8.0 * kSteps * e};
  }
  // Per step: input bytes inflated by the re-read halo of one block (x-y halo for all,
  // plus z halo planes for the naive 3-D blocks and the z-chunks of stream25d) + output.
  // Flops are issue-slot weighted: 9 for the update, 2 per load instruction, plus index logic.
  Traffic modeledTraffic(const LaunchConfig& c) const override {
    const double e = cells();
    Traffic t;
    if (c.variant == "naive") {
      const double bz = c.param, by = static_cast<double>(c.block) / (kNaiveWidth * c.param);
      const double halo = (kNaiveWidth + 2.0) * (by + 2) * (bz + 2) / (kNaiveWidth * by * bz);
      t.bytes = kSteps * (4.0 * e * std::min(halo, 3.0) + 4.0 * e);
      t.flops = kSteps * e * (9.0 + 2.0 * 7 + 10.0);
    } else if (c.variant == "smem2d") {
      const double bx = c.param, by = static_cast<double>(c.block) / c.param;
      const double halo = (bx + 2) * (by + 2) / (bx * by);
      t.bytes = kSteps * (4.0 * e * (halo + 0.5) + 4.0 * e);  // z+-1 planes partly re-read from DRAM
      t.flops = kSteps * e * (9.0 + 2.0 * 3 + 2.0 * 4 + 10.0 * halo);
    } else {
      const double by = static_cast<double>(c.block) / kStreamWidth, zc = c.param;
      const double halo = (kStreamWidth + 2.0) * (by + 2) / (kStreamWidth * by) * (zc + 2) / zc;
      t.bytes = kSteps * (4.0 * e * halo + 4.0 * e);
      t.flops = kSteps * e * (9.0 + 2.0 + 2.0 * 4 + 6.0 * halo);
    }
    return t;
  }

  void run(const LaunchConfig& c, gpuStream_t s) override {
    check(c);
    const dim3 g = gridFor(c);
    const int n = static_cast<int>(size_);
    const size_t sm = smemFor(c);
    const float* src = dInit_.get();
    for (int l = 0; l < kSteps; ++l) {
      float* dst = stencil::pingPongDst(l, kSteps, dOut_.get(), dTmp_.get());
      if (c.variant == "naive") {
        const dim3 b(kNaiveWidth, c.block / (kNaiveWidth * c.param), c.param);
        heatNaive<<<g, b, 0, s>>>(src, dst, n);
      } else if (c.variant == "smem2d") {
        heatSmem2d<<<g, dim3(c.param, c.block / c.param), sm, s>>>(src, dst, n);
      } else {
        heatStream25d<<<g, dim3(kStreamWidth, c.block / kStreamWidth), sm, s>>>(src, dst, n, c.param);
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
    const size_t nn = n * n;
    hOut_.resize(n * nn);
    dOut_.download(hOut_.data(), n * nn, nullptr);
    GPUX_GPU_CHECK(gpuStreamSynchronize(nullptr));
    // Independent double-precision reference, computed in z-slabs of `chunk` planes plus a
    // halo of kSteps planes (each step invalidates one plane at a slab's artificial edge).
    // Tolerance: with alpha = 1/8 the update is the convex combination 0.25 u + 0.125 sum(6),
    // so the map is non-expansive in the max norm and iterates stay within M = max|initial|.
    // One FP32 update (5 adds for the neighbour sum, 6u and the subtraction, one FMA) adds at
    // most alpha*(5*6 + 6 + 12) u M + 2 u M = 8 u M, so after T steps |err| <= 8 T u M.
    double m = 0.0;
    for (float v : hInit_) m = std::max(m, static_cast<double>(std::fabs(v)));
    const double tol = 8.0 * kSteps * kern::kUnitRoundoff * m + 1e-30;
    const double alpha = kAlpha;
    const int ni = static_cast<int>(n);
    const int chunk = 16;
    kern::ErrorTracker tr;
    std::vector<double> a, b;
    for (int z0 = 0; z0 < ni; z0 += chunk) {
      const int z1 = std::min(ni, z0 + chunk);
      const int lo = std::max(0, z0 - kSteps), hi = std::min(ni, z1 + kSteps);
      const int planes = hi - lo;
      a.assign(static_cast<size_t>(planes) * nn, 0.0);
      b.assign(static_cast<size_t>(planes) * nn, 0.0);
      for (size_t i = 0; i < a.size(); ++i) a[i] = hInit_[static_cast<size_t>(lo) * nn + i];
      const bool par = static_cast<size_t>(planes) * nn >= stencil::kParallelWork;
      for (int step = 0; step < kSteps; ++step) {
        GPUX_OMP_FOR_IF(par)
        for (int row = 0; row < planes * ni; ++row) {
          const int lz = row / ni, y = row - lz * ni, z = lo + lz;
          const size_t base = static_cast<size_t>(lz) * nn + static_cast<size_t>(y) * n;
          const bool slabEdge = lz == 0 || lz == planes - 1;
          for (int x = 0; x < ni; ++x) {
            const size_t i = base + x;
            if (x == 0 || y == 0 || z == 0 || x == ni - 1 || y == ni - 1 || z == ni - 1 || slabEdge) {
              b[i] = a[i];
            } else {
              const double sum = a[i - 1] + a[i + 1] + a[i - n] + a[i + n] + a[i - nn] + a[i + nn];
              b[i] = a[i] + alpha * (sum - 6.0 * a[i]);
            }
          }
        }
        std::swap(a, b);
      }
      for (int z = z0; z < z1; ++z)
        for (size_t j = 0; j < nn; ++j) {
          const size_t gi = static_cast<size_t>(z) * nn + j;
          tr.check(gi, hOut_[gi], a[static_cast<size_t>(z - lo) * nn + j], tol);
        }
    }
    return tr.finish();
  }

  void uploadInputs(gpuStream_t s) override { dInit_.upload(hInit_.data(), hInit_.size(), s); }
  void downloadOutputs(gpuStream_t s) override {
    hOut_.resize(size_ * size_ * size_);
    dOut_.download(hOut_.data(), hOut_.size(), s);
  }
  const void* deviceInput(int i) const override { return i == 0 ? dInit_.get() : nullptr; }
  void* deviceOutput(int i) const override { return i == 0 ? dOut_.get() : nullptr; }

 private:
  double cells() const {
    const double n = static_cast<double>(size_);
    return n * n * n;
  }
  void check(const LaunchConfig& c) const {
    const int b = c.block, p = c.param;
    if (b < 32 || b > 1024 || b % 32) unknownVariant(c);
    if (c.variant == "naive") {
      if ((p != 1 && p != 2 && p != 4 && p != 8) || b % (kNaiveWidth * p)) unknownVariant(c);
    } else if (c.variant == "smem2d") {
      if ((p != 16 && p != 32 && p != 64) || b % p) unknownVariant(c);
    } else if (c.variant == "stream25d") {
      if (p < 1 || p > 512) unknownVariant(c);
    } else {
      unknownVariant(c);
    }
  }
  dim3 gridFor(const LaunchConfig& c) const {
    const size_t n = size_;
    size_t gx = 1, gy = 1, gz = 1;
    if (c.variant == "naive") {
      gx = kern::ceilDiv(n, static_cast<size_t>(kNaiveWidth));
      gy = kern::ceilDiv(n, static_cast<size_t>(c.block / (kNaiveWidth * c.param)));
      gz = kern::ceilDiv(n, static_cast<size_t>(c.param));
    } else if (c.variant == "smem2d") {
      gx = kern::ceilDiv(n, static_cast<size_t>(c.param));
      gy = kern::ceilDiv(n, static_cast<size_t>(c.block / c.param));
      gz = n;
    } else {
      gx = kern::ceilDiv(n, static_cast<size_t>(kStreamWidth));
      gy = kern::ceilDiv(n, static_cast<size_t>(c.block / kStreamWidth));
      gz = kern::ceilDiv(n, static_cast<size_t>(c.param));
    }
    return stencil::checkedGrid(gx, gy, gz, dev_, name());
  }
  static size_t smemFor(const LaunchConfig& c) {
    if (c.variant == "smem2d")
      return static_cast<size_t>(c.param + 2) * static_cast<size_t>(c.block / c.param + 2) * sizeof(float);
    if (c.variant == "stream25d")
      return static_cast<size_t>(kStreamWidth + 2) * static_cast<size_t>(c.block / kStreamWidth + 2) * sizeof(float);
    return 0;
  }
  static const void* kernelFor(const LaunchConfig& c) {
    if (c.variant == "naive") return reinterpret_cast<const void*>(&heatNaive);
    if (c.variant == "smem2d") return reinterpret_cast<const void*>(&heatSmem2d);
    return reinterpret_cast<const void*>(&heatStream25d);
  }

  std::vector<float> hInit_, hOut_;
  DeviceBuffer<float> dInit_, dTmp_, dOut_;
};

}  // namespace

std::unique_ptr<Workload> makeHeat3dWorkload() { return std::make_unique<Heat3dWorkload>(); }

}  // namespace gpux
