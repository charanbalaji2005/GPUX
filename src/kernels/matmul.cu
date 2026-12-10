// Dense single-precision matrix multiplication C = A * B (square, row-major).
//
// Variants
//   naive    : one thread per output element, operands streamed from global memory
//              param = block edge (8/16/32), block = edge^2 threads
//   tiled    : shared-memory tiling, TILE x TILE threads, each operand element loaded
//              once per tile from DRAM/L2 and reused TILE times from shared memory
//              param = TILE (8/16/32)
//   regtile  : 2-D register tiling. A BM x BN block tile is computed by 256 threads,
//              each owning a TM x TN micro-tile in registers; shared-memory loads per
//              FMA drop from 2 to (TM+TN)/(TM*TN). Strided (interleaved) micro-tile
//              mapping keeps shared-memory reads conflict-free and global stores coalesced.
//              param = BM = BN (64 or 128)
#include <algorithm>

#include "kernels/common.hpp"

namespace gpux {
namespace {

__global__ void matmulNaive(const float* __restrict__ A, const float* __restrict__ B,
                            float* __restrict__ C, int N) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= N || col >= N) return;
  float sum = 0.0f;
  const float* a = A + static_cast<size_t>(row) * N;
  for (int k = 0; k < N; ++k) sum = fmaf(a[k], B[static_cast<size_t>(k) * N + col], sum);
  C[static_cast<size_t>(row) * N + col] = sum;
}

template <int TILE>
__global__ void __launch_bounds__(TILE* TILE)
    matmulTiled(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE + 1];  // +1 column padding: no bank conflicts on Bs[k][tx]
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;
  float sum = 0.0f;
  for (int t = 0; t < N; t += TILE) {
    const int aCol = t + tx, bRow = t + ty;
    As[ty][tx] = (row < N && aCol < N) ? A[static_cast<size_t>(row) * N + aCol] : 0.0f;
    Bs[ty][tx] = (bRow < N && col < N) ? B[static_cast<size_t>(bRow) * N + col] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) sum = fmaf(As[ty][k], Bs[k][tx], sum);
    __syncthreads();
  }
  if (row < N && col < N) C[static_cast<size_t>(row) * N + col] = sum;
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    matmulRegTile(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
  constexpr int TX = BN / TN;  // threads along columns
  constexpr int TY = BM / TM;  // threads along rows
  constexpr int NT = TX * TY;
  __shared__ float As[BK][BM + 4];  // A tile stored transposed: As[k][m]
  __shared__ float Bs[BK][BN + 4];

  const int tid = threadIdx.x;
  const int tx = tid % TX, ty = tid / TX;
  const int rowBase = blockIdx.y * BM, colBase = blockIdx.x * BN;

  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

  float a[TM], b[TN];
  for (int k0 = 0; k0 < N; k0 += BK) {
#pragma unroll
    for (int i = tid; i < BM * BK; i += NT) {
      const int m = i / BK, k = i % BK;
      const int gr = rowBase + m, gc = k0 + k;
      As[k][m] = (gr < N && gc < N) ? A[static_cast<size_t>(gr) * N + gc] : 0.0f;
    }
#pragma unroll
    for (int i = tid; i < BK * BN; i += NT) {
      const int k = i / BN, n = i % BN;
      const int gr = k0 + k, gc = colBase + n;
      Bs[k][n] = (gr < N && gc < N) ? B[static_cast<size_t>(gr) * N + gc] : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[k][ty + i * TY];
#pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = Bs[k][tx + j * TX];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int r = rowBase + ty + i * TY;
    if (r >= N) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int c = colBase + tx + j * TX;
      if (c < N) C[static_cast<size_t>(r) * N + c] = acc[i][j];
    }
  }
}

class MatmulWorkload final : public kern::WorkloadBase {
 public:
  std::string name() const override { return "matmul"; }
  std::string description() const override { return "FP32 dense matrix multiplication C = A x B (square, row-major)"; }
  std::string sizeMeaning() const override { return "matrix dimension N (N x N)"; }
  size_t defaultSize() const override { return 2048; }
  size_t maxSize() const override { return 16384; }
  std::string category() const override { return "linear-algebra"; }
  std::vector<size_t> testSizes() const override { return {1, 2, 7, 31, 33, 64, 100, 257}; }
  size_t quickSize() const override { return 64; }
  size_t testSize() const override { return 256; }
  std::string technique(const std::string& v) const override {
    if (v == "naive") return "direct global-memory dot products";
    if (v == "tiled") return "shared-memory tiling";
    if (v == "regtile") return "2-D register tiling + shared-memory staging";
    return "";
  }
  size_t deviceBytesRequired(size_t n) const override { return 3 * n * n * sizeof(float); }

  void setup(size_t size, uint64_t seed, const DeviceInfo& dev) override {
    beginSetup(size, seed, dev);
    const size_t e = size * size;
    hA_.resize(e);
    hB_.resize(e);
    Rng rng(seed);
    for (auto& x : hA_) x = rng.uniform(-1.0f, 1.0f);
    for (auto& x : hB_) x = rng.uniform(-1.0f, 1.0f);
    dA_.allocate(e);
    dB_.allocate(e);
    dC_.allocate(e);
    uploadInputs(nullptr);
    GPUX_CUDA_CHECK(gpuStreamSynchronize(nullptr));
  }
  void release() override {
    dA_.reset(); dB_.reset(); dC_.reset();
    hA_.clear(); hA_.shrink_to_fit(); hB_.clear(); hB_.shrink_to_fit(); hC_.clear(); hC_.shrink_to_fit();
  }

  std::vector<LaunchConfig> candidates() const override {
    std::vector<LaunchConfig> v;
    for (int e : {8, 16, 32}) v.push_back({"naive", e * e, e});
    for (int t : {8, 16, 32}) v.push_back({"tiled", t * t, t});
    for (int b : {64, 128}) v.push_back({"regtile", 256, b});
    return v;
  }
  LaunchConfig baseline() const override { return {"naive", 256, 16}; }
  LaunchConfig handTuned() const override { return {"tiled", 256, 16}; }

  ResourceInfo resources(const LaunchConfig& c) const override {
    ResourceInfo r;
    const size_t n = size_;
    r.threadsPerBlock = c.block;
    if (c.variant == "naive" || c.variant == "tiled") {
      const size_t g = kern::ceilDiv(n, static_cast<size_t>(c.param));
      r.gridBlocks = g * g;
      if (c.variant == "naive") r.kernel = reinterpret_cast<const void*>(&matmulNaive);
      else if (c.param == 8) r.kernel = reinterpret_cast<const void*>(&matmulTiled<8>);
      else if (c.param == 16) r.kernel = reinterpret_cast<const void*>(&matmulTiled<16>);
      else if (c.param == 32) r.kernel = reinterpret_cast<const void*>(&matmulTiled<32>);
      else unknownVariant(c);
      if (c.block != c.param * c.param) unknownVariant(c);
    } else if (c.variant == "regtile") {
      const size_t g = kern::ceilDiv(n, static_cast<size_t>(c.param));
      r.gridBlocks = g * g;
      if (c.param == 64) r.kernel = reinterpret_cast<const void*>(&matmulRegTile<64, 64, 8, 4, 4>);
      else if (c.param == 128) r.kernel = reinterpret_cast<const void*>(&matmulRegTile<128, 128, 8, 8, 8>);
      else unknownVariant(c);
      if (c.block != 256) unknownVariant(c);
    } else {
      unknownVariant(c);
    }
    return r;
  }

  Traffic algorithmicTraffic() const override {
    const double n = static_cast<double>(size_);
    return {2.0 * n * n * n, 3.0 * n * n * 4.0};
  }
  Traffic modeledTraffic(const LaunchConfig& c) const override {
    // DRAM/L2 operand traffic from the reuse factor of each blocking scheme, and
    // flops weighted by shared/global loads issued per FMA (instruction overhead).
    const double n = static_cast<double>(size_);
    const double n3 = n * n * n;
    Traffic t;
    if (c.variant == "naive") { t.bytes = 2.0 * 8.0 * n3 / c.param; t.flops = 2.0 * n3 * 3.0; }
    else if (c.variant == "tiled") { t.bytes = 8.0 * n3 / c.param; t.flops = 2.0 * n3 * 3.0; }
    else {
      const double tm = c.param == 128 ? 8.0 : 4.0;
      t.bytes = 8.0 * n3 / c.param;
      t.flops = 2.0 * n3 * (1.0 + 2.0 * tm / (tm * tm));
    }
    t.bytes += 4.0 * n * n;  // C store
    return t;
  }

  void run(const LaunchConfig& c, gpuStream_t s) override {
    const int n = static_cast<int>(size_);
    if (c.variant == "naive") {
      if (c.param != 8 && c.param != 16 && c.param != 32) unknownVariant(c);
      dim3 block(c.param, c.param);
      dim3 grid(static_cast<unsigned>(kern::ceilDiv(size_, c.param)), static_cast<unsigned>(kern::ceilDiv(size_, c.param)));
      matmulNaive<<<grid, block, 0, s>>>(dA_.get(), dB_.get(), dC_.get(), n);
    } else if (c.variant == "tiled") {
      dim3 grid(static_cast<unsigned>(kern::ceilDiv(size_, c.param)), static_cast<unsigned>(kern::ceilDiv(size_, c.param)));
      switch (c.param) {
        case 8: matmulTiled<8><<<grid, dim3(8, 8), 0, s>>>(dA_.get(), dB_.get(), dC_.get(), n); break;
        case 16: matmulTiled<16><<<grid, dim3(16, 16), 0, s>>>(dA_.get(), dB_.get(), dC_.get(), n); break;
        case 32: matmulTiled<32><<<grid, dim3(32, 32), 0, s>>>(dA_.get(), dB_.get(), dC_.get(), n); break;
        default: unknownVariant(c);
      }
    } else if (c.variant == "regtile") {
      dim3 grid(static_cast<unsigned>(kern::ceilDiv(size_, c.param)), static_cast<unsigned>(kern::ceilDiv(size_, c.param)));
      if (c.param == 64) matmulRegTile<64, 64, 8, 4, 4><<<grid, 256, 0, s>>>(dA_.get(), dB_.get(), dC_.get(), n);
      else if (c.param == 128) matmulRegTile<128, 128, 8, 8, 8><<<grid, 256, 0, s>>>(dA_.get(), dB_.get(), dC_.get(), n);
      else unknownVariant(c);
    } else {
      unknownVariant(c);
    }
    GPUX_CHECK_LAUNCH();
    last_ = c;
    ran_ = true;
  }

  void poisonOutputs(gpuStream_t s) override { dC_.fillBytes(0xFF, s); }  // 0xFFFFFFFF = NaN

  Validation validate() override {
    requireRun();
    const size_t n = size_;
    hC_.resize(n * n);
    dC_.download(hC_.data(), n * n, nullptr);
    GPUX_CUDA_CHECK(gpuStreamSynchronize(nullptr));
    // Sampled check (full CPU GEMM is O(N^3)): corners plus deterministic random
    // entries, against a double-precision dot product. Tolerance is the standard
    // forward error bound for an N-term FP32 dot product: 2*N*u*sum|a_k*b_k|.
    Rng rng(seed_ ^ 0xC0FFEEull);
    std::vector<std::pair<size_t, size_t>> pts = {{0, 0}, {0, n - 1}, {n - 1, 0}, {n - 1, n - 1}, {n / 2, n / 3}};
    const size_t samples = std::min<size_t>(n * n, 2048);
    while (pts.size() < samples) pts.emplace_back(rng.below(n), rng.below(n));
    kern::ErrorTracker tr;
    for (auto [r, c] : pts) {
      double exact = 0.0, absSum = 0.0;
      for (size_t k = 0; k < n; ++k) {
        const double p = static_cast<double>(hA_[r * n + k]) * hB_[k * n + c];
        exact += p;
        absSum += std::fabs(p);
      }
      const double tol = 2.0 * static_cast<double>(n) * kern::kUnitRoundoff * absSum + 1e-6;
      tr.check(r * n + c, hC_[r * n + c], exact, tol);
    }
    return tr.finish();
  }

  void uploadInputs(gpuStream_t s) override {
    dA_.upload(hA_.data(), hA_.size(), s);
    dB_.upload(hB_.data(), hB_.size(), s);
  }
  void downloadOutputs(gpuStream_t s) override {
    hC_.resize(size_ * size_);
    dC_.download(hC_.data(), hC_.size(), s);
  }

  const void* deviceInput(int i) const override { return i == 0 ? dA_.get() : (i == 1 ? dB_.get() : nullptr); }
  void* deviceOutput(int i) const override { return i == 0 ? dC_.get() : nullptr; }

 private:
  std::vector<float> hA_, hB_, hC_;
  DeviceBuffer<float> dA_, dB_, dC_;
};

}  // namespace

std::unique_ptr<Workload> makeMatmulWorkload() { return std::make_unique<MatmulWorkload>(); }

}  // namespace gpux
