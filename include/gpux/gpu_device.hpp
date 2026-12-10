#pragma once
// Device-side portability helpers for single-source CUDA / HIP kernels.
// Include only from files compiled by nvcc or the HIP compiler (.cu).
//
// Warp vs wavefront: NVIDIA executes 32 threads in lock-step (a warp). AMD executes
// 64 (CDNA, GCN) or 32 (RDNA in wave32 mode) threads (a wavefront). Kernels must not
// hard-code 32: use GPUX_WARP_SIZE for loops and lane maths, and size shared arrays
// for the worst case with kMaxWarpsPerBlock.
#include "gpux/gpu_runtime.hpp"

#if defined(GPUX_BACKEND_HIP)
#define GPUX_WARP_SIZE warpSize  // 32 or 64, fixed per compiled target
#else
#define GPUX_WARP_SIZE 32
#endif

namespace gpux {
namespace dev {

/// Upper bound on warps per block for any backend (1024 threads / 32 lanes).
constexpr int kMaxWarpsPerBlock = 32;

#if defined(GPUX_BACKEND_HIP)
using LaneMask = unsigned long long;
#else
using LaneMask = unsigned;
#endif

__device__ __forceinline__ int laneId() { return static_cast<int>(threadIdx.x) % GPUX_WARP_SIZE; }
__device__ __forceinline__ int warpId() { return static_cast<int>(threadIdx.x) / GPUX_WARP_SIZE; }
__device__ __forceinline__ int warpsPerBlock() {
  return (static_cast<int>(blockDim.x * blockDim.y * blockDim.z) + GPUX_WARP_SIZE - 1) / GPUX_WARP_SIZE;
}

template <typename T>
__device__ __forceinline__ T shflDown(T v, unsigned delta) {
#if defined(GPUX_BACKEND_HIP)
  return __shfl_down(v, delta);
#else
  return __shfl_down_sync(0xffffffffu, v, delta);
#endif
}

template <typename T>
__device__ __forceinline__ T shflUp(T v, unsigned delta) {
#if defined(GPUX_BACKEND_HIP)
  return __shfl_up(v, delta);
#else
  return __shfl_up_sync(0xffffffffu, v, delta);
#endif
}

template <typename T>
__device__ __forceinline__ T shfl(T v, int srcLane) {
#if defined(GPUX_BACKEND_HIP)
  return __shfl(v, srcLane);
#else
  return __shfl_sync(0xffffffffu, v, srcLane);
#endif
}

template <typename T>
__device__ __forceinline__ T shflXor(T v, int laneMask) {
#if defined(GPUX_BACKEND_HIP)
  return __shfl_xor(v, laneMask);
#else
  return __shfl_xor_sync(0xffffffffu, v, laneMask);
#endif
}

/// Bit i set if predicate is true in lane i (all lanes must participate).
__device__ __forceinline__ LaneMask ballot(bool pred) {
#if defined(GPUX_BACKEND_HIP)
  return __ballot(pred);
#else
  return __ballot_sync(0xffffffffu, pred);
#endif
}

__device__ __forceinline__ int popcount(LaneMask m) {
#if defined(GPUX_BACKEND_HIP)
  return __popcll(m);
#else
  return __popc(m);
#endif
}

/// Sum across the warp; every lane receives the result in lane 0 only (others partial).
template <typename T>
__device__ __forceinline__ T warpReduceSum(T v) {
  for (int o = GPUX_WARP_SIZE / 2; o > 0; o >>= 1) v += shflDown(v, static_cast<unsigned>(o));
  return v;
}

/// Sum across the warp; every lane receives the full result.
template <typename T>
__device__ __forceinline__ T warpAllReduceSum(T v) {
  for (int o = GPUX_WARP_SIZE / 2; o > 0; o >>= 1) v += shflXor(v, o);
  return v;
}

/// Inclusive prefix sum across the warp.
template <typename T>
__device__ __forceinline__ T warpInclusiveScan(T v) {
  const int lane = laneId();
  for (int o = 1; o < GPUX_WARP_SIZE; o <<= 1) {
    const T y = shflUp(v, static_cast<unsigned>(o));
    if (lane >= o) v += y;
  }
  return v;
}

/// Block-wide sum (1-D blocks). Result is valid in thread 0. Uses kMaxWarpsPerBlock
/// shared slots; contains __syncthreads, so every thread of the block must call it.
template <typename T>
__device__ __forceinline__ T blockReduceSum(T v) {
  __shared__ T partial[kMaxWarpsPerBlock];
  const int lane = laneId(), warp = warpId();
  v = warpReduceSum(v);
  if (lane == 0) partial[warp] = v;
  __syncthreads();
  T sum = T(0);
  if (warp == 0) {
    sum = lane < warpsPerBlock() ? partial[lane] : T(0);
    sum = warpReduceSum(sum);
  }
  __syncthreads();  // partial[] may be reused by a following call
  return sum;
}

}  // namespace dev
}  // namespace gpux
