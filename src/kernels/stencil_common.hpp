#pragma once
// Private helpers shared by the image, stencil and physics workloads
// (conv2d, sobel, jacobi, heat3d, nbody). Include only from .cu files.
#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "kernels/common.hpp"

// Like GPUX_OMP_FOR, but the loop only runs in parallel when `cond` holds. The validators
// below open one parallel region per chunk / sweep; on small test grids the region
// start-up cost (huge on an oversubscribed CPU) dwarfs the work, so they run serially.
#if defined(_OPENMP)
#define GPUX_STENCIL_PRAGMA(x) _Pragma(#x)
#define GPUX_OMP_FOR_IF(cond) GPUX_STENCIL_PRAGMA(omp parallel for schedule(static) if (cond))
#else
#define GPUX_OMP_FOR_IF(cond)
#endif

namespace gpux {
namespace stencil {

/// Minimum number of cell updates in a loop before it is worth an OpenMP parallel region.
constexpr size_t kParallelWork = size_t{1} << 16;

/// Clamp-to-edge index (also used by the CPU references).
__host__ __device__ __forceinline__ int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/// Launch grid for a 2-D/3-D kernel, checked against the device's grid limits.
inline dim3 checkedGrid(size_t gx, size_t gy, size_t gz, const DeviceInfo& dev, const std::string& who) {
  const size_t lim[3] = {dev.maxGridDim[0] > 0 ? static_cast<size_t>(dev.maxGridDim[0]) : 2147483647u,
                         dev.maxGridDim[1] > 0 ? static_cast<size_t>(dev.maxGridDim[1]) : 65535u,
                         dev.maxGridDim[2] > 0 ? static_cast<size_t>(dev.maxGridDim[2]) : 65535u};
  if (gx < 1) gx = 1;
  if (gy < 1) gy = 1;
  if (gz < 1) gz = 1;
  if (gx > lim[0] || gy > lim[1] || gz > lim[2]) throw Error(who + ": grid too large for device");
  return dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(gz));
}

/// Destination of launch `l` (0-based) of `L` in a ping-pong chain that reads an
/// immutable initial buffer first and must finish in `out`: the chain alternates
/// tmp/out backwards from the last launch, so no launch reads the buffer it writes.
template <class T>
T* pingPongDst(int l, int L, T* out, T* tmp) {
  return ((L - 1 - l) % 2 == 0) ? out : tmp;
}

/// Compares `got` (rows x rowLen, row-major) against a reference produced row by row:
/// fn(row, ref, tol) fills rowLen reference values and tolerances for one row. Rows are
/// processed in chunks (parallel over rows inside a chunk) so host memory stays O(chunk).
template <class RowFn>
Validation validateRows(size_t rows, size_t rowLen, const float* got, RowFn fn) {
  kern::ErrorTracker tr;
  const size_t chunk = 64;
  std::vector<double> ref(chunk * rowLen), tol(chunk * rowLen);
  for (size_t r0 = 0; r0 < rows; r0 += chunk) {
    const int cnt = static_cast<int>(std::min(chunk, rows - r0));
    const bool par = static_cast<size_t>(cnt) * rowLen >= kParallelWork;
    GPUX_OMP_FOR_IF(par)
    for (int k = 0; k < cnt; ++k)
      fn(r0 + static_cast<size_t>(k), ref.data() + static_cast<size_t>(k) * rowLen,
         tol.data() + static_cast<size_t>(k) * rowLen);
    const size_t base = r0 * rowLen;
    for (size_t i = 0; i < static_cast<size_t>(cnt) * rowLen; ++i) tr.check(base + i, got[base + i], ref[i], tol[i]);
  }
  return tr.finish();
}

}  // namespace stencil
}  // namespace gpux
