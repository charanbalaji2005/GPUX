# Kernels and configuration space

Configurations are written `variant:block:param`. `block` = threads per block.

| Kernel | Variants (`param` meaning) | Baseline | Notes |
|---|---|---|---|
| `matmul` (C=A·B, FP32, N×N) | `naive` (block edge 8/16/32), `tiled` (tile 8/16/32), `regtile` (block tile 64/128, 4×4 or 8×8 micro-tile, 256 threads) | `naive:256:16` | Validated on 2048 sampled entries vs double precision |
| `reduction` (sum, FP32) | `naive` (divergent tree), `seq` (sequential addressing + grid-stride), `warp` (shuffle), `warp4` (shuffle + float4) — param = blocks per SM | `naive:256:0` | Rigorous error bound |
| `transpose` (FP32, N×N) | `naive`, `tiled`, `padded` — 32×32 tiles, param = rows per pass (4/8/16/32) | `naive:256:8` | Exact |
| `saxpy` (z=a·x+y) | `scalar`, `stride`, `vec4` — param = blocks per SM | `scalar:256:0` | Bandwidth bound; compare GB/s with theoretical |
| `histogram` (256 bins) | `global` atomics, `shared` privatised, `shared4` (+uint4) — param = blocks per SM | `global:256:0` | 25% of keys hit 16 hot bins; exact |
| `scan` (inclusive, INT32) | `hillis` (Hillis–Steele), `warp` (register + shuffle, param = items/thread 1/4/8) | `hillis:512:1` | Multi-level, any length; exact |

The out-of-core streaming path (`gpux memory --stream`) uses a separate byte-histogram kernel with 128-bit loads and shared-memory privatisation, pipelined over N CUDA streams with pinned staging buffers.

Library references (`--reference`) are cuBLAS `sgemm` (FP32, no TF32) and `sgeam`, CUB `DeviceReduce::Sum`, `DeviceScan::InclusiveSum` and `DeviceHistogram::HistogramEven`, and Thrust `transform`. Their outputs are checked with the same CPU reference.
