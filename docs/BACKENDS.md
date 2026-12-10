# GPU backends: CUDA (NVIDIA) and HIP (AMD)

GPUX 2.0 is single-source. Every kernel and every runtime call is written once and compiled either by nvcc for NVIDIA GPUs (the default) or by the HIP compiler for AMD GPUs.

| | CUDA backend | HIP backend |
|---|---|---|
| GPUs | GeForce GTX/RTX, Quadro / RTX PRO, Tesla, A100, H100, B200 | Radeon RX, Radeon PRO, Instinct MI series |
| Build | `-DGPUX_BACKEND=CUDA` (default) | `-DGPUX_BACKEND=HIP` |
| Compiler | nvcc + host C++ compiler | HIP compiler (`hipcc` / amdclang++) |
| Default targets | fat binary for the installed toolkit (see `cmake/GpuxCudaArch.cmake`) | gfx90a, gfx942 (Instinct MI200/MI300), gfx1030, gfx1100-1102 (RDNA 2/3), gfx1200-1201 (RDNA 4) |
| Vendor libraries for `--reference` / `compare --baseline vendor-library` | cuBLAS, CUB, Thrust, cuFFT | hipBLAS (rocBLAS), hipCUB (rocPRIM), rocThrust, hipFFT (rocFFT) |
| Telemetry | NVML (loaded at run time) | not implemented yet: telemetry shows `N/A` |
| Validation status | built and tested on every build | **compile-checked only; not validated on AMD hardware** |

Hardware support always depends on the GPU architecture, the operating system and the driver or ROCm version. Check AMD's ROCm compatibility matrix for your card.

## How the single source works

* **`include/gpux/gpu_runtime.hpp`** maps one spelling (`gpuMalloc`, `gpuStream_t`, `gpuMemcpyAsync`, `gpuDevAttrWarpSize`, ...) to the CUDA or the HIP runtime. GPUX code never writes `cuda*` or `hip*` identifiers directly. `GPUX_GPU_CHECK(expr)` checks any call; `GPUX_CUDA_CHECK` is kept as an alias for SDK code written against GPUX 1.x.
* **`include/gpux/gpu_device.hpp`** holds the device-side helpers. NVIDIA executes 32 threads in lock-step (a warp); AMD executes 64 (CDNA, GCN) or 32 (RDNA in wave32 mode) threads (a wavefront). Kernels must not hard-code 32:
  * `GPUX_WARP_SIZE` is 32 on CUDA and the target's wavefront size on HIP;
  * `dev::shflDown/shflUp/shfl/shflXor`, `dev::ballot` (returning `dev::LaneMask`, 32-bit on CUDA and 64-bit on HIP) and `dev::popcount` wrap the intrinsics, whose names and mask arguments differ between vendors;
  * `dev::warpReduceSum`, `dev::warpInclusiveScan` and `dev::blockReduceSum` are written in terms of `GPUX_WARP_SIZE`;
  * per-warp shared arrays are sized with `dev::kMaxWarpsPerBlock` (1024 / 32), which is enough for both warp widths.
* **Device discovery** (`src/device/device.cpp`) reports `vendor`, `backend` and `target` (`sm_89`, `gfx1100`, ...). On AMD the architecture family comes from `gcnArchName` (CDNA 2/3, RDNA 2/3/4), "SM" fields mean compute units, and `warpSize` is the wavefront size. The optimizer uses only these runtime-reported limits, so its feasibility checks are the same code on both vendors.
* **Kernel rules** (enforced in review): no inline PTX/assembly, no cooperative-groups grid synchronisation, no texture objects, at most 1024 threads and 48 KB of shared memory per block, and no vendor libraries inside GPUX's own kernels.

## Building for AMD

On Linux with ROCm 6 or newer:

```bash
cmake -S . -B build/hip -DGPUX_BACKEND=HIP -DCMAKE_HIP_ARCHITECTURES=gfx1100   # your GPU's gfx target
cmake --build build/hip -j
ctest --test-dir build/hip --output-on-failure
./build/hip/gpux doctor
```

Find your target with `rocminfo | grep gfx` or `amd-smi static`. The vendor-library reference is enabled when hipBLAS, hipCUB and rocThrust are installed (hipFFT optionally); otherwise it is switched off with a configure message.

**Compile-checking without an AMD GPU.** Ubuntu 24.04 and newer package the HIP compiler, so the HIP build can be compiled on any machine, including WSL2 on an NVIDIA laptop:

```bash
sudo apt install hipcc libamdhip64-dev
cmake -S . -B build/hip -DGPUX_BACKEND=HIP -DCMAKE_HIP_ARCHITECTURES="gfx1100;gfx942" -DGPUX_BUILD_TESTS=OFF
cmake --build build/hip -j
```

This proves the code compiles for those targets. It does not prove that the kernels are correct or fast on AMD hardware. Only `ctest` and `gpux validate --all` on a real AMD GPU can show that.

## What still has to happen on AMD hardware

1. Run `ctest` and `gpux validate --all` on at least one CDNA GPU (wave64) and one RDNA GPU (wave32). Wave64 is the case most likely to expose a hidden 32-lane assumption.
2. Implement AMD telemetry (AMD SMI) behind the same `Telemetry` interface as NVML, so that the energy and thermal objectives work on AMD.
3. Re-run `gpux research run` and `gpux compare --all --baseline vendor-library` on AMD, before making any cross-vendor performance claim.
