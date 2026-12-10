# Architecture

```
src/main.cpp ── cli/ (args, app, cmd_*)            command parsing, output formatting
                  │
                  ▼
           gpux_core (static library = C++ SDK)
 ┌──────────────┬───────────────┬────────────────┬──────────────┬───────────────┐
 │ device/      │ kernels/      │ optimizer/     │ benchmark/   │ memory/       │
 │ queries,     │ Workload      │ cost_model,    │ CUDA-event   │ RAII buffers, │
 │ NVML loader, │ implementa-   │ autotuner      │ timing,      │ DevicePool,   │
 │ probes       │ tions (.cu)   │ (GARA), cache  │ energy, e2e  │ streaming,    │
 │              │               │                │              │ transfers     │
 ├──────────────┼───────────────┼────────────────┼──────────────┼───────────────┤
 │ telemetry/   │ reference/    │ storage/       │ core/        │ visualization/│
 │ sampler      │ cuBLAS / CUB /│ history JSONL  │ errors, JSON,│ terminal,     │
 │ thread       │ Thrust (only  │                │ stats, PRNG, │ heatmaps      │
 │              │ for comparing)│                │ platform     │               │
 └──────────────┴───────────────┴────────────────┴──────────────┴───────────────┘
```

## Key abstractions

**`Workload`** (`include/gpux/workload.hpp`) is one operation with several kernel variants. It owns its host/device buffers and provides:

* `candidates()`, `baseline()` and `handTuned()`: the configuration space (`LaunchConfig{variant, block, param}`);
* `resources(cfg)`: the kernel function pointer, threads per block, dynamic shared memory and grid size, which the cost model uses to query real occupancy;
* `algorithmicTraffic()` (reported throughput) and `modeledTraffic(cfg)` (cost-model input);
* `run(cfg, stream)`, `poisonOutputs()` and `validate()` (against a CPU reference).

The optimizer, benchmark runner, cache, history and CLI only depend on this interface, so adding a workload means writing one `.cu` file and one line in `kernels/registry.cpp`.

**Error handling.** Every GPU runtime call goes through `GPUX_GPU_CHECK` (alias `GPUX_CUDA_CHECK`), which throws `gpux::GpuError` (alias `CudaError`) with the expression, location and a hint (missing architecture, old driver). Kernel launches are checked with `GPUX_CHECK_LAUNCH()`. Non-sticky errors (e.g. out-of-memory) are recoverable. Sticky errors (illegal address) abort the run without recording results. All resources are RAII (`DeviceBuffer`, `PinnedBuffer`, `Stream`, `Event`, `DevicePool`), and destructors never throw.

**Validation.** Each workload's CPU reference is independent of all GPU code:

* Matmul uses a double-precision dot product on sampled outputs, with tolerance `2·N·u·Σ|aᵢbᵢ|` (the standard forward error bound).
* Reduction uses a rigorous bound from the longest addition chain.
* SAXPY uses a per-element bound.
* Transpose, histogram and scan use exact comparison.

Outputs are poisoned (NaN / -1) before each validation run, so a kernel that does nothing cannot pass.

**Telemetry.** NVML is opened with `dlopen`/`LoadLibrary`, so there is no link dependency. CUDA devices are mapped to NVML devices by PCI bus ID (falling back to UUID), because the two APIs may enumerate GPUs differently. Each metric is optional and is shown as `N/A` when unsupported.

**Persistence.** The history is append-only JSON Lines; malformed lines are skipped. The tuning cache is written via write-then-rename. The telemetry CSV is rotated at 64 MiB.

## Backends

All runtime calls use the `gpu*` spelling from `include/gpux/gpu_runtime.hpp`, and warp-level device code uses the helpers in `include/gpux/gpu_device.hpp`. The same sources therefore build for CUDA (NVIDIA) or HIP (AMD). See [BACKENDS.md](BACKENDS.md).

## Adding a kernel

1. Create `src/kernels/mykernel.cu` with a class derived from `kern::WorkloadBase` (see `saxpy.cu` for a compact example). Besides the core interface, override:
   * `category()` and `technique(variant)`, which `gpux list`, `compare` and `profile` show;
   * `testSizes()`, `quickSize()` and `testSize()` if the size is not a 1-D element count (2-D/3-D grids, powers of two). The test suite and `gpux validate` use them;
   * `footprintBytes(cfg)` if a configuration allocates extra workspace (GARA-X's memory term).
2. Follow the portability rules: only `gpu*` runtime names, `GPUX_WARP_SIZE` and the `dev::` helpers instead of a hard-coded 32, no inline PTX, at most 1024 threads and 48 KB of shared memory per block.
3. Declare `std::unique_ptr<Workload> makeMyKernelWorkload();` in `kernels/common.hpp` and add one line to the table in `kernels/registry.cpp`. A factory that returns `nullptr` keeps a workload registered but hidden.
4. Add the file to `GPUX_CORE_SOURCES` in `CMakeLists.txt`.
5. Run `gpux validate --kernel mykernel` and `ctest`. The GPU test suite runs every registered workload at all of its test sizes and every feasible configuration, and checks that poisoned outputs are rejected.
