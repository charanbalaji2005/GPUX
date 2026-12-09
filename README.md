# GPUX — Adaptive GPU Performance Extension Framework

GPUX is a command-line CUDA framework that makes **supported GPU workloads** run faster on NVIDIA GPUs by choosing, per GPU and per problem size, the fastest *correct* kernel implementation. It also benchmarks with proper statistics, monitors GPU telemetry, and records reproducible experiments.

```
$ gpux compare --kernel matmul --size 2048
─ GPUX performance comparison - matmul  matrix dimension N (N x N) = 2048 ─────────
│ Metric                   │ Before (baseline) │ After (GPUX)    │ Change    │
│ Configuration            │ naive:256:16      │ regtile:256:64  │ 2-D register tiling ... │
│ Kernel latency (median)  │ ...               │ ...             │ ...       │
```
*(Layout only. Every number GPUX prints comes from a measurement on your GPU, never from a table of examples.)*

## What GPUX is — and is not

| GPUX does | GPUX does not |
|---|---|
| Run its own CUDA kernels (6 workloads, 19 variants, ~200 launch configurations) and pick the fastest valid one for *your* GPU | Speed up games or arbitrary applications |
| Validate every candidate against an independent CPU reference before trusting its timing | Increase physical VRAM, CUDA cores or clocks |
| Report kernel speedup **and** end-to-end speedup (with host↔device copies) separately | Overclock, change power limits or fan curves, touch firmware or thermal protection |
| Process datasets larger than VRAM by streaming them through it (out-of-core) | Rewrite or optimize compiled third-party CUDA binaries |
| Keep the baseline if nothing is measurably (>2%) faster, and show regressions in red | Hide negative results |

Applications get the speedup only for operations they run *through* GPUX (CLI or the C++ SDK).

## Requirements

* NVIDIA GPU with compute capability ≥ 5.0 (Maxwell or newer with CUDA 12; ≥ 7.5 with CUDA 13). Kepler needs a CUDA 11.x build (see *Legacy GPUs*).
* NVIDIA driver new enough for your CUDA Toolkit (`nvidia-smi` must work).
* CUDA Toolkit 11.8 or newer (12.x / 13.x recommended).
* CMake ≥ 3.20 and a C++17 host compiler: Visual Studio 2022 (Windows) or GCC ≥ 9 / Clang ≥ 10 (Linux).
* No other dependencies: argument parsing, JSON, terminal UI, tests and NVML loading are built in. NVML ships with the driver and is loaded at runtime; without it, telemetry shows `N/A`.

## Install on Windows (e.g. laptop with RTX 4050)

1. Install the latest **NVIDIA driver** and confirm `nvidia-smi` lists your GPU.
2. Install **Visual Studio 2022** (Community is fine) with the *Desktop development with C++* workload. It includes CMake and Ninja.
3. Install the **CUDA Toolkit** from developer.nvidia.com/cuda-downloads. Install it *after* Visual Studio so the VS integration is added.
4. Open **“x64 Native Tools Command Prompt for VS 2022”** and build:

```bat
cd path\to\GPUX
cmake --preset rtx40            REM sm_89 only (fast build). Use --preset release for a portable binary.
cmake --build --preset rtx40
ctest --preset rtx40            REM unit tests + GPU correctness tests
build\rtx40\Release\gpux.exe doctor
```

5. Optionally install it on your PATH: `cmake --install build\rtx40 --config Release --prefix "%LOCALAPPDATA%\gpux"`, then add `%LOCALAPPDATA%\gpux\bin` to *Path* (System → Environment Variables).

**Windows notes**
* With the default WDDM driver model, Windows resets the GPU if one kernel runs longer than ~2 s (TDR). The **naive** matmul at very large sizes (e.g. 16384) can exceed this. Keep matmul ≤ 8192 when tuning, or the baseline measurement itself may be killed.
* Laptops switch between iGPU and dGPU. Plug in the charger and pick *High performance* for reproducible numbers; GPUX runs on the NVIDIA GPU regardless.
* `cublas64_*.dll` comes from the CUDA Toolkit `bin` directory, which the installer adds to PATH. Build with `-DGPUX_WITH_CUBLAS=OFF` to drop that dependency. The CUDA runtime itself is linked statically.

## Install on Linux

```bash
# Driver + CUDA Toolkit from NVIDIA's packages, then:
cmake --preset release          # or: --preset rtx40 / --preset native (GPU in this machine)
cmake --build --preset release -j
ctest --preset release
sudo cmake --install build/release      # installs to /usr/local/bin/gpux
```

WSL2 works with the Windows NVIDIA driver (`nvidia-smi` must work inside WSL). Some NVML metrics such as energy, fan and clock-limit reasons are commonly unavailable under WSL and show `N/A`.

**Legacy GPUs:** CUDA 12 dropped Kepler and CUDA 13 dropped Maxwell, Pascal and Volta. Build with the last toolkit that supports your GPU and set the architecture explicitly, e.g. CUDA 11.8 with `-DCMAKE_CUDA_ARCHITECTURES=35`. `gpux doctor` tells you if the binary lacks code for your GPU.

## Quick start

```bash
gpux doctor                                   # verify driver, binary, telemetry
gpux info                                     # hardware, software, live telemetry
gpux research validate                        # correctness of every config on edge-case sizes
gpux optimize --all                           # tune every kernel at default sizes, cache decisions
gpux compare --all                            # independent before/after measurement
gpux benchmark --kernel reduction --sweep     # every configuration with speedup column
gpux heatmap --type speedup --kernel reduction
gpux memory --stream --size 12GB --compare    # 12 GB dataset on a 6 GB GPU, sync vs pipelined
gpux thermal --duration 120                   # sustained-load behaviour
gpux dashboard
```

Run `gpux help` for all commands and `gpux help <command>` for options. [docs/CLI.md](docs/CLI.md) has the full reference.

## Commands

| Area | Commands |
|---|---|
| System | `info` (`scan`), `devices`, `doctor`, `status` (`utilization`, `power`), `list`, `version` |
| Monitoring | `monitor` (live bars + sparklines), `thermal` (state + sustained-load test), `dashboard` |
| Performance | `benchmark`, `autotune`, `optimize`, `compare` |
| Memory | `memory --analyze / --benchmark / --pool / --stream / --file` |
| History | `heatmap --type activity / utilization / temperature / speedup / occupancy`, `history`, `report --format csv / json / markdown / latex` |
| Research | `research run / ablation / validate / env` |
| Config | `config`, `cache --list / --clear`, `reset` (GPUX files only) |

Global options: `--device N`, `--no-color`, `--ascii`, `--quiet`. Output formats: `--format table|json|csv` (and `markdown` for `compare`). Progress goes to stderr, so stdout stays machine-readable. Exit codes: `0` ok, `1` failure, `2` usage error, `3` CUDA error.

## How the optimizer works (GARA)

For each workload, problem size and GPU:

1. **Enumerate** the candidate configurations: kernel variant × block size × variant parameter.
2. **Prune** those this GPU cannot run, using the *compiled* kernel's real register and shared-memory usage (`cudaFuncGetAttributes`, occupancy API).
3. **Rank** the rest with a roofline model (DRAM traffic vs. FP32 work) corrected for theoretical occupancy and wave quantisation.
4. **Validate** the top-k (k ≈ √n + 2) against a CPU reference; any wrong result disqualifies a configuration.
5. **Successive halving:** measure the survivors briefly, keep the faster half, double the measurement budget, and repeat.
6. **Choose by objective:** `performance` (time), `energy` (J/run), `balanced` (energy-delay product), or `thermal` (lowest power within 10% of the fastest).
7. **Re-measure** the winner and the baseline independently (interleaved rounds) and keep the baseline unless the winner is > 2% faster.
8. **Cache** the decision per GPU UUID, kernel, size bucket, objective and driver. `optimize` re-verifies the cached choice (still correct? still faster?) and retunes automatically if it is not.

`gpux research run` compares GARA with exhaustive, random (same budget) and fixed strategies. `gpux research ablation` removes the cost model or the halving to measure their contribution. Details and formulas: [docs/ALGORITHM.md](docs/ALGORITHM.md).

## Measurement methodology

* Kernel time comes from CUDA events. End-to-end time (upload + kernel + download) comes from `std::chrono::steady_clock`.
* Warm-up continues until both a minimum number of launches and ≥ 50 ms of GPU time have elapsed, so boost clocks have ramped up.
* Results report median, mean, standard deviation, min/max, p5/p95 and a Student-t 95% CI. Inputs come from a seeded, platform-independent PRNG (`--seed`).
* `compare` interleaves before/after rounds in a seeded random order so clock and thermal drift affect both sides equally.
* Energy comes from the NVML energy counter where supported. Otherwise it is integrated from power samples and labelled *estimated*. Otherwise it is `N/A`.
* Theoretical values (peak bandwidth, FP32 peak, occupancy) are always labelled *theoretical* or *estimated*.

## Data files

GPUX stores everything in one per-user directory (`gpux config` shows the path): `%LOCALAPPDATA%\gpux` on Windows, `~/.local/share/gpux` on Linux, or `$GPUX_HOME` if set.

* `history.jsonl` holds one JSON record per experiment. It feeds `history`, `report`, the activity and speedup heatmaps, and the dashboard.
* `tuning-cache.json` holds cached optimizer decisions and is written atomically.
* `telemetry.csv` holds samples from `monitor`, `dashboard`, `thermal` and `heatmap --live`. It is size-bounded with rotation.

`gpux reset` deletes these files and nothing else.

## C++ SDK

Link `gpux::core` and include `<gpux/gpux.hpp>`. [examples/sdk_example.cpp](examples/sdk_example.cpp) shows tuning and running a workload from your own program. To add your own kernel, implement the `gpux::Workload` interface (variants, candidate configurations, resource info, run, validate); the optimizer, benchmarking, cache and CLI views then work with it unchanged. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limitations

See [research/LIMITATIONS.md](research/LIMITATIONS.md). In short:

* Speedups are relative to GPUX's own naive kernels. Libraries such as cuBLAS are usually faster still; `--reference` shows them honestly.
* Kernel speedup is not application speedup.
* The cost model only ranks candidates and is never reported as a measurement.
* Per-SM activity needs profiler counters, so only *estimated* occupancy is visualised.
* Multi-GPU scheduling is limited to selecting a device (`--device`).

## License

MIT — see [LICENSE](LICENSE).
