# GPUX 2.0 — Adaptive GPU Computing Framework

GPUX is a low-level GPU computing and performance-optimization framework for NVIDIA and AMD GPUs. It ships its own parallel algorithms and makes them run faster by choosing, per GPU and per problem size, the fastest *correct* kernel configuration with GARA-X, a cost-function optimizer that uses hardware measurements and analytical models (no machine learning). It also benchmarks with proper statistics, profiles bottlenecks, monitors GPU telemetry and records reproducible experiments.

The same source builds for **CUDA** (NVIDIA) and **HIP** (AMD ROCm). See [docs/BACKENDS.md](docs/BACKENDS.md).

| Vendor | GPU series | Backend | Status |
|---|---|---|---|
| NVIDIA | GeForce GTX / RTX, Quadro / RTX PRO, Tesla, A100, H100, B200 | CUDA | built and tested (RTX 4050, CUDA 13.3) |
| AMD | Radeon RX, Radeon PRO, Instinct MI series | HIP / ROCm | **compiles, not yet validated on AMD hardware** |

Actual compatibility depends on the GPU architecture, operating system and driver or ROCm version.

```
$ gpux compare --kernel matmul --size 2048
─ GPUX performance comparison - matmul  matrix dimension N (N x N) = 2048 ─────────
│ Metric                   │ Before (baseline) │ After (GPUX)    │ Change    │
│ Configuration            │ naive:256:16      │ regtile:256:64  │ 2-D register tiling ... │
│ Kernel latency (median)  │ ...               │ ...             │ ...       │
```
*(Layout only. Every number GPUX prints comes from a measurement on your GPU, never from a table of examples.)*

## Dashboard

![GPUX terminal dashboard on an RTX 4050 Laptop GPU showing live GPU resources, the optimization engine's best kernel speedups, recent experiments and a 16-week activity calendar](docs/images/dashboard-rtx4050.png)

*`gpux dashboard` on an NVIDIA GeForce RTX 4050 Laptop GPU (Ada Lovelace, cc 8.9, 6 GiB) under WSL2, after running `gpux optimize --all`, `gpux compare --all` and `gpux memory --stream`. It shows:*

* **Live GPU resources:** utilization, temperature, power and VRAM, with history lines.
* **Optimization engine:** the last tuning decision and the best measured kernel speedup per workload. The speedups are relative to GPUX's own baseline kernels.
* **Recent experiments:** the latest entries from `history.jsonl`.
* **Activity:** a calendar of how many experiments ran each day.

*Speedups depend on the GPU, problem size, driver and thermal state, so yours will differ.*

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

* **NVIDIA:** a GPU with compute capability ≥ 5.0 (Maxwell or newer with CUDA 12; ≥ 7.5 with CUDA 13; Kepler needs a CUDA 11.x build, see *Legacy GPUs*), a driver new enough for your toolkit (`nvidia-smi` must work), and CUDA Toolkit 11.8 or newer (12.x / 13.x recommended; C++20 device code needs CUDA 12).
* **AMD:** ROCm 6 or newer with the HIP compiler. See [docs/BACKENDS.md](docs/BACKENDS.md).
* CMake ≥ 3.20 (3.21 for HIP) and a C++20 host compiler: Visual Studio 2022 (Windows) or GCC ≥ 10 / Clang ≥ 12 (Linux).
* No other dependencies: argument parsing, JSON, terminal UI, tests and NVML loading are built in. OpenMP is used for the CPU reference checks when the compiler has it. NVML ships with the driver and is loaded at run time; without it, telemetry shows `N/A`.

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
gpux device info --id 0                       # hardware, software, live telemetry
gpux list                                     # every kernel, grouped by category
gpux validate --all                           # correctness of every config on edge-case sizes
gpux optimize --all --backend cuda            # GARA-X: tune every kernel at default sizes, cache decisions
gpux compare --all                            # independent before/after measurement
gpux compare --all --baseline vendor-library  # GPUX vs cuBLAS / CUB / cuFFT / Thrust
gpux profile --kernel reduction               # roofline, occupancy and transfer analysis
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
| System | `info` (`scan`), `device info --id N`, `devices`, `doctor`, `status` (`utilization`, `power`), `list`, `version` |
| Monitoring | `monitor --live` (live bars + sparklines), `thermal` (state + sustained-load test), `dashboard` |
| Performance | `benchmark`, `autotune --strategy gara-x`, `optimize --backend cuda\|hip`, `compare --baseline naive\|vendor-library`, `profile`, `validate` |
| Memory | `memory --analyze / --benchmark / --pool / --stream / --file` |
| History | `heatmap --type activity / utilization / temperature / speedup / occupancy`, `history`, `report --format csv / json / markdown / latex` |
| Research | `research run / ablation / validate / env` |
| Config | `config`, `cache --list / --clear`, `reset` (GPUX files only) |

Global options: `--device N`, `--no-color`, `--ascii`, `--quiet`. Output formats: `--format table|json|csv` (and `markdown` for `compare`). Progress goes to stderr, so stdout stays machine-readable. Exit codes: `0` ok, `1` failure, `2` usage error, `3` GPU runtime error.

## How the optimizer works (GARA-X)

GARA-X (GPU Adaptive Resource Allocation, Cross-Architecture) is the default strategy. It minimises a normalised cost

```
C = α·T + β·E + γ·M + δ·O
```

where T is kernel time, E energy per run, M the device-memory footprint and O the optimization overhead. Each term is divided by the baseline configuration's value, so the different units do not distort the result (O is divided by the baseline's total run time over `--runs` executions). With the default weights (1, 0, 0, 1), C is the time to tune and then run N times, relative to running the untuned baseline N times. GARA-X:

1. **Prunes** configurations the GPU cannot run, using the compiled kernel's real registers, shared memory and occupancy, plus an optional `--mem-limit`. The checks use the runtime-reported warp or wavefront width, so they work on NVIDIA and AMD alike.
2. **Measures the baseline**, then evaluates candidates in order of predicted cost. Each one is validated against the CPU reference before it is timed. The model is recalibrated against every measurement.
3. **Stops** when even a perfect, roofline-bound kernel could no longer save more than one more measurement costs, amortised over N runs. It also stops after 4 evaluations in a row without improvement.
4. **Confirms** the best few by successive halving, measures energy for the finalists when β > 0, re-measures the winner against the baseline independently, and keeps the baseline unless the winner is measurably cheaper.
5. **Caches** the decision per GPU, kernel, size bucket, objective and driver. `optimize` re-verifies a cached decision before reusing it.

`autotune` prints the cost table (T, E, M and O for the baseline and the selection), the total C, and why the search stopped. Set the weights with `--mode` presets or `--weights a,b,g,d`, and the amortisation with `--runs N`. Full description: [docs/ALGORITHM.md](docs/ALGORITHM.md).

### GARA (the GPUX 1.x strategy, `--strategy adaptive`)

For each workload, problem size and GPU:

1. **Enumerate** the candidate configurations: kernel variant × block size × variant parameter.
2. **Prune** those this GPU cannot run, using the *compiled* kernel's real register and shared-memory usage (`cudaFuncGetAttributes`, occupancy API).
3. **Rank** the rest with a roofline model (DRAM traffic vs. FP32 work) corrected for theoretical occupancy and wave quantisation.
4. **Validate** the top-k (k ≈ √n + 2) against a CPU reference; any wrong result disqualifies a configuration.
5. **Successive halving:** measure the survivors briefly, keep the faster half, double the measurement budget, and repeat.
6. **Choose by objective:** `performance` (time), `energy` (J/run), `balanced` (energy-delay product), or `thermal` (lowest power within 10% of the fastest).
7. **Re-measure** the winner and the baseline independently (interleaved rounds) and keep the baseline unless the winner is > 2% faster.
8. **Cache** the decision per GPU UUID, kernel, size bucket, objective and driver. `optimize` re-verifies the cached choice (still correct? still faster?) and retunes automatically if it is not.

`gpux research run` compares GARA-X and GARA with exhaustive, random (same budget) and fixed strategies. `gpux research ablation` removes the cost model or the halving to measure their contribution. Details and formulas: [docs/ALGORITHM.md](docs/ALGORITHM.md).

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

## Advanced usage

### Tune for a goal other than speed

By default the optimizer picks the fastest configuration. Use `--mode` to choose a different objective:

```bash
gpux optimize --all --mode energy        # least energy per run (NVML)
gpux optimize --all --mode balanced      # energy-delay product
gpux optimize --all --mode thermal       # lowest power within 10% of the fastest (good for laptops)
```

Decisions are cached per objective, so you can keep a `performance` and an `energy` choice side by side.

### Control the search

```bash
gpux autotune --kernel matmul --size 4096 --strategy exhaustive   # try every feasible configuration
gpux autotune --kernel reduction --budget 20                      # evaluate 20 configurations instead of ~sqrt(n)+2
gpux autotune --kernel scan --verbose                             # also list the configurations that were pruned
gpux optimize --kernel matmul --retune                            # ignore the cache and search again
gpux optimize --all --max-age 7                                   # retune anything cached more than 7 days ago
```

`autotune` always runs a fresh search. `optimize` reuses the cache after checking that the cached choice is still correct and still faster. Use `gpux cache --list` to see what is stored and `gpux cache --clear` to start over.

### Run a specific configuration

A configuration is written as `variant:block:param`, for example `tiled:256:16` or `warp:512:1`. `gpux list` shows the variants of each kernel.

```bash
gpux benchmark --kernel matmul --size 2048 --config tiled:256:16   # time one configuration
gpux benchmark --kernel reduction --sweep                          # time every feasible configuration
gpux compare --kernel matmul --after regtile:256:64                # baseline vs a configuration you choose
gpux thermal --duration 300 --kernel matmul --config regtile:256:64
```

### Measure more than kernel time

```bash
gpux benchmark --kernel matmul --mode optimized --e2e --energy --reference
gpux compare --all --energy --reference
```

* `--e2e` adds end-to-end time including host↔device copies. This is the number that matters if your data starts on the CPU.
* `--energy` adds joules per run from NVML.
* `--reference` adds the cuBLAS / CUB / Thrust time. It requires a build with `GPUX_WITH_CUBLAS=ON`, which is the default.

### Reproducible experiments

```bash
gpux research env > environment.json                               # GPU, driver, toolkit and build details
gpux research run --kernel matmul,reduction --repeats 5 --seed 7   # GARA vs exhaustive / random / fixed
gpux research ablation --kernel reduction --sizes 16M,64M          # contribution of the cost model and halving
gpux compare --all --rounds 12 --iterations 20                     # more interleaved rounds = tighter CIs
gpux report --format latex --type compare --out compare.tex
```

Results go to `./gpux-results/<timestamp>` unless you pass `--out DIR`. For stable numbers, plug in the charger, set Windows power mode to *Best performance*, and let `gpux doctor` confirm that the GPU is not clock-limited. A `WARN` on *Clock limits* (`sw-power-cap`, `sw-thermal-slowdown`) means the GPU is being throttled and results will vary more.

### Datasets larger than VRAM

```bash
gpux memory --stream --size 12GB --compare             # synchronous baseline vs pipelined streaming
gpux memory --stream --size 12GB --streams 4 --chunk 512MB
gpux memory --file /data/big.bin --streams 4            # stream a real file instead of synthetic data
gpux memory --pool                                       # cudaMalloc vs GPUX pool vs cudaMallocAsync
```

`--chunk` defaults to a size computed from free VRAM. `--pageable` uses ordinary host memory instead of pinned staging buffers, which is slower but shows the effect of pinning.

### Scripting and CI

Progress messages go to stderr and results go to stdout, so you can pipe the output directly:

```bash
gpux compare --all --format json --quiet > compare.json
gpux benchmark --all --format csv --quiet > bench.csv
gpux compare --all --format markdown --quiet >> RESULTS.md
gpux status --format json | jq '.[0].temperature_c'
```

Use `--no-color` and `--ascii` for logs and terminals without Unicode. Exit codes are `0` ok, `1` failure, `2` usage error and `3` CUDA error, so a CI step can fail on a correctness regression with `gpux research validate`.

### Environment variables

| Variable | Effect |
|---|---|
| `GPUX_HOME` | Directory for history, tuning cache and telemetry (overrides the per-user default) |
| `GPUX_DEVICE` | Default CUDA device index, same as `--device` |
| `GPUX_ASCII` | ASCII-only output, same as `--ascii` |
| `NO_COLOR` | Disable ANSI colours, same as `--no-color` |
| `GPUX_DISABLE_NVML` | Do not load NVML. Telemetry then shows `N/A` |

`gpux config` prints the values in effect.

### Build options

| CMake option | Default | Purpose |
|---|---|---|
| `CMAKE_CUDA_ARCHITECTURES` | preset-dependent | GPU architectures to compile for, e.g. `89` for RTX 40, `86` for RTX 30 |
| `GPUX_NATIVE_ARCH` | `OFF` | Compile only for the GPU(s) in this machine (CMake ≥ 3.24) |
| `GPUX_WITH_CUBLAS` | `ON` | Build the cuBLAS / CUB reference comparisons |
| `GPUX_STATIC_CUDART` | `ON` | Link the CUDA runtime statically for a portable binary |
| `GPUX_BUILD_TESTS` | `ON` | Build the unit and GPU correctness tests |
| `GPUX_BUILD_EXAMPLES` | `OFF` | Build the SDK example |
| `GPUX_WARNINGS_AS_ERRORS` | `OFF` | Treat compiler warnings as errors |

Presets: `release` (portable fat binary), `rtx40` (sm_89 only), `native` (this machine's GPU) and `debug`. Pass extra options after the preset, e.g. `cmake --preset rtx40 -DGPUX_WITH_CUBLAS=OFF`.

### Building inside WSL2 step by step

The Windows NVIDIA driver is shared into WSL automatically. **Do not install a Linux NVIDIA driver inside WSL.** Install only the compiler and the CUDA Toolkit:

```bash
nvidia-smi                                   # must list your GPU; if not, update the Windows driver
sudo apt update && sudo apt install -y build-essential cmake

# CUDA Toolkit from NVIDIA's WSL-Ubuntu repository (toolkit only, no driver)
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update && sudo apt-get install -y cuda-toolkit
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc && source ~/.bashrc
nvcc --version

cd "/mnt/c/path/to/GPUX"
cmake --preset rtx40
cmake --build --preset rtx40 -j
ctest --preset rtx40
./build/rtx40/gpux doctor                    # Linux binary: no Release/ folder and no .exe
```

Common problems:

* **`No CMAKE_CXX_COMPILER could be found`** means `build-essential` is not installed.
* **`Failed to find nvcc`** means the CUDA Toolkit is not installed or not on `PATH`.
* **`bash: buildrtx40Releasegpux.exe: command not found`** means a Windows path was typed in bash. Use `./build/rtx40/gpux`.
* **`unsupported GNU version`** means your GCC is newer than your CUDA version supports. Install an older one and pass `-DCMAKE_CUDA_HOST_COMPILER=g++-14`.
* **After a failed configure**, delete the build folder (`rm -rf build/rtx40`) before trying again. Also delete it when switching between a Windows and a WSL build, because the two use different generators.

Building on `/mnt/c` works but is slower than building inside the Linux file system (e.g. `~/GPUX`).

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
