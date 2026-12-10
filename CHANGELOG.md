# Changelog

## 2.0.0 — cross-architecture framework (in progress)
* Single-source CUDA / HIP backend layer (`gpu_runtime.hpp`, `gpu_device.hpp`): `-DGPUX_BACKEND=HIP` builds for AMD ROCm. Warp-level code no longer assumes 32 lanes. The HIP backend compiles but has not been validated on AMD hardware.
* GARA-X optimizer (`--strategy gara-x`, now the default): normalised cost C = aT + bE + gM + dO, model calibration, overhead-aware stopping rule, `--weights`, `--runs`, `--mem-limit`.
* New workloads (GEMV, sorting, gather/scatter, image, stencils, physics, sparse, solvers, graph, FFT, integration). See docs/KERNELS.md.
* New commands: `validate`, `profile`, `device info --id N`; `compare --baseline vendor-library`; `optimize --backend cuda|hip`.
* Workloads describe themselves (category, technique, test sizes), so the CLI and tests need no per-kernel code.
* C++20, optional OpenMP for the CPU reference engine, cuFFT/hipFFT reference.

## 0.5.0 — first public release
* Six workloads (matmul, reduction, transpose, saxpy, histogram, scan), 19 kernel variants, CPU-reference validation with output poisoning.
* GARA adaptive autotuner (cost-model ranking, validated successive halving, objectives performance/energy/balanced/thermal), exhaustive/random/fixed baselines and ablations, persistent tuning cache with drift re-verification.
* Benchmarking with CUDA events, warm-up, median/mean/CI/percentiles, end-to-end timing, NVML energy.
* Before/after comparison with interleaved randomized measurement, library references (cuBLAS, CUB, Thrust).
* Memory: caching device pool, allocator benchmark, transfer bandwidth, out-of-core pipelined streaming.
* Telemetry via runtime-loaded NVML: monitor, thermal sustained-load test, dashboard, GitHub-style heatmaps.
* Experiment history (JSONL), reports (CSV/JSON/Markdown/LaTeX), research run/ablation/validate.
