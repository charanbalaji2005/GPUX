# Changelog

## 0.5.0 — first public release
* Six workloads (matmul, reduction, transpose, saxpy, histogram, scan), 19 kernel variants, CPU-reference validation with output poisoning.
* GARA adaptive autotuner (cost-model ranking, validated successive halving, objectives performance/energy/balanced/thermal), exhaustive/random/fixed baselines and ablations, persistent tuning cache with drift re-verification.
* Benchmarking with CUDA events, warm-up, median/mean/CI/percentiles, end-to-end timing, NVML energy.
* Before/after comparison with interleaved randomized measurement, library references (cuBLAS, CUB, Thrust).
* Memory: caching device pool, allocator benchmark, transfer bandwidth, out-of-core pipelined streaming.
* Telemetry via runtime-loaded NVML: monitor, thermal sustained-load test, dashboard, GitHub-style heatmaps.
* Experiment history (JSONL), reports (CSV/JSON/Markdown/LaTeX), research run/ablation/validate.
