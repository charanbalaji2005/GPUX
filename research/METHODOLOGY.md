# Experimental methodology

## Hardware and software
Record `gpux research env` for every result set: GPU, compute capability, SM count, VRAM, driver, CUDA runtime, GPUX version and git revision, OS, host RAM. For laptops, also record the power source (AC), the power plan, and whether a dedicated-GPU mode (MUX) is active.

## Workloads and sizes
The six GPUX workloads. Default sizes for `research run`: matmul 512/1024/2048, transpose 2048/4096/8192, the others 2²²/2²⁴/2²⁶ elements. Inputs come from a seeded SplitMix64 generator (`--seed`).

## Strategies compared
`exhaustive` (oracle), `adaptive` (GARA), `random` (same number of evaluations as adaptive in the same repeat), `fixed` (hand-picked default), plus the ablations `adaptive-nohalving` and `adaptive-nomodel`. External references: cuBLAS, CUB and Thrust via `gpux compare --reference`.

## Metrics
* **Kernel time**: CUDA events, median of ≥ 30 runs after warm-up (≥ 5 launches and ≥ 50 ms of GPU time).
* **Speedup** = T(baseline) / T(selected), from independent, interleaved re-measurement.
* **Regret** = T(strategy) / T(exhaustive best) − 1. This can be slightly negative due to noise; report it with CIs.
* **Tuning overhead**: wall-clock search time, evaluations, timed launches.
* **End-to-end time**: steady_clock around upload + kernel + download.
* **Energy**: NVML energy counter (or integrated power, labelled *estimated*) over ≥ 0.75–1 s windows.

## Statistics
Report the median and the 95% CI over repeats (`--repeats ≥ 5`). For strategy comparisons use paired tests across (kernel, size, repeat), e.g. the Wilcoxon signed-rank test, and give effect sizes. Never report best-of-N.

## Procedure
1. Reboot or idle the GPU; close other GPU applications; plug in AC power.
2. `gpux doctor` must pass; check `gpux status` for clock-limit reasons.
3. `gpux research validate` must report 0 failures.
4. Run the experiments (see README.md); keep the raw CSVs unmodified.
5. Generate tables and figures only from the CSVs.
