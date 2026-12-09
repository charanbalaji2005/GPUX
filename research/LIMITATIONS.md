# Limitations and threats to validity

## Limitations
* **Scope of speedups.** Speedups are measured against GPUX's own naive baselines. Vendor libraries (cuBLAS, CUB) are typically faster still and are shown as references; GPUX's own kernels do not use Tensor Cores or mixed precision.
* **Kernel vs application.** Kernel speedup excludes host↔device transfers. End-to-end time is reported separately and is often transfer-bound.
* **Cost model.** It contains per-variant heuristic weights. It ranks candidates and is never reported as a measurement.
* **Validation.** Matmul is checked on 2,048 sampled entries (plus corners), not every element. Reduction tolerance is a worst-case bound and can be loose for very large grids.
* **Telemetry.** NVML availability varies by GPU, driver, OS and WSL. Energy may be estimated from power samples (labelled) or unavailable. Utilization is NVML's sampled metric, not per-SM activity.
* **Out-of-core.** The synthetic source reuses staging buffers (no host generation cost); the file source is bound by disk speed. VRAM is not increased.
* **Multi-GPU.** Device selection only. No cross-GPU scheduling or P2P.
* **Windows WDDM.** The TDR watchdog limits single-kernel duration (~2 s).

## Threats to validity
* **Internal:** clock boost and thermal drift. Mitigated by warm-up, interleaved randomized rounds and independent re-measurement, but not eliminated on laptops. Background GPU load from the desktop compositor or browser also adds noise.
* **Construct:** median kernel time may not reflect throughput under concurrency. Energy counters have limited resolution, so short windows are extended to ≥ 0.75 s.
* **External:** results from one GPU (e.g. an RTX 4050 Laptop) do not generalize to other architectures without measurement (RQ5). The workload set is small and the kernels are textbook-level.
* **Conclusion:** use repeats ≥ 5, paired tests and effect sizes; avoid best-of-N reporting.
