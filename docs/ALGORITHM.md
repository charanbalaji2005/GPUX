# GARA — GPUX Adaptive Resource-aware Autotuning

GARA is the configuration-selection algorithm in `src/optimizer/`. It is presented as a *proposed* method: its components (roofline modelling, occupancy calculation, successive halving) are established techniques, and any claim of novelty must be established by the literature review and the experiments in `research/`.

## Problem

Given a workload *w*, a problem size *n*, a device *d* and a finite configuration set *C(w)*, find

  c* = argmin_{c ∈ F} T(c)  with  F = { c ∈ C(w) : c runs on d and V(c) = true },

where *T(c)* is the measured median kernel time and *V(c)* is validation against the CPU reference. Exhaustive search costs Σ_c (validation + timing). GARA aims to approach *T(c\*)* at a fraction of that cost.

## Static model (ranking only)

For a feasible configuration with modelled DRAM bytes *B(c)*, instruction-weighted FLOPs *W(c)*, theoretical bandwidth *BW* and FP32 peak *P*:

```
occ(c)   = activeBlocksPerSM(c) · threadsPerBlock(c) / maxThreadsPerSM        (cudaOccupancy API)
slots    = activeBlocksPerSM(c) · numSMs
waveEff  = blocks(c) / (ceil(blocks(c)/slots) · slots)
hide     = min(1, 0.4 + 1.2 · occ(c))
T̂(c)     = max(B(c)/BW, W(c)/P) / (hide · max(waveEff, 0.05)) + launches(c) · 4 µs
```

Feasibility uses the compiled kernel's actual `cudaFuncAttributes` (registers, static shared memory, max threads), so register pressure and architecture limits are respected without hard-coding GPU specifics.

## Search

```
procedure GARA(w, d, objective, budget k = ceil(sqrt(|F|)) + 2)
  F ← { c ∈ C(w) : feasible(c, d) }
  S ← top-k of F by T̂
  S ← { c ∈ S : validate(c) }                  # wrong results are never timed
  r ← 3                                        # timed runs per round
  while |S| > m:                               # m = 1 for performance, 3 for energy objectives
      for c in S: append r timed runs of c; T̃(c) ← median of all runs so far
      S ← fastest ceil(|S|/2) of S by T̃       # successive halving
      r ← 2r
  c* ← select(S, objective)                    # energy objectives measure J/run via NVML
  re-measure c* and baseline b in 3 interleaved rounds (independent of the search)
  if objective = performance and T(c*) > 0.98 · T(b): c* ← b
  cache(c*, key = (GPU UUID, w, size bucket, objective, driver, GPUX version))
```

Objectives:

| mode | score among finalists |
|---|---|
| performance | median time |
| energy | joules per run |
| balanced | joules × seconds (energy-delay product) |
| thermal | average power, among finalists within 10% of the fastest time |

**Retuning.** `gpux optimize` reuses a cached decision only after re-validating it and confirming it is still > 2% faster than the baseline (performance drift detection). It also retunes when the decision is older than `--max-age` days, or when the driver or GPUX version changed.

## Cost

Exhaustive search costs |F| validations plus |F|·R timed runs. GARA costs k validations plus Σ_rounds |S_i|·r_i ≈ k·3·log₂k timed runs. Both are reported as `evaluations`, `timed_launches` and `tuning_s` in every record.

## Ablations (`gpux research ablation`)

* `adaptive-nomodel` replaces the model ranking with a random ranking (same budget, keeps halving).
* `adaptive-nohalving` keeps the model top-k but measures each one fully.
* `random` measures a random subset with the same budget as `adaptive` (in `research run`).

## Known weaknesses

* The model's traffic and instruction weights are heuristics written per variant; they rank, they do not predict.
* Size buckets (√2 apart) assume performance is smooth in *n* between nearby sizes.
* Halving can discard a candidate whose short early measurements were noisy. Increasing the base round length reduces this.
