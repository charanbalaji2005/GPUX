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

---

# GARA-X — GPU Adaptive Resource Allocation, Cross-Architecture

GARA-X is the default strategy from GPUX 2.0 (`--strategy gara-x`). Like GARA, it uses only analytical models and measurements, with no machine learning. It differs from GARA in four ways:

1. it minimises an explicit, normalised multi-objective cost instead of a single metric;
2. it calibrates the static model against every measurement it makes;
3. it decides *when to stop searching* by comparing the best gain still possible with the cost of the next measurement;
4. its feasibility checks and kernels make no assumption about the warp width, so the same search runs on NVIDIA (32-lane warps) and AMD (32- or 64-lane wavefronts).

## Cost function

For a configuration *c* with baseline *b* (the workload's naive configuration):

```
C(c) = α·T̂(c) + β·Ê(c) + γ·M̂(c) + δ·Ô

T̂(c) = T(c) / T(b)                  median kernel time
Ê(c) = E(c) / E(b)                  joules per run (NVML), only when β > 0
M̂(c) = M(c) / M(b)                  device-memory footprint (Workload::footprintBytes)
Ô    = O / (N · T(b))               search wall time O, amortised over N expected runs (--runs, default 10 000)
```

Every term is dimensionless and equals 1 for the baseline (Ô = 0 for the baseline, because keeping it needs no search), so the weights compare like with like. That is the normalisation the different units need.

With α = δ = 1 and β = γ = 0 (the `performance` preset), *C* has a direct meaning. It is the wall time of "tune, then run *N* times" divided by the wall time of "run the baseline *N* times". C < 1 means tuning paid for itself.

| `--mode` | α, β, γ, δ |
|---|---|
| performance (default) | 1, 0, 0, 1 |
| energy | 0, 1, 0, 1 |
| balanced | 1, 1, 0, 1 |
| thermal | 0.5, 1, 0, 1 |

`--weights a,b,g,d` overrides the preset. `--mem-limit BYTES` is a hard constraint: configurations with a larger footprint are infeasible.

## Search

```
procedure GARA-X(w, d, weights, N)
  F ← { c ∈ C(w) : feasible(c, d), footprint(c) ≤ mem-limit }      # compiled-kernel limits, occupancy > 0
  validate and measure the baseline b (5 runs)                     # all normalisation is relative to b
  s ← T(b) / T̂_model(b)                                            # model calibration, updated after every measurement
  incumbent ← b
  while candidates remain and evaluations < 3·sqrt(|F|) + 3:
      order the rest by predicted cost α·s·T̂_model(c)/T(b) + γ·M̂(c)
      s_min ← min(1, smallest measured/predicted ratio so far)      # optimistic: a bound must not inherit slow kernels' inefficiency
      best_case ← α·s_min·min_c Bound(c)/T(b) + γ·min_c M̂(c)    # roofline bound: no occupancy or wave penalty
      if C(incumbent) − best_case ≤ δ · t_eval / (N · T(b)): stop  # even a perfect kernel would not repay one more measurement
      if 4 evaluations in a row improved nothing by > 1%: stop
      c ← next candidate; validate (wrong results are never timed); measure 5 runs
      s ← geometric mean of measured/predicted over all measurements
      if C(c) < 0.99 · C(incumbent): incumbent ← c
  confirm: successive halving among the 4 best measured (6, 12, ... runs), down to 1 finalist (3 if β > 0)
  if β > 0: measure E for the finalists and the baseline; pick the lowest full cost
  re-measure the winner and the baseline independently (interleaved)
  keep the baseline unless the winner's run cost (C without Ô) is more than 2% lower
```

The stopping rule is what the δ·O term buys. On a kernel that runs for 30 ms, tuning time is negligible against *N* runs, so GARA-X keeps searching until the patience or budget limit. On a kernel that runs for 50 µs, one more measurement can cost more than it could ever save, so GARA-X stops early. `--runs` controls this trade-off.

## Output

`gpux autotune --strategy gara-x` prints the cost table (T̂, Ê, M̂ and Ô for the baseline and the selection), the total *C*, why the search stopped, and the learned calibration factor (measured/predicted time). The history record stores the same data under `gara_x`.

## Evaluating GARA-X

`gpux research run` now compares GARA-X with GARA, exhaustive search (the oracle), random search and the fixed default. It reports regret against the oracle and search cost for each strategy. Whether GARA-X is better than GARA has to be shown with those experiments on your hardware; it is not claimed here.

Known limits:

* The energy term is measured only for the finalists, because measuring it costs about 1 s per configuration. During the search, time is used as its proxy (E = P·T), which can miss a configuration that is slower but draws much less power.
* The roofline bound used by the stopping rule comes from the same per-variant traffic model, so a model that over-estimates traffic can stop the search too early. The calibration factor corrects the scale of the model, but not its ranking errors.
