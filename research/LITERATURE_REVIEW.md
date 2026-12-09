# Literature review (template)

> **Verify every reference before citing.** The entries below are starting points the author believes are relevant. Check titles, authors, venues and years against the publisher's page or DBLP, and read each paper. Remove any you cannot verify. Do not cite a paper you have not read.

## 1. GPU kernel autotuning frameworks
Candidates to read: Kernel Tuner (van Werkhoven), CLTune (Nugteren & Codreanu), Kernel Tuning Toolkit / KTT (Petrovič et al.), ATF (Rasch et al.), OpenTuner (Ansel et al.).
For each, note: search strategies, use of models, how correctness is handled, reported tuning cost, hardware evaluated.

## 2. Search strategies and early stopping
Successive halving (Jamieson & Talwalkar), Hyperband (Li et al.), Bayesian optimization for autotuning, and surveys of autotuning search strategies.
Question to answer: how does GARA's model-ranked successive halving differ from these, if at all?

## 3. Performance modelling
Roofline model (Williams, Waterman & Patterson); GPU analytical models; occupancy and latency hiding (Volkov's work on GPU performance at low occupancy).

## 4. Out-of-core and transfer/compute overlap
CUDA streams and pinned memory best practice; out-of-core GPU processing systems.

## 5. Energy- and thermal-aware GPU computing
DVFS studies, energy measurement accuracy of NVML, energy-delay product as a metric.

## Positioning table (fill in)

| Work | Search | Model | Correctness check | Energy objective | On-device cost reported |
|---|---|---|---|---|---|
| ... | | | | | |
| GPUX/GARA | model top-k + successive halving | roofline + occupancy + waves | CPU reference, mandatory | yes (NVML) | yes |

## Novelty statement (write after the review)
State precisely what is new relative to the table above. If the combination is the only new element, say so.
