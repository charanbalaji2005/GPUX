# Research workflow

Everything in the paper must come from data produced by these commands. Nothing in this directory contains results until you generate them.

| Step | Command | Output |
|---|---|---|
| 1. Record environment | `gpux research env > results/environment.json` | GPU, vendor, backend, driver, toolkit, GPUX revision |
| 2. Correctness gate | `gpux validate --all` | must report 0 failures |
| 3. Main experiment (RQ1, RQ2) | `gpux research run --all --repeats 5 --out results/main` (GARA-X, GARA, exhaustive, random, fixed) | `results.csv`, `summary.md`, `environment.json` |
| 4. Ablation | `gpux research ablation --all --repeats 5 --out results/ablation` | same format |
| 5. Library reference | `gpux compare --all --reference --format csv > results/compare.csv` and `gpux compare --all --baseline vendor-library --format json > results/vendor.json` | baseline vs GPUX vs cuBLAS/CUB/cuFFT/Thrust (rocBLAS/rocPRIM/rocFFT/rocThrust on AMD) |
| 6. Out-of-core (RQ3) | `gpux memory --stream --size 12GB --compare` (repeat 5×; `gpux history --type stream --format json`) | throughput sync vs pipelined |
| 7. Sustained / thermal (RQ4) | `gpux thermal --duration 300 --kernel matmul --size 4096` per objective after `gpux optimize --mode <m> --kernel matmul --size 4096` | throughput / power trend |
| 8. Tables | `gpux report --format latex --type compare > paper/table_compare.tex` | LaTeX from measured data |

`scripts/run_research.sh` / `.ps1` run steps 1–5 in one go. Use `--seed` and keep `environment.json` with every result set.

**Cross-vendor results.** Run steps 1–5 once per GPU, with a CUDA build on NVIDIA and a HIP build (`-DGPUX_BACKEND=HIP`) on AMD, into separate output directories. Until the HIP build has passed step 2 on real AMD hardware, the paper must describe the AMD backend as compile-checked only.

Documents: [PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md), [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md), [METHODOLOGY.md](METHODOLOGY.md), [ABLATION.md](ABLATION.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [LIMITATIONS.md](LIMITATIONS.md), [paper/gpux.tex](paper/gpux.tex). The algorithm and its formulation are in [../docs/ALGORITHM.md](../docs/ALGORITHM.md).
