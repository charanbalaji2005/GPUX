# Reproducibility

1. Build from a tagged commit. The git revision is embedded in the binary (`gpux version`) and in every result file.
2. Use the same CUDA Toolkit major/minor version and driver branch as recorded in `environment.json`.
3. Run with the same `--seed`, sizes, repeats and iterations. The commands are listed in `research/README.md` and `scripts/run_research.*`.
4. Expect timing variation across machines and between runs (clocks, temperature, background load). Compare distributions and CIs, not single numbers.
5. Correctness is deterministic for transpose, histogram and scan (exact) and bounded for matmul, reduction and saxpy (documented tolerances). `gpux research validate` must pass on the reproducing machine.

Raw data files (`results.csv`) contain every repeat with configuration, timing, CI, tuning cost and validity. Do not edit them; derive tables from them.
