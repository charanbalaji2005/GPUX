# Ablation study

`gpux research ablation --all --repeats 5 --out results/ablation` compares:

| Variant | Ranking | Halving | Measures |
|---|---|---|---|
| `adaptive` | cost model | yes | full GARA |
| `adaptive-nomodel` | random | yes | contribution of the cost model |
| `adaptive-nohalving` | cost model | no (each top-k measured fully) | contribution of successive halving |
| `exhaustive` | – | – | oracle |

Report, per variant: mean regret vs exhaustive, tuning time, evaluations and timed launches, with 95% CIs. Expected outcomes are hypotheses to test, not results:

* H1: removing the model increases regret at equal budget.
* H2: removing halving increases tuning time at similar regret.
