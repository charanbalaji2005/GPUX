# Problem statement

The fastest launch configuration of a GPU kernel (variant, block size, tiling, work per thread) depends on the GPU architecture, the problem size and the operating conditions. Fixed defaults leave performance unused. Exhaustive autotuning finds the best configuration but costs time proportional to the size of the search space, which matters when tuning must happen on the target device: on first use, after a driver change, or for each new problem size.

**Goal.** Select, for a given device and problem size, a configuration whose measured performance is close to the exhaustive optimum while evaluating far fewer candidates, never selecting an incorrect implementation, and never reporting an improvement that independent re-measurement does not confirm.

## Research questions

* **RQ1** Does hardware-aware adaptive selection outperform fixed configurations across sizes and kernels?
* **RQ2** Can a limited search (model ranking + successive halving) approach exhaustive-search performance with lower tuning overhead? How much do the model and the halving each contribute (ablation)?
* **RQ3** How much does pipelined, pinned, multi-stream chunking improve out-of-core throughput over synchronous chunking?
* **RQ4** Do energy- or power-aware objectives change sustained throughput, power or energy per run under sustained load?
* **RQ5** Do decisions transfer across GPU architectures? (Requires more than one GPU; state clearly if untested.)

## Scope

Single-GPU, FP32/INT32 kernels implemented in GPUX. Not general application acceleration, not compiler-level code generation, not Tensor Core or mixed-precision kernels (future work).
