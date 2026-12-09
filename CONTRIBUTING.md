# Contributing

1. Build with `-DGPUX_WARNINGS_AS_ERRORS=ON` and keep the build warning-free on GCC and MSVC.
2. Every new kernel variant must pass `gpux research validate` and `ctest` (GPU tests) on at least one GPU; state which in the PR.
3. Never add code paths that print estimated or example numbers as measurements. Label theoretical values as such.
4. Keep vendor libraries (cuBLAS, CUB, Thrust) confined to `src/reference/`.
5. Performance claims in PRs must include the `gpux compare` output, `gpux research env`, and the commands used.
6. Style: C++17, RAII for every CUDA resource, `GPUX_CUDA_CHECK` on every runtime call, `GPUX_CHECK_LAUNCH()` after every launch.
