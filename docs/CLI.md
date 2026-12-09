# CLI reference

Generated from `gpux help <command>` (`scripts/gen_cli_docs.sh`). Run `gpux help <command>` for the version you built.

## gpux info

```
gpux info - Detailed hardware, software and live telemetry for one GPU

Usage: gpux info [--device N] [--format json]
Aliases: scan

Options:
  --format <FMT>               table or json

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux info
  $ gpux info --device 1 --format json
```

## gpux devices

```
gpux devices - List all CUDA devices

Usage: gpux devices [--format json]

Options:
  --format <FMT>               table or json

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux devices
```

## gpux doctor

```
gpux doctor - Diagnose driver, runtime, binary compatibility and telemetry support

Usage: gpux doctor

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux doctor
```

## gpux status

```
gpux status - One-line live telemetry snapshot per GPU

Usage: gpux status [--device N] [--format json]
Aliases: utilization, power

Options:
  --format <FMT>               table or json

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux status
```

## gpux list

```
gpux list - List available kernels, variants and default sizes

Usage: gpux list [--format json]
Aliases: kernels

Options:
  --format <FMT>               table or json

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux list
```

## gpux version

```
gpux version - Show GPUX and CUDA versions

Usage: gpux version

Options:
  --format <FMT>               table or json

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux version
```

## gpux monitor

```
gpux monitor - Live GPU telemetry with bars and sparklines (records to the telemetry log)

Usage: gpux monitor [--interval MS] [--count N] [--log FILE]

Options:
  --interval <MS>              sampling interval in milliseconds (default 1000)
  --count <N>                  stop after N samples (default: until q / Ctrl+C)
  --log <FILE>                 also append samples to this CSV file
  --no-record                  do not write to the GPUX telemetry log
  --plain                      one line per sample (no full-screen view)
  --live                       full-screen live view (default on a terminal)

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux monitor
  $ gpux monitor --interval 500
  $ gpux monitor --count 10 --plain
```

## gpux thermal

```
gpux thermal - Thermal/power state and sustained-load performance test

Usage: gpux thermal [--duration S --kernel K --size N --config V:B:P]

Options:
  --duration <S>               run a sustained-load test for S seconds
  --kernel <NAME>              workload for the load test (default matmul)
  --size <N>                   problem size for the load test
  --config <V:B:P>             explicit configuration (default: tuned, else fixed default)
  --seed <N>                   input seed

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux thermal
  $ gpux thermal --duration 120 --kernel matmul --size 4096
```

## gpux dashboard

```
gpux dashboard - Full-screen terminal dashboard (telemetry, tuning, history, activity)

Usage: gpux dashboard [--interval MS]
Aliases: dash

Options:
  --interval <MS>              refresh interval (default 1000)
  --once                       render once and exit

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux dashboard
```

## gpux benchmark

```
gpux benchmark - Measure kernel latency, throughput and (optionally) energy

Usage: gpux benchmark [--kernel K | --all] [--size N] [--mode M | --config V:B:P | --sweep]
Aliases: bench

Options:
  --kernel <NAME[,NAME]>       kernel(s): matmul, reduction, transpose, saxpy, histogram, scan
  --all                        run every kernel
  --size <N>                   problem size (e.g. 2048, 16M, 2^24); see 'gpux list'
  --seed <N>                   random seed for reproducible inputs (default 42)
  --format <FMT>               output format: table, json, csv
  --iterations <N>             timed runs per configuration (default 30)
  --warmup <N>                 minimum warm-up runs (default 5, plus >= 50 ms of GPU time)
  --mode <MODE>                baseline (default), optimized (tuned config from cache), fixed
  --config <V:B:P>             benchmark an explicit configuration, e.g. tiled:256:16
  --sweep                      benchmark every feasible configuration (with speedup column)
  --energy                     also measure energy per run via NVML
  --e2e                        also measure end-to-end latency incl. host<->device copies
  --reference                  also time the cuBLAS / CUB / Thrust equivalent
  --no-validate                skip the CPU correctness check

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux benchmark --kernel matmul --size 2048
  $ gpux benchmark --all --iterations 100
  $ gpux benchmark --kernel reduction --sweep
  $ gpux benchmark --kernel matmul --mode optimized --reference --e2e
  $ gpux benchmark --kernel saxpy --format csv
```

## gpux autotune

```
gpux autotune - Search kernel configurations (always runs a fresh search)

Usage: gpux autotune [--kernel K | --all] [--size N] [--strategy S] [--mode M]
Aliases: tune

Options:
  --kernel <NAME[,NAME]>       kernel(s): matmul, reduction, transpose, saxpy, histogram, scan
  --all                        run every kernel
  --size <N>                   problem size (e.g. 2048, 16M, 2^24); see 'gpux list'
  --seed <N>                   random seed for reproducible inputs (default 42)
  --format <FMT>               output format: table, json, csv
  --strategy <S>               adaptive (default), exhaustive, random, fixed, adaptive-nohalving, adaptive-nomodel
  --mode <M>                   objective: performance (default), energy, balanced (EDP), thermal
  --budget <N>                 configurations to evaluate (default: ~sqrt(feasible)+2)
  --iterations <N>             runs for the final independent measurement (default 30)
  --no-cache                   do not store the decision in the tuning cache
  --verbose                    also list infeasible configurations

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux autotune --kernel matmul --size 2048
  $ gpux autotune --kernel reduction --strategy exhaustive
  $ gpux autotune --all --mode energy
```

## gpux optimize

```
gpux optimize - Select the best configuration, reusing and re-verifying cached decisions

Usage: gpux optimize [--kernel K | --all] [--size N] [--mode M] [--retune]
Aliases: opt

Options:
  --kernel <NAME[,NAME]>       kernel(s): matmul, reduction, transpose, saxpy, histogram, scan
  --all                        run every kernel
  --size <N>                   problem size (e.g. 2048, 16M, 2^24); see 'gpux list'
  --seed <N>                   random seed for reproducible inputs (default 42)
  --format <FMT>               output format: table, json, csv
  --strategy <S>               adaptive (default), exhaustive, random, fixed, adaptive-nohalving, adaptive-nomodel
  --mode <M>                   objective: performance (default), energy, balanced (EDP), thermal
  --budget <N>                 configurations to evaluate (default: ~sqrt(feasible)+2)
  --iterations <N>             runs for the final independent measurement (default 30)
  --no-cache                   do not store the decision in the tuning cache
  --verbose                    also list infeasible configurations
  --retune                     ignore the cache and search again
  --max-age <DAYS>             retune if the cached decision is older (default 30)

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux optimize --kernel matmul
  $ gpux optimize --all --mode balanced
  $ gpux optimize --kernel scan --retune
```

## gpux compare

```
gpux compare - Before/after comparison: baseline vs GPUX-selected configuration

Usage: gpux compare [--kernel K | --all] [--size N] [--energy] [--reference] [--format F]

Options:
  --kernel <NAME[,NAME]>       kernel(s): matmul, reduction, transpose, saxpy, histogram, scan
  --all                        run every kernel
  --size <N>                   problem size (e.g. 2048, 16M, 2^24); see 'gpux list'
  --seed <N>                   random seed for reproducible inputs (default 42)
  --format <FMT>               table (default), json, csv, markdown
  --rounds <N>                 interleaved measurement rounds (default 6)
  --iterations <N>             runs per configuration per round (default 10)
  --after <V:B:P>              compare the baseline against this configuration
  --energy                     also compare energy per run (NVML)
  --reference                  also show the cuBLAS / CUB / Thrust time
  --visual                     show latency bars (default in table mode)

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux compare --kernel matmul --size 2048
  $ gpux compare --all --visual
  $ gpux compare --all --format markdown
  $ gpux compare --kernel matmul --energy --reference
```

## gpux memory

```
gpux memory - VRAM analysis, allocator and transfer benchmarks, out-of-core streaming

Usage: gpux memory [--analyze] [--pool] [--benchmark] [--stream --size 12GB | --file PATH]

Options:
  --analyze                    VRAM / host memory analysis (default)
  --pool                       allocator benchmark: cudaMalloc vs GPUX pool vs cudaMallocAsync
  --benchmark                  host<->device and device<->device bandwidth
  --stream                     out-of-core processing of a dataset larger than VRAM
  --file <PATH>                stream this file instead of synthetic data
  --size <BYTES>               dataset size for --stream (e.g. 12GB), transfer size for --benchmark
  --chunk <BYTES>              chunk size (default: auto from free VRAM)
  --streams <N>                pipeline depth / CUDA streams (default 3)
  --pageable                   use pageable instead of pinned staging buffers
  --compare                    compare synchronous baseline vs pipelined streaming
  --no-verify                  skip CPU verification of the histogram
  --ops <N>                    operations for --pool (default 2000)
  --iterations <N>             repetitions for --benchmark (default 10)
  --seed <N>                   random seed
  --format <FMT>               table or json (analysis)

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux memory
  $ gpux memory --benchmark
  $ gpux memory --pool
  $ gpux memory --stream --size 12GB
  $ gpux memory --stream --size 8GB --compare
  $ gpux memory --file D:\data\big.bin --streams 4
```

## gpux heatmap

```
gpux heatmap - GitHub-style activity, telemetry, speedup and occupancy heatmaps

Usage: gpux heatmap --type activity|utilization|temperature|speedup|occupancy

Options:
  --type <T>                   activity (default), utilization, temperature, speedup, occupancy
  --days <N>                   days shown in the activity calendar (default 365)
  --kernel <K>                 kernel for speedup / occupancy maps (default matmul)
  --size <N>                   problem size for the occupancy map
  --samples <N>                telemetry samples shown (default 600)
  --live                       sample and redraw continuously (utilization / temperature)
  --interval <MS>              sampling interval for --live (default 1000)

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux heatmap
  $ gpux heatmap --type activity --days 365
  $ gpux heatmap --type utilization --live
  $ gpux heatmap --type temperature
  $ gpux heatmap --type speedup --kernel matmul
  $ gpux heatmap --type occupancy --kernel reduction
```

## gpux history

```
gpux history - Recorded experiments (benchmarks, tuning, comparisons, streaming)

Usage: gpux history [--days N] [--limit N]

Options:
  --type <T>                   only records of this type (benchmark, sweep, autotune, compare, stream, thermal)
  --kernel <K>                 only this kernel
  --days <N>                   only the last N days
  --limit <N>                  show at most N records (default 25)
  --format <FMT>               table or json

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux history
  $ gpux history --days 365 --type compare
```

## gpux report

```
gpux report - Export recorded measurements as CSV, JSON, Markdown or LaTeX

Usage: gpux report --format csv [--out FILE]

Options:
  --type <T>                   only records of this type (benchmark, sweep, autotune, compare, stream, thermal)
  --kernel <K>                 only this kernel
  --days <N>                   only the last N days
  --format <FMT>               markdown (default), csv, json, latex
  --out <FILE>                 write to a file instead of stdout

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux report --format csv --out results.csv
  $ gpux report --format latex --type compare
```

## gpux research

```
gpux research - Reproducible experiments: strategy comparison, ablation, validation

Usage: gpux research <run|ablation|validate|env> [--kernel K | --all] [--sizes A,B] [--repeats R] [--out DIR]

Options:
  --kernel <K[,K]>             kernels (default: all)
  --all                        all kernels
  --sizes <A,B,..>             sizes to test (default: three per kernel)
  --repeats <R>                independent repetitions (default 3)
  --strategies <S,..>          strategies to compare (default depends on subcommand)
  --iterations <N>             final measurement runs per strategy (default 30)
  --seed <N>                   base random seed (default 42)
  --out <DIR>                  output directory (default ./gpux-results/<timestamp>)

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux research validate
  $ gpux research run --kernel matmul,reduction --repeats 5
  $ gpux research ablation --kernel reduction --sizes 16M,64M
  $ gpux research env > environment.json
```

## gpux config

```
gpux config - Show data locations and environment variables

Usage: gpux config [--show]

Options:
  --show                       show configuration (default)
  --format <FMT>               table or json

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux config --show
```

## gpux cache

```
gpux cache - List or clear cached tuning decisions

Usage: gpux cache [--list | --clear]

Options:
  --list                       list cached decisions (default)
  --clear                      delete the tuning cache
  --format <FMT>               table or json

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux cache --list
  $ gpux cache --clear
```

## gpux reset

```
gpux reset - Delete GPUX cache, history and telemetry (never touches GPU settings)

Usage: gpux reset [--yes]

Options:
  --yes                        do not ask for confirmation

Global options:
  --device <N>                 CUDA device index (default 0, or $GPUX_DEVICE)
  --no-color                   disable ANSI colours (also: NO_COLOR env)
  --ascii                      ASCII-only output, no Unicode glyphs (also: GPUX_ASCII env)
  --quiet                      suppress progress messages on stderr
  --help                       show help for this command

Examples:
  $ gpux reset --yes
```
