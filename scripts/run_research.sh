#!/usr/bin/env bash
# Runs the core research workflow (research/README.md steps 1-5). Usage: scripts/run_research.sh [gpux-binary] [repeats]
set -euo pipefail
GPUX="${1:-gpux}"; REPEATS="${2:-5}"
OUT="research/results/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
"$GPUX" research env > "$OUT/environment.json"
"$GPUX" doctor
"$GPUX" research validate
"$GPUX" research run --all --repeats "$REPEATS" --out "$OUT/main"
"$GPUX" research ablation --all --repeats "$REPEATS" --out "$OUT/ablation"
"$GPUX" compare --all --reference --format csv > "$OUT/compare.csv"
echo "Results written to $OUT"
