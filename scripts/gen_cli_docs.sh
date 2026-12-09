#!/usr/bin/env bash
# Regenerates docs/CLI.md from the built binary's help output.
set -euo pipefail
G="${1:-build/release/gpux}"
{
  echo "# CLI reference"; echo
  echo "Generated from \`gpux help <command>\` (\`scripts/gen_cli_docs.sh\`). Run \`gpux help <command>\` for the version you built."
  for c in info devices doctor status list version monitor thermal dashboard benchmark autotune optimize compare memory heatmap history report research config cache reset; do
    echo; echo "## gpux $c"; echo; echo '```'; NO_COLOR=1 "$G" help "$c" --ascii | tail -n +3; echo '```'
  done
} > docs/CLI.md
