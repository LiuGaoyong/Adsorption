#!/usr/bin/env bash
# Run every flexible-adsorbate system/adsorbate example with the Hydra entry point.
# Thin wrapper: the logic and the environment variables (RUNNER,
# SKIP_EXISTING, START, STOP, N_JOBS, CONTINUE_ON_ERROR, BATCH_DRIVER, PYTHON,
# MPLCONFIGDIR, TEMPLATE, OVERLAY, MANIFEST, GENERATE_CASES) live in
# ../_shared/run_all.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/../_shared/run_all.sh" "$HERE" "$@"
