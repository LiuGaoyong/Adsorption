#!/usr/bin/env bash
# Shared driver of examples/{0-SingleSite,1-MultiSite,2-FlexibleAdsorbate}/run_all.sh.
#
#   examples/_shared/run_all.sh <family directory>
#
# Renders one run.yaml per case with examples/build_cases.py, then runs every
# <family>/<site or system>/<adsorbate>/run.yaml with the Hydra entry point
# (or, with BATCH_DRIVER=1, with examples/run_cases.py in one process).
#
# Environment:
#   RUNNER             entry point per case            (default adsorption-run)
#   SKIP_EXISTING      1: skip cases with results/summary.json
#   START, STOP        candidate window, passed to every case
#   N_JOBS             parallel.n_jobs override
#   CONTINUE_ON_ERROR  1: keep going after a failed case
#   BATCH_DRIVER       1: run all cases in one Python process (run_cases.py)
#   PYTHON             interpreter for build_cases.py / run_cases.py
#                      (default: <repo>/.venv/bin/python, else python3)
#   MPLCONFIGDIR       matplotlib cache (default ${TMPDIR:-/tmp}/adsorption-matplotlib)
#   TEMPLATE           base template (default <family>/run.template.yaml); a
#                      density-tiers overlay given here is laid over the default
#   OVERLAY            optional overlay laid over TEMPLATE, e.g.
#                      examples/density-tiers/run.tier2.yaml
#   MANIFEST           case manifest (default <family>/manifest.yaml)
#   GENERATE_CASES     0: reuse the run.yaml files already rendered
set -euo pipefail

if [[ $# -lt 1 || ! -d "$1" ]]; then
    echo "usage: $0 <family directory>" >&2
    exit 2
fi
HERE="$(cd "$1" && pwd)"
SHARED="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXAMPLES="$(dirname "$SHARED")"
REPO="$(dirname "$EXAMPLES")"

RUNNER="${RUNNER:-adsorption-run}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
START="${START:-}"
STOP="${STOP:-}"
N_JOBS="${N_JOBS:-}"
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
BATCH_DRIVER="${BATCH_DRIVER:-0}"

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    if [[ -x "$REPO/.venv/bin/python" ]]; then
        PYTHON="$REPO/.venv/bin/python"
    else
        PYTHON="python3"
    fi
fi
MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/adsorption-matplotlib}"
export MPLCONFIGDIR
mkdir -p "$MPLCONFIGDIR"

# A relative path is taken from the current directory when the file exists
# there, otherwise from the family directory.
resolve() {
    local path="$1"
    if [[ "$path" != /* && ! -f "$path" ]]; then
        path="$HERE/$path"
    fi
    printf '%s\n' "$path"
}

TEMPLATE="$(resolve "${TEMPLATE:-run.template.yaml}")"
MANIFEST="$(resolve "${MANIFEST:-manifest.yaml}")"
OVERLAY="${OVERLAY:-}"
if [[ -n "$OVERLAY" ]]; then
    OVERLAY="$(resolve "$OVERLAY")"
fi
GENERATE_CASES="${GENERATE_CASES:-1}"
BUILD="$EXAMPLES/build_cases.py"
OVERRIDES=""
if [[ -n "$START" ]]; then OVERRIDES="$OVERRIDES start=$START"; fi
if [[ -n "$STOP" ]]; then OVERRIDES="$OVERRIDES stop=$STOP"; fi
if [[ -n "$N_JOBS" ]]; then OVERRIDES="$OVERRIDES parallel.n_jobs=$N_JOBS"; fi

if [[ "$GENERATE_CASES" == "1" ]]; then
    build_args=("$MANIFEST" "$TEMPLATE" --root "$HERE")
    if [[ -n "$OVERLAY" ]]; then build_args+=(--overlay "$OVERLAY"); fi
    "$PYTHON" "$BUILD" "${build_args[@]}"
fi

if [[ "$BATCH_DRIVER" == "1" ]]; then
    export START STOP N_JOBS CONTINUE_ON_ERROR
    "$PYTHON" "$EXAMPLES/run_cases.py" "$HERE"
    exit $?
fi

for group_dir in "$HERE"/*/; do
    for ads_dir in "$group_dir"/*/; do
        [[ -f "$ads_dir/run.yaml" ]] || continue
        if [[ "$SKIP_EXISTING" == "1" && -f "$ads_dir/results/summary.json" ]]; then
            continue
        fi
        echo "=== $(basename "$group_dir") / $(basename "$ads_dir") ==="
        if ! (
            cd "$ads_dir"
            "$RUNNER" --config-path "$ads_dir" --config-name run $OVERRIDES
        ); then
            echo "FAILED: $(basename "$group_dir") / $(basename "$ads_dir")" >&2
            if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then
                exit 1
            fi
        fi
    done
done
