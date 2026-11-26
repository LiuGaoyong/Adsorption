#!/bin/bash
#SBATCH --job-name=ads-bench
#SBATCH --partition=hfacnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --output=bench-%j.out
#SBATCH --error=bench-%j.err
# Parallel-efficiency benchmark of `adsorption-relax run` on one node.
#
# Every entry of MATRIX is "<engine>:<threads>"; the run gets CPUS/threads
# workers (Ray actors or joblib processes) with that many Torch threads each,
# so each configuration uses the whole node. The configurations run one after
# the other on the same node and relax the same frames, so their wall times
# are comparable. Each one writes results/<engine>-c<threads>/.
#
#   cd examples/dft-ref-case/benchmark && sbatch bench.sbatch
#   MATRIX="ray:1 joblib:1" STOP=128 RESULTS=results-smoke sbatch bench.sbatch
#   XYZ=../Pt111__C6H6/runs/deterministic/g10000/results/accepted.xyz sbatch bench.sbatch
#   FORCE=1 sbatch bench.sbatch                  # redo finished configurations
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export LANG=C LC_ALL=C PYTHONUNBUFFERED=1
export PATH="$HOME/.pixi/envs/graphatoms/bin:$HOME/.pixi/bin:$PATH"
# The checkout synced by sync.sh shadows the installed package when present,
# so a change to the engines can be measured without reinstalling.
ADS_SRC="${ADS_SRC:-$HOME/Adsorption/src}"
[ -d "$ADS_SRC/adsorption" ] && export PYTHONPATH="$ADS_SRC${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$HOME/.cache/matplotlib"   # persistent: the font cache is built once
mkdir -p "$MPLCONFIGDIR"

XYZ="${XYZ:-../Cu211__CO/runs/deterministic/g10000/results/accepted.xyz}"
MATRIX="${MATRIX:-ray:1 joblib:1 ray:2 joblib:2 ray:4 joblib:4 ray:8 joblib:8 ray:16 joblib:16}"
CPUS="${CPUS:-${SLURM_CPUS_PER_TASK:-128}}"
RESULTS="${RESULTS:-results}"
STOP="${STOP:-}"            # relax only the first STOP frames (smoke test)
FORCE="${FORCE:-0}"
mkdir -p "$RESULTS"

[ -s "$XYZ" ] || { echo "no input: $XYZ" >&2; exit 1; }
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} cpus=$CPUS xyz=$XYZ"
echo "matrix: $MATRIX"
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|NUMA node\(s\)"
free -g | head -2
echo "adsorption-relax=$(command -v adsorption-relax)"
python - <<'PY'
from importlib.metadata import version
import adsorption
print(f"  adsorption from {adsorption.__file__}")
for name in ("adsorption", "ase", "joblib", "nequip", "numpy", "ray", "torch"):
    print(f"  {name}={version(name)}")
PY
python -c "import json;print(json.dumps({'cpus':int('$CPUS'),'host':'$(hostname)','job':'${SLURM_JOB_ID:-}','xyz':'$XYZ','stop':'$STOP'}))" > "$RESULTS/node.json"

# Memory and load every 30 s, for the footprint of CPUS worker processes.
MEM_LOG="$RESULTS/mem.log"
echo -e "epoch\tused_mb\tavail_mb\tload1" >> "$MEM_LOG"
(
    while true; do
        printf '%s\t%s\t%s\n' "$(date +%s)" \
            "$(free -m | awk '/Mem:/{print $3 "\t" $7}')" \
            "$(cut -d' ' -f1 /proc/loadavg)" >> "$MEM_LOG"
        sleep 30
    done
) &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

TIMELINE="$RESULTS/timeline.tsv"
[ -s "$TIMELINE" ] || echo -e "config\tengine\tthreads\tn_jobs\tstart\tend\texit" >> "$TIMELINE"

for entry in $MATRIX; do
    engine="${entry%%:*}"
    threads="${entry##*:}"
    n_jobs=$(( CPUS / threads ))
    name="$engine-c$threads"
    out="$RESULTS/$name"
    if [ -f "$out/relax_summary.json" ] && [ "$FORCE" != 1 ]; then
        echo "skip $name: $out/relax_summary.json exists"
        continue
    fi
    rm -rf "$out"
    mkdir -p "$out"
    extra=()
    case "$engine" in
        ray)    extra=(--engine ray --n-jobs "$n_jobs" --cpus-per-actor "$threads") ;;
        joblib) extra=(--engine joblib --n-jobs "$n_jobs" --threads-per-worker "$threads") ;;
        *)      echo "unknown engine in MATRIX: $entry" >&2; continue ;;
    esac
    [ -n "$STOP" ] && extra+=(--stop "$STOP")
    echo
    echo "=== $name: n_jobs=$n_jobs threads=$threads  $(date '+%F %T')"
    start=$(date +%s)
    adsorption-relax run "$XYZ" --config relax.yaml --out "$out" --no-resume \
        "${extra[@]}" </dev/null > "$out/run.log" 2>&1
    status=$?
    end=$(date +%s)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$name" "$engine" "$threads" "$n_jobs" "$start" "$end" "$status" >> "$TIMELINE"
    echo "--- exit=$status wall=$((end - start))s"
    grep -E "^(relaxed=|engine=)" "$out/run.log" || tail -5 "$out/run.log"
done
echo
echo "done $(date '+%F %T')"
