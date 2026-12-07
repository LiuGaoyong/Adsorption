#!/usr/bin/env bash
# Move the benchmark between this machine and the cluster.
#
#   ./sync.sh push     # inputs of the case and this directory -> cluster
#   ./sync.sh pull     # summaries, records, logs (not relaxed.xyz) <- cluster
#   ./sync.sh status   # squeue and the timeline of the running benchmark
#
#   REMOTE       ssh host alias                (default SCNetHPC-HF)
#   REMOTE_DIR   dft-ref-case directory there  (default ~/Adsorption/examples/dft-ref-case)
#   REMOTE_SRC   src/ of the checkout there    (default ~/Adsorption/src)
#   CASE         case whose placements are pushed (default Cu211__CO)
#   RUNG         campaign pushed with the case   (default deterministic/g10000)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"                       # examples/dft-ref-case
REMOTE="${REMOTE:-SCNetHPC-HF}"
REMOTE_DIR="${REMOTE_DIR:-~/Adsorption/examples/dft-ref-case}"
REMOTE_SRC="${REMOTE_SRC:-~/Adsorption/src}"
CASE="${CASE:-Cu211__CO}"
RUNG="${RUNG:-deterministic/g10000}"
NAME="$(basename "$HERE")"

case "${1:-}" in
    push)
        # Only what the benchmark reads: the case inputs, one accepted.xyz
        # and the files of this directory. --files-from keeps the relative
        # paths; results are never pushed.
        list="$(mktemp)"
        trap 'rm -f "$list"' EXIT
        {
            for f in README.md relax.yaml substrate.xyz sites.yaml reference.yaml manual.xyz; do
                [ -f "$ROOT/$CASE/$f" ] && echo "$CASE/$f"
            done
            echo "$CASE/runs/$RUNG/results/accepted.xyz"
            echo "cluster.env"   # sourced by bench.sbatch
            for f in "$HERE"/*; do
                case "$(basename "$f")" in
                    results*|__pycache__|bench-*.out|bench-*.err) ;;
                    *) echo "$NAME/$(basename "$f")" ;;
                esac
            done
        } > "$list"
        [ -s "$ROOT/$CASE/runs/$RUNG/results/accepted.xyz" ] \
            || { echo "missing $CASE/runs/$RUNG/results/accepted.xyz; run build_refs.py run" >&2; exit 1; }
        ssh "$REMOTE" "mkdir -p $REMOTE_DIR"
        rsync -az --files-from="$list" "$ROOT/" "$REMOTE:$REMOTE_DIR/"
        echo "pushed $(wc -l < "$list" | tr -d ' ') files to $REMOTE:$REMOTE_DIR"
        # The package source, which bench.sbatch puts on PYTHONPATH.
        rsync -az --delete --exclude '__pycache__/' \
            "$ROOT/../../src/adsorption/" "$REMOTE:$REMOTE_SRC/adsorption/"
        echo "pushed src/adsorption to $REMOTE:$REMOTE_SRC"
        ;;
    pull)
        # relaxed.xyz is left on the cluster; the report needs the records.
        ssh "$REMOTE" "cd $REMOTE_DIR/$NAME && find . -type f \\( \
            -name relax_summary.json -o -name relax.jsonl -o -name run.log \
            -o -name timeline.tsv -o -name mem.log -o -name node.json \
            -o -name 'bench-*.out' -o -name 'bench-*.err' \\) -print0 \
            | tar czf - --null -T - 2>/dev/null || true" | tar xzf - -C "$HERE"
        echo "pulled into $HERE"
        ;;
    status)
        ssh "$REMOTE" "squeue -u \$USER -o '%.10i %.12P %.12j %.2t %.10M %R'; \
            for t in $REMOTE_DIR/$NAME/results*/timeline.tsv; do \
                [ -f \"\$t\" ] && { echo \"--- \$t\"; column -t \"\$t\"; }; done" 2>/dev/null
        ;;
    *)
        echo "usage: $0 {push|pull|status}" >&2
        exit 2
        ;;
esac
