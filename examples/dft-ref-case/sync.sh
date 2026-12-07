#!/usr/bin/env bash
# Move the reference cases between this machine and the cluster, and submit
# their relaxations there.
#
#   ./sync.sh push                     # inputs of every case + src/ -> cluster
#   ./sync.sh submit manual            # STAGE=manual for the cases with manual.xyz
#   ./sync.sh submit sweep "g00100 g00300"   # selected rungs, every case
#   ./sync.sh submit sweep             # every rung
#   ./sync.sh submit ablation          # Cu211__CO only (Lennard-Jones pre-relaxation)
#   ./sync.sh status                   # squeue and finished campaigns per case
#   ./sync.sh pull                     # records, summaries, logs <- cluster
#   PULL_XYZ=1 ./sync.sh pull          # also relaxed.xyz (large)
#
#   REMOTE       ssh host alias                (default SCNetHPC-HF)
#   REMOTE_DIR   this directory there          (default ~/Adsorption/examples/dft-ref-case)
#   REMOTE_SRC   src/ of the checkout there    (default ~/Adsorption/src)
#   CASES        cases to act on               (default: every case directory)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE="${REMOTE:-SCNetHPC-HF}"
REMOTE_DIR="${REMOTE_DIR:-~/Adsorption/examples/dft-ref-case}"
REMOTE_SRC="${REMOTE_SRC:-~/Adsorption/src}"
if [ -z "${CASES:-}" ]; then
    CASES="$(cd "$HERE" && ls -d */ | tr -d / | grep -v -E '^(benchmark|__pycache__)$' | tr '\n' ' ')"
fi

remote() { ssh "$REMOTE" "export LANG=C LC_ALL=C; $*" 2> >(grep -v -E 'perl|LANGUAGE|LC_ALL|LANG =|supported|standard locale' >&2); }

case "${1:-}" in
    push)
        list="$(mktemp)"
        trap 'rm -f "$list"' EXIT
        {
            for f in README.md placements.txt build_refs.py cluster.env; do
                [ -f "$HERE/$f" ] && echo "$f"
            done
            for case in $CASES; do
                for f in README.md relax.yaml relax.sbatch recall.sh reference.yaml \
                         substrate.xyz sites.yaml manual.xyz; do
                    [ -f "$HERE/$case/$f" ] && echo "$case/$f"
                done
                (cd "$HERE" && find "$case/runs" -name accepted.xyz -path '*/results/*' | sort)
            done
        } > "$list"
        remote "mkdir -p $REMOTE_DIR"
        rsync -az --files-from="$list" "$HERE/" "$REMOTE:$REMOTE_DIR/"
        echo "pushed $(wc -l < "$list" | tr -d ' ') files to $REMOTE:$REMOTE_DIR"
        rsync -az --delete --exclude '__pycache__/' \
            "$HERE/../../src/adsorption/" "$REMOTE:$REMOTE_SRC/adsorption/"
        echo "pushed src/adsorption to $REMOTE:$REMOTE_SRC"
        ;;
    submit)
        stage="${2:-all}"
        rungs="${3:-}"
        for case in $CASES; do
            if [ "$stage" = manual ] && [ ! -f "$HERE/$case/manual.xyz" ]; then
                echo "$case: no manual.xyz, skipped"
                continue
            fi
            if [ "$stage" = ablation ] && ! grep -q 'STAGE" = ablation' "$HERE/$case/relax.sbatch"; then
                echo "$case: no ablation, skipped"
                continue
            fi
            out="$(remote "cd $REMOTE_DIR/$case && STAGE=$stage RUNGS='$rungs' sbatch relax.sbatch")"
            echo "$out  <- $case (STAGE=$stage${rungs:+ RUNGS=\"$rungs\"})"
        done
        ;;
    status)
        remote "squeue -u \$USER -o '%.10i %.12P %.28j %.2t %.10M %R'"
        echo "--- finished campaigns (relax_summary.json / accepted.xyz)"
        remote "cd $REMOTE_DIR && for c in $CASES; do \
            n=\$(find \$c/runs -name relax_summary.json 2>/dev/null | wc -l); \
            m=\$(find \$c/runs -name accepted.xyz 2>/dev/null | wc -l); \
            man=\$([ -f \$c/manual-relaxed/relax_summary.json ] && echo done || echo -); \
            printf '%-24s manual=%-5s sweep=%s/%s\n' \$c \$man \$n \$m; done"
        ;;
    pull)
        names="-name relax_summary.json -o -name relax.jsonl -o -name references.json \
               -o -name 'relax-*.out' -o -path '*/analysis/*'"
        [ "${PULL_XYZ:-0}" = 1 ] && names="$names -o -name relaxed.xyz"
        remote "cd $REMOTE_DIR && find $CASES -type f \\( $names \\) -print0 \
            | tar czf - --null -T - 2>/dev/null || true" | tar xzf - -C "$HERE"
        echo "pulled into $HERE"
        ;;
    *)
        echo "usage: $0 {push|submit [manual|sweep|ablation|all] [RUNGS]|status|pull}" >&2
        exit 2
        ;;
esac
