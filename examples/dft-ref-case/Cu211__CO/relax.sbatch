#!/bin/bash
#SBATCH --job-name=relax-Cu211__CO
#SBATCH --partition=hfacnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --time=48:00:00
#SBATCH --output=relax-%j.out
# Relax the placements of this case with the potential of relax.yaml.
# Written for SCNetHPC-HF (128 CPUs per node, the `graphatoms` pixi
# environment); adapt the partition, the environment and the CPU count
# elsewhere. One `adsorption-relax run` per campaign (arm, seed, rung);
# every run resumes if the job is submitted again.
#
# Ray actors with CPUS_PER_ACTOR CPUs (and Torch threads) each; see
# ../benchmark/README.md for why four: 2 to 4 give the most frames per
# node-hour, and 32 actors start in about 30 s, which the many small
# campaigns pay on every run.
#
#   STAGE=manual sbatch relax.sbatch            # the gate of the potential
#   STAGE=sweep RUNGS="g00100 g00300" sbatch relax.sbatch
#   sbatch relax.sbatch                         # everything
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"   # submit from the case folder
export LANG=C LC_ALL=C PYTHONUNBUFFERED=1
export PATH="$HOME/.pixi/envs/graphatoms/bin:$HOME/.pixi/bin:$PATH"
export MPLCONFIGDIR="$HOME/.cache/matplotlib"
# A synced checkout shadows the installed package when it is present.
ADS_SRC="${ADS_SRC:-$HOME/Adsorption/src}"
[ -d "$ADS_SRC/adsorption" ] && export PYTHONPATH="$ADS_SRC${PYTHONPATH:+:$PYTHONPATH}"
CPUS_PER_ACTOR="${CPUS_PER_ACTOR:-4}"
ACTORS="${ACTORS:-$(( ${SLURM_CPUS_PER_TASK:-128} / CPUS_PER_ACTOR ))}"
STAGE="${STAGE:-all}"   # manual | sweep | ablation | all
RUNGS="${RUNGS:-}"      # rungs to relax, e.g. "g00100 g00300"; empty: all
echo "host=$(hostname) actors=$ACTORS cpus_per_actor=$CPUS_PER_ACTOR stage=$STAGE"

# One Ray instance for the whole job: every campaign connects to it instead
# of starting its own, which took about a minute each time.
export RAY_AUTH_MODE=disabled
ray start --head --num-cpus="${SLURM_CPUS_PER_TASK:-128}" \
    --include-dashboard=false --disable-usage-stats >/dev/null
trap 'ray stop --force >/dev/null 2>&1' EXIT

relax() {  # relax <extxyz> <output directory> [extra options]
    local xyz="$1" out="$2"
    shift 2
    [ -s "$xyz" ] || return 0   # a campaign that accepted nothing
    echo "== $xyz -> $out  $(date '+%F %T')"
    adsorption-relax run "$xyz" --config relax.yaml --out "$out" \
        --engine ray --n-jobs "$ACTORS" --cpus-per-actor "$CPUS_PER_ACTOR" \
        --ray-address auto "$@" </dev/null 2> >(grep -v -E 'GOAWAY|^$' >&2)
}

campaigns() {  # accepted.xyz of the selected rungs, the smallest rung first
    local xyz rung
    find runs -name accepted.xyz | awk -F/ '{print $(NF-2) "\t" $0}' \
        | sort | cut -f2 | while read -r xyz; do
        rung="$(basename "$(dirname "$(dirname "$xyz")")")"
        if [ -z "$RUNGS" ] || [[ " $RUNGS " == *" $rung "* ]]; then
            echo "$xyz"
        fi
    done
}

# Hand-placed starts in the manner of the paper. They are also the gate of
# the potential: check them before the sweep below is trusted.
if [ "$STAGE" = manual ] || [ "$STAGE" = all ]; then
    relax manual.xyz manual-relaxed
fi

# The two arms: runs/deterministic/<rung> and runs/random/s<seed>/<rung>.
if [ "$STAGE" = sweep ] || [ "$STAGE" = all ]; then
    campaigns | while read -r xyz; do
        relax "$xyz" "$(dirname "$(dirname "$xyz")")/relaxed"
    done
fi

# Ablation: the same placements with the Lennard-Jones pre-relaxation
# (substrate fixed, rigid adsorbate) before the potential.
if [ "$STAGE" = ablation ] || [ "$STAGE" = all ]; then
    campaigns | while read -r xyz; do
        relax "$xyz" "$(dirname "$(dirname "$xyz")")/relaxed-lj" --lj-prerelax
    done
fi
