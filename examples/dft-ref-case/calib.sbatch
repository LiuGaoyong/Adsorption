#!/bin/bash
#SBATCH --job-name=relax-calib
#SBATCH --partition=hfacnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=calib-%j.out
# Re-relax the perturbed copies written by `calibrate_tau.py perturb`, for
# every case, with the settings of the case. Submit from this directory.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export LANG=C LC_ALL=C PYTHONUNBUFFERED=1
export PATH="$HOME/.pixi/envs/graphatoms/bin:$HOME/.pixi/bin:$PATH"
export MPLCONFIGDIR="$HOME/.cache/matplotlib"
ADS_SRC="${ADS_SRC:-$HOME/Adsorption/src}"
[ -d "$ADS_SRC/adsorption" ] && export PYTHONPATH="$ADS_SRC${PYTHONPATH:+:$PYTHONPATH}"
CPUS_PER_ACTOR="${CPUS_PER_ACTOR:-4}"
ACTORS="${ACTORS:-$(( ${SLURM_CPUS_PER_TASK:-128} / CPUS_PER_ACTOR ))}"
echo "host=$(hostname) actors=$ACTORS cpus_per_actor=$CPUS_PER_ACTOR"
export RAY_AUTH_MODE=disabled
ray start --head --num-cpus="${SLURM_CPUS_PER_TASK:-128}" \
    --include-dashboard=false --disable-usage-stats >/dev/null
trap 'ray stop --force >/dev/null 2>&1' EXIT
for case in */; do
    case="${case%/}"
    xyz="$case/calib/perturbed.xyz"
    [ -s "$xyz" ] || continue
    echo "== $xyz  $(date '+%F %T')"
    adsorption-relax run "$xyz" --config "$case/calib/relax.yaml" \
        --out "$case/calib/relaxed" \
        --engine ray --n-jobs "$ACTORS" --cpus-per-actor "$CPUS_PER_ACTOR" \
        --ray-address auto </dev/null 2> >(grep -v -E 'GOAWAY|^$' >&2)
done
echo "done $(date '+%F %T')"
