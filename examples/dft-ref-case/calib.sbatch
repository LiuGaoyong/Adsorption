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
# PATH, PYTHONPATH, MPLCONFIGDIR, CPUS_PER_ACTOR, NODE_CPUS: cluster.env
# (the #SBATCH lines above are kept in sync with it by hand).
source ./cluster.env
ACTORS="${ACTORS:-$(( NODE_CPUS / CPUS_PER_ACTOR ))}"
echo "host=$(hostname) actors=$ACTORS cpus_per_actor=$CPUS_PER_ACTOR"
export RAY_AUTH_MODE=disabled
ray start --head --num-cpus="$NODE_CPUS" \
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
