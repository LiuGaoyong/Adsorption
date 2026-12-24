# Gallery & DFT Reference Workflows

## Shared Gallery Drivers (`0-SingleSite`, `1-MultiSite`, `2-FlexibleAdsorbate`)

All three gallery families share unified tooling in `examples/_shared/` and
`examples/build_cases.py`:

- Each family defines a `manifest.yaml` and `run.template.yaml`.
- `examples/build_cases.py` deep-merges the manifest, template, and optional
  overlays into one git-ignored `run.yaml` per case.
- `examples/density-tiers/run.tier{1..5}.yaml` provide five sampling-density
  overlays (from 600 to 200,000 candidates per site and conformer).

```bash
# Run all 96 single-site cases at density tier 2 in a single Python process
BATCH_DRIVER=1 OVERLAY=$PWD/examples/density-tiers/run.tier2.yaml \
    N_JOBS=8 examples/0-SingleSite/run_all.sh

# Plot four-view diagnostics for a single multi-site system
python examples/1-MultiSite/plot_sites.py --only S2-Cu111
```

Relax any gallery output using the shared `examples/relax.yaml` template:

```bash
adsorption-relax run examples/1-MultiSite/S2-Cu111/results/accepted.xyz \
    --config examples/relax.yaml
```

## Published DFT Reference Suite (`examples/dft-ref-case/`)

`examples/dft-ref-case/` reconstructs seven literature adsorption benchmarks:

- Formic acid (`HCOOH`) and ethyl formate on `CaO(001)`
- Benzene (`C6H6`) on `Pt(111)`, `Pd(111)`, and `Cu(111)`
- `1`-hexene on `Pd(111)`
- `CO` on stepped `Cu(211)`

Workflow summary:

1. Generate deterministic and equal-budget random placements locally via
   `python examples/dft-ref-case/build_refs.py build`.
2. Edit `examples/dft-ref-case/cluster.env` (and matching `#SBATCH` directives)
   for your HPC cluster, then sync and submit `relax.sbatch`.
3. Optionally calibrate basin distance/energy tolerances (`tau_f`, `tau_e`) via
   `calibrate_tau.py perturb | merge | scan`.
4. Summarize basin recall and published structure recovery via each case's
   `recall.sh` (`adsorption-relax recall`).

!!! note "Cluster scripts are HPC-targeted"
    Default Slurm scripts under `examples/dft-ref-case/` target an exclusive
    128-CPU HPC partition; adapt `cluster.env` and `#SBATCH` headers before
    submitting on another cluster.
