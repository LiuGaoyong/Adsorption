# CLI & Campaign Runner

`adsorption` ships three command-line entry points configured in
`pyproject.toml`:

| Command | Entry Point | Purpose |
| --- | --- | --- |
| `adsorption-run` | `adsorption.runner:run` | Hydra-driven placement, screening, and deduplication campaign |
| `adsorption-relax` | `adsorption.relax.cli:main` | Batch MLIP/ASE relaxation (`run`) and reference basin recall (`recall`) |
| `adsorption-light` | `adsorption.analysis.light:main` | Calculator-free geometric diagnostics on campaign outputs |

## Running a Screening Campaign (`adsorption-run`)

`adsorption-run` reads a single Hydra YAML configuration (defaulting to the
packaged `src/adsorption/runner/run.yaml`) declaring substrate, adsorbate,
sites, sampling protocol, filter chain, storage, budget, and parallel engine:

```bash
adsorption-run                                      # packaged defaults
adsorption-run parallel.n_jobs=4 outputs=./runs/cu  # Hydra overrides
adsorption-run start=1 stop=500 storage.xyz=true    # slice & write accepted.xyz
```

Key output files written to `outputs`:

- `records.jsonl`: one JSON line per trial (accepted trials by default,
  configurable via `storage.records`), always ordered by 1-based candidate index
  regardless of the parallel engine.
- `accepted.db`: ASE SQLite database storing surviving structures (adsorbate
  atoms plus substrate metadata by default for compact `O(1)` streaming I/O).
- `accepted.xyz`: self-contained extended-XYZ trajectory (enabled with
  `storage.xyz=true`) carrying `n_substrate`, candidate index, site, and
  conformer metadata for downstream relaxation.
- `summary.json`: campaign totals, per-stage acceptance counts, resolved
  parallel engine, and worker/actor count.

!!! warning "Budget guard"
    `adsorption-run` refuses to start when the enumerated candidate budget
    exceeds `budget.max_candidates`, protecting against accidental Cartesian
    explosions on dense grids.

## Batch Relaxation & Recall (`adsorption-relax`)

Pass `accepted.xyz` directly to `adsorption-relax run` on a workstation or HPC
node (even a separate machine with GPU/MLIP dependencies):

```bash
adsorption-relax run runs/cu/accepted.xyz \
    --out runs/cu/relaxed \
    --calculator nequip --model-path model.nequip.pth \
    --free-layers 2 --engine ray --n-jobs 16 --cpus-per-actor 4
```

Useful options:

- `--start` / `--stop`: split large campaigns into chunks and automatically
  resume from existing `relax.jsonl` entries.
- `--lj-prerelax`: run a fast rigid-body universal Lennard-Jones pre-relaxation
  before invoking the MLIP calculator (recording `lj_energy`, `lj_steps`,
  `lj_converged`, and `lj_shift`).
- `--calculator module:factory`: load any custom ASE calculator factory.

Evaluate basin recall across one or more relaxation runs with
`adsorption-relax recall`:

```bash
adsorption-relax recall \
    --run deterministic/L3=runs/cu/relaxed \
    --references reference.yaml \
    --out runs/cu/analysis
```

## Geometric Diagnostics (`adsorption-light`)

Inspect angular coverage, distance distributions, and filter rejection
breakdowns without evaluating energies:

```bash
adsorption-light runs/cu/records.jsonl --out runs/cu/light_report
```
