# Adsorption

[![Conda Version](https://img.shields.io/conda/vn/conda-forge/adsorption.svg)](https://anaconda.org/conda-forge/adsorption)
[![Conda Downloads](https://img.shields.io/conda/dn/conda-forge/adsorption.svg)](https://anaconda.org/conda-forge/adsorption)
[![PyPI version](https://img.shields.io/pypi/v/adsorption)](https://pypi.org/project/adsorption/)
[![PyPI Downloads](https://static.pepy.tech/badge/adsorption)](https://pepy.tech/projects/adsorption)

Deterministic generation and geometric/energetic pre-screening of molecular
adsorption configurations on clusters and periodic surfaces, built on
[ASE](https://ase-lib.org).

The package is organised as two processes:

- **A — generation** (`AdsorptionConfigurationGeneratorABC`): a fixed-budget, deterministic
  enumeration of the site `O`, the approach direction `OA` on a deterministic
  near-uniform spherical point set (the spherical Fibonacci lattice by default),
  the molecular orientation on `SO(3)` (Super-Fibonacci quaternions),
  and the anchor distance `d`.
- **B — filtering** (`AdsorptionConfigurationFilterABC`): a cheap pairwise distance floor, a
  single-point Lennard-Jones screen, and a rigid-body Lennard-Jones relaxation.

The core stops there: it places adsorbates and screens the placements with
geometric and Lennard-Jones criteria. Relaxing the survivors with a
machine-learned potential is a separate module with its own command,
`adsorption-relax`; the two steps share one extended-XYZ file and can run on
different machines (see [Relaxation](#relaxation-with-a-machine-learned-potential)).

## Installation

```bash
pip install adsorption
```

Or with pixi:

```bash
pixi install
```

Requires Python 3.12–3.13, ASE, NumPy, SciPy, RDKit, Hydra,
[ArrayFF](https://github.com/LiuGaoyong/ArrayFF) (`>=0.2`), and
[GraphAtoms](https://github.com/LiuGaoyong/GraphAtoms) (`>=4.1.0`).

## Quick start

```python
from ase import Atoms
from ase.build import fcc111
from adsorption import AdsorptionConfigurationPipeline, GeometryFilter
from adsorption import AdsorptionConfigurationGenerator

slab = fcc111("Cu", size=(3, 4, 3), vacuum=10, orthogonal=True)
oxygen = Atoms("O")
generator = AdsorptionConfigurationGenerator(
    slab,
    0,                     # adsorption centre: atom index 0
    oxygen,                # adsorbate
    n_oa=50,               # approach directions
    n_rot=1,               # orientations (a single atom has none)
    n_d=6,                 # anchor distances
    d_min=2.0,
    d_max=3.0,
)
filt = GeometryFilter(sigma={29: 2.338, 8: 3.0})  # Cu and O sigma
pipeline = AdsorptionConfigurationPipeline(generator, [filt])

for record in pipeline.accepted():
    print(record.trial.index, record.trial.meta["distance"])
```

For a molecule, build the rotation set with
`build_orientation("auto", adsorbate, n=200)`: linear molecules use `S^2`,
planar and three-dimensional molecules use `SO(3)`.

`RandomConfigurationGenerator` is the random counterpart with the same
arguments plus `seed`: every candidate draws its own uniform direction on the
outward hemisphere, its own Haar-random orientation and its own uniform
distance in the interval the product discretises. It generates exactly as
many candidates on every site and conformer as the product, and a candidate
is a function of the seed and its index, so a campaign is reproducible and
can be split over index ranges. In `run.yaml` it is selected with
`protocol.kind: random` and `protocol.seed`.

## Campaign runner

```bash
adsorption-run                         # Hydra entry point, packaged run.yaml
python -m adsorption.runner            # same entry point
adsorption-run parallel.n_jobs=4       # Hydra config override
adsorption-run start=1 stop=100 outputs=./runs/demo
```

`run.yaml` is a **single** file next to the runner package
(`src/adsorption/runner/run.yaml`): it declares the
substrate, the adsorbate, the site declaration, the generation protocol, the
filter chain and the budget. Swappable objects are `_target_` nodes
instantiated with `hydra.utils.instantiate`.

The runner builds one `AdsorptionConfigurationGenerator` from three inputs:
a site source (`sites: auto` selects the symmetry-unique exposed sites — one
top, bridge and hollow core per local environment on a slab, the unique
adsorption sites on a cluster; `sites: top_layer` keeps every top-layer atom;
a flat list is one core set; a list of lists declares several sites; a mapping can select the
adsorption enumeration), an adsorbate source (the rotatable-bond detection
selects an ETKDG ensemble, otherwise the single adsorbate), and the sampling
protocol. Candidate intervals are evaluated in parallel with `joblib` (default
backend `loky`) or, when the optional `ray` package is installed, by Ray
filter actors behind a `ray.util.ActorPool`. The engine defaults to `auto`:
Ray when it can be imported, joblib otherwise; a single-job run stays in
the calling process. Install the optional backend
with `pip install 'adsorption[ray]'` (or `uv sync --extra ray`) and force one
engine with `parallel.engine=joblib` / `parallel.engine=ray`. With Ray,
`parallel.n_jobs` is the actor count and `parallel.threads_per_worker` is the
CPU reservation and thread budget of each actor. Each actor owns a private
copy of the filter chain and consumes the `Trial` objects yielded by the
generator; `records.jsonl` stays in candidate-index order regardless of the
engine.
`records.jsonl` holds one JSON line per candidate (by default only the
accepted ones, see `storage.records`), `accepted.db` is an ASE database with
one row per accepted structure (by default only the adsorbate atoms plus the
substrate size, see `storage.structures`), and `summary.json` holds the
campaign totals (including the resolved `engine` and `n_actors`). With
`storage.xyz: true` the accepted structures are also written to
`accepted.xyz` as complete extended-XYZ frames. A run
refuses to start when the candidate count exceeds `budget.max_candidates`.

## Relaxation with a machine-learned potential

```bash
adsorption-run storage.xyz=true outputs=./runs/demo      # placement + LJ
adsorption-relax run runs/demo/accepted.xyz --out runs/demo/relaxed \
    --calculator nequip --model-path model.nequip.pth --free-layers 2 \
    --engine ray --n-jobs 16 --cpus-per-actor 4
adsorption-relax recall --run deterministic/g01000=runs/demo/relaxed --out runs/demo/analysis
```

`accepted.xyz` is self-contained: every frame holds the substrate atoms first
and the adsorbate after them, and its header carries `n_substrate`, the
candidate index, the site and the conformer. `adsorption-relax run` relaxes
every frame (`nequip`, or any `module:factory` that
returns an ASE calculator), writes `relaxed.xyz` and `relax.jsonl`, and
labels each result `intact`, `dissociated`, `desorbed` or `reconstructed`;
convergence is recorded separately. Every frame is kept, usable or not. A run
is split with `--start/--stop` and resumes from `relax.jsonl`.
`--lj-prerelax` (off by default) first moves every frame to its nearest
minimum of the universal Lennard-Jones model, with the substrate fixed and
the adsorbate rigid, and starts the potential from there; the record then
also holds `lj_energy`, `lj_steps`, `lj_converged` and `lj_shift`.
Frames are relaxed in the calling process, by joblib workers, or by Ray
actors behind a `ray.util.ActorPool` (`--engine ray`): `--n-jobs` is the
actor count and `--cpus-per-actor` the CPUs each actor reserves, which is
also its Torch thread budget; `--ray-address` joins a running cluster.
`adsorption-relax recall` (the code is in `adsorption.analysis`) pools one or more runs, groups the relaxed
structures into minima with a tolerance-based distance fingerprint, and
reports the basin recall of every run and which published configurations
(`--references reference.yaml`, geometric criteria) were recovered. NequIP
is an optional dependency: `pip install 'adsorption[nequip]'`.

## The two processes

```text
AdsorptionConfigurationGeneratorABC     AdsorptionConfigurationFilterABC
└── AdsorptionConfigurationGenerator    ├── GeometryFilter              pairwise floor
    ├── sites: AutoSites                ├── LennardJonesScreenFilter    single-point LJ ceiling
    │           ExplicitSites           ├── LennardJonesEnergyFilter    relaxed LJ ceiling
    │           TopLayerSites           └── EnergyFilter / OptimizedEnergyFilter
    │           GraphAtomsSites                                         bases of the LJ tiers
    └── adsorbates: SingleAdsorbate
                    ExplicitEnsemble
                    ETKDGEnsemble       TrialDeduplicator  (stages, not filters:
                    RotamerEnsemble     BasinDeduplicator   placed / relaxed structure)
```

`AdsorptionConfigurationPipeline` applies the stages in order and stops at the
first rejection. Every `Trial` carries its one-based index and budget; every
`Verdict` carries the measured value and the reason. `TrialDeduplicator`
rejects a placed structure whose bond-list hash was already accepted (the
hash is value-sorted, so it is invariant to the atom order and collapses
symmetry-equivalent placements); `BasinDeduplicator`, placed after a
relaxation tier, rejects a trial whose relaxed structure and energy repeat an
earlier basin. In a parallel campaign the runner repeats both checks globally
in the driver process, so the result does not depend on the worker count.

The sampling protocol has two site-dependent defaults. The lower bound of the
anchor-distance array is the hard-sphere contact distance of the site and
adsorbate (`d_min: null`), derived from the same KIM Lennard-Jones radii as
`GeometryFilter`, so no candidate starts inside the core; a number restores an
absolute `d_min`. With `hemisphere: true` only the approach directions on the
outward side of each site are enumerated. A relaxation tier stores the relaxed
structure of a survivor in `trial.meta["relaxed"]`; the runner persists that
structure (and `relaxed_energy`) in `accepted.db`, and a later tier can start
from it with `start_from: previous`. The isolated-adsorbate reference of
`e_cut: null` is the rigid conformer when the intramolecular bonds are fixed
and the gas-phase relaxed conformer otherwise (`adsorbate_reference`).

## Performance, memory and parallel efficiency

All figures below were measured on an Apple M2 laptop (8 physical cores: 4
Performance + 4 Efficiency, Python 3.12.12, `adsorption 0.3.3`,
`graphatoms 4.1.0`, `arrayff 0.2.0`, `threads_per_worker=1`). Stage timings and
exact decision fingerprints can be reproduced on your hardware with:

```bash
uv run python benchmarks/bench_pipeline.py
```

### Cold-start latency and memory footprint

Heavy optional and downstream stacks (`torch`, `pymatgen`, `rdkit`, `ray`,
`matplotlib`) are imported lazily only when a workflow needs them, keeping
per-worker baseline RSS small on high-core-count nodes (for example, 64–128
workers on a single HPC node):

| Module import (fresh subprocess, median of 3) | Wall time | Process RSS | Heavy libs loaded |
|---|---:|---:|---|
| `import adsorption` | 5.3 ms | 14.8 MB | none |
| `import graphatoms` | 6.3 ms | 14.9 MB | none |
| `import graphatoms.system.local_key` | 45 ms | 28.9 MB | none |
| `import adsorption.relax.relax` | 365 ms | 79.2 MB | none (`torch` deferred) |
| `import adsorption.runner.engines` | 438 ms | 93.4 MB | none |

Key runtime memory properties:

- **Symmetry-reduced site detection:** `GraphAtomsSites` on a 180-atom
  `Cu(111) 6×6×5` slab finishes in **12.2 ms** with **1.61 MB** peak heap
  allocation (`3` symmetry-unique sites).
- **Compact worker broadcast:** `graphatoms.SubstrateReference` for a 64-atom
  `Cu(111) 4×4×4` slab pickles to **7.6 KB**, and the runner pickles the
  generator once per campaign rather than per chunk.
- **Bounded streaming I/O:** `accepted.db` stores adsorbate-only structures by
  default (`storage.structures: adsorbate`), global deduplication streams chunks
  through a bounded reorder buffer, and `accepted.xyz` is written row-by-row in
  `O(1)` memory using a single substrate template.

### Single-core hot-path throughput

Measured on a 64-atom `Cu(111) 4×4×4` slab with CO and ethanol (`EtOH`),
warmed caches, single thread:

| Stage / kernel | System | Latency | Throughput | Peak heap |
|---|---|---:|---:|---:|
| Candidate generation (`generate`) | `Cu(111) + CO` | 0.0080 ms/trial | ~125 000 / s | — |
| `GeometryFilter` (`PeriodicImageTree`) | `Cu(111) + CO` | 0.033 ms/trial | ~30 800 / s | — |
| `canonical_key` (cached substrate rows) | `Cu(111) + CO` | 0.26 ms/trial | ~3 840 / s | — |
| `LennardJonesScreenFilter` (rigid slab) | `Cu(111) + CO` / `EtOH` | 0.31 / 0.58 ms/trial | ~3 200 / 1 720 / s | — |
| `lj_prerelax` / `LennardJonesEnergyFilter` | `Cu(111) + CO` (fixed slab, BFGS) | ~30 ms/trial | ~33 / s | 0.15 MB |
| `basins.fingerprint` (cached tree) | `Cu(111) + CO` | 0.23 ms/frame | ~4 400 / s | 0.03 MB |
| `bliss_key` (`graphatoms>=4.1.0` rigid) | `Cu(111) + CO` | 0.55 ms/frame | ~1 830 / s | 1.10 MB |
| `local_bliss_key` (`graphatoms>=4.1.0`) | `Cu(111) + CO` | 1.26 ms/frame | ~795 / s | 1.07 MB |

### Parallel efficiency (`joblib` vs `ray`)

Measured on Apple M2 (4 Performance + 4 Efficiency cores; `threads_per_worker=1`,
with full `accepted.db` + `accepted.xyz` / `relaxed.xyz` output):

| Workload | Serial (`1`) | `joblib` (`4`) | `joblib` (`8`) | `ray` warm (`4`) | `ray` warm (`8`) |
|---|---:|---:|---:|---:|---:|
| `adsorption-run`: Geo + Dedup + LJ Screen (`147 456` trials, `2 951` accepted) | 9.24 s (1.00×) | **3.95 s (2.34×)** | 4.86 s (1.90×) | 4.17 s (2.22×) | 4.15 s (2.23×) |
| `adsorption-run`: Geo + LJ Optimize (`18 432` trials, `408` accepted) | 13.85 s (1.00×) | 5.16 s (2.68×) | 4.79 s (2.89×) | 4.91 s (2.82×) | **4.72 s (2.93×)** |
| `adsorption-relax`: EMT (`160` frames, `fix_substrate=True`) | 38.91 s (1.00×) | 13.22 s (2.94×) | **10.97 s (3.55×)** | 12.96 s (3.00×) | 12.28 s (3.17×) |

Practical engine and tuning guidelines:

- **Sub-2 s campaigns (`n_jobs: 1`):** when a serial run finishes in under ~2 s
  (for example `< 15 000` geometry-only trials), stay in-process; worker-pool
  startup (`~0.7–1.2 s` for `joblib`, `~4–8 s` for a cold local Ray instance)
  exceeds the compute time.
- **Single-node CPU runs (`parallel.engine=joblib`):** lowest startup overhead,
  reuses one persistent `loky` pool across consecutive `run_config` calls, and
  streams unordered chunks into a bounded reorder buffer. Set
  `threads_per_worker=1` for NumPy, Lennard-Jones and EMT workloads to avoid
  OpenBLAS/OpenMP oversubscription.
- **Batch, multi-node and GPU runs (`parallel.engine=ray`):** amortise cluster
  startup across many cases (`BATCH_DRIVER=1` in `examples/run_cases.py` shares
  one local Ray instance) or connect to a running Slurm Ray cluster
  (`ray_address=auto`, `--cpus-per-actor`, `--gpus-per-actor`). Local Ray
  instances inherit the driver environment directly (no per-actor `runtime_env`
  rebuilds, and Ray's `uv run` hook is disabled automatically).
- **Asymmetric vs homogeneous CPUs:** on big.LITTLE chips such as Apple M2
  (4P + 4E), 4 workers saturate the performance cores (~2.7–3.0× on
  compute-bound tasks) and efficiency cores add extra throughput on heavier
  relaxations (~2.9–3.6× at 8 workers); fast screening pipelines with heavy
  driver-side SQLite/dedup I/O peak at the performance-core count. On
  homogeneous HPC nodes, use `n_jobs` up to the physical core count for
  screening and tune `--cpus-per-actor` (typically 2–4 for CPU MLIPs, or
  `--gpus-per-actor` on GPU nodes) for `adsorption-relax`.

## Package layout

```text
src/adsorption/
├── base/          # Trial, Verdict, the two ABCs, pipeline, canonical_key
├── generate/      # AdsorptionConfigurationGenerator, Sampling, adsorbate
│                  # sources (Single/Explicit/ETKDG/Rotamer), orientation
├── filters/       # GeometryFilter, Lennard-Jones tiers and their bases,
│                  # FixRigidBody
├── geometry/      # sites, grids, SuperFibonacciSO3, rotations, placement
├── dedup.py       # TrialDeduplicator, BasinDeduplicator
├── runner/        # adsorption-run: Hydra entry point, run.yaml, engines
├── relax/         # adsorption-relax: calculators and the relaxation of
│                  # extxyz frames (separate from the core)
├── analysis/      # no energy is evaluated here:
│                  #   light   geometric diagnostics (adsorption-light)
│                  #   labels  intact / dissociated / desorbed / reconstructed
│                  #   basins  which relaxed structures are one minimum
│                  #   recall  basin recall, published configurations
└── utils/         # RDKit helpers, four-view plotting
```

## Development

```bash
pixi run test              # pytest -s -vv
pytest src/tests -m "not slow"
```

The 96 single-site examples live in `examples/0-SingleSite/<site>/<adsorbate>/`;
the six-system multi-site gallery is in `examples/1-MultiSite/`, and the
flexible-adsorbate gallery (n-hexane and 1,5-hexadiene) is in
`examples/2-FlexibleAdsorbate/`. Each folder has its own `run_all.sh`.

`examples/dft-ref-case/` rebuilds seven published DFT adsorption studies
(formic acid and ethyl formate on CaO(001), benzene on Pt, Pd and Cu(111),
1-hexene on Pd(111), CO on Cu(211)) and places the adsorbate with the
deterministic product and with the random generator at equal generated
budgets; see its `README.md`. The placements are generated locally; the
relaxations are left to `relax.sbatch` in each case folder.

### Examples: shared scripts and options

- `examples/_shared/` holds the logic shared by the three families:
  `run_all.sh <family>` (render, then run every case) and
  `plot_sites.py <family> --layout single|multi`. The `run_all.sh` and
  `plot_sites.py` of `0-SingleSite`, `1-MultiSite` and `2-FlexibleAdsorbate`
  are thin wrappers that pass their own folder, so
  `examples/0-SingleSite/run_all.sh` and
  `python examples/1-MultiSite/plot_sites.py --only S2-Cu111` work as before.
  `run_all.sh` reads `RUNNER`, `SKIP_EXISTING`, `START`, `STOP`, `N_JOBS`,
  `CONTINUE_ON_ERROR`, `BATCH_DRIVER`, `PYTHON`, `MPLCONFIGDIR`, `TEMPLATE`,
  `OVERLAY`, `MANIFEST` and `GENERATE_CASES`.
- `examples/build_cases.py manifest.yaml run.template.yaml [--overlay FILE ...]`
  renders one `run.yaml` per case (ignored by git) from the family manifest,
  the template and optional overlays, deep-merged in that order.
- `examples/density-tiers/run.tier{1..5}.yaml` are sampling-density overlays
  (low to high; tier 1 is 600 candidates per site and conformer, tier 5
  200 000). Each lists only the keys it changes and is laid over the
  `run.template.yaml` of the family. Both forms work:

  ```bash
  OVERLAY=$PWD/examples/density-tiers/run.tier2.yaml examples/0-SingleSite/run_all.sh
  TEMPLATE=$PWD/examples/density-tiers/run.tier2.yaml examples/0-SingleSite/run_all.sh
  ```

  `TEMPLATE=` keeps working because a tier file carries `_overlay_: true`,
  which tells `build_cases.py` to lay it over the family template.
- `BATCH_DRIVER=1 examples/0-SingleSite/run_all.sh` runs every rendered case
  with `examples/run_cases.py` in one Python process (the stack is imported
  once) instead of one `adsorption-run` per case; `START`, `STOP`, `N_JOBS`
  and `CONTINUE_ON_ERROR` are passed on.
- `examples/relax.yaml` holds the `adsorption-relax run` options shared by the
  families: `adsorption-relax run results/accepted.xyz --config examples/relax.yaml`.
- In `examples/dft-ref-case/`, `calibrate_tau.py perturb | merge | scan`
  calibrates the basin tolerances `tau_f` and `tau_e`; `calib.sbatch`
  relaxes the perturbed copies written by `perturb` for every case on the
  cluster. `benchmark/` measures Ray against joblib at one to sixteen threads
  per worker on one node (`bench.sbatch`, `bench_report.py`); its result sets
  the four CPUs per Ray actor of `relax.sbatch`.
- The cluster jobs of `dft-ref-case` (`<case>/relax.sbatch`, `calib.sbatch`,
  `benchmark/bench.sbatch`) are bound to SCNetHPC-HF: partition
  `hfacnormal01`, exclusive 128-CPU nodes, the `graphatoms` pixi environment
  and the `SCNetHPC-HF` ssh alias of `sync.sh`. They `source`
  `dft-ref-case/cluster.env` for the environment, the CPU count and the
  checkout path (`PIXI_ENV`, `CPUS_PER_NODE`, `CPUS_PER_ACTOR`, `ADS_SRC` can
  also come from the environment of `sbatch`). The `#SBATCH` lines cannot read
  variables: on another cluster edit them by hand in the files that
  `cluster.env` lists, then rerun `python build_refs.py build`.

## Version Compatibility

`Adsorption` depends on [`graphatoms`](https://pypi.org/project/graphatoms/#history) and [`arrayff`](https://pypi.org/project/arrayff/#history). Verified [PyPI](https://pypi.org/project/adsorption/#history) version combinations:

| [`adsorption`](https://pypi.org/project/adsorption/#history) | Python | [`graphatoms`](https://pypi.org/project/graphatoms/#history) | [`arrayff`](https://pypi.org/project/arrayff/#history) | Notes |
| --- | --- | --- | --- | --- |
| `>0.3.3` (`HEAD`, Unreleased) | `3.12 - 3.13` | `>4.1.0` (`HEAD`) | `>0.3.0` (`HEAD`) | Delegates parallel/MIC/optimization to `arrayff`; consolidates site finders & pose generation |
| `0.3.3` (Latest PyPI) | `3.12 - 3.13` | `4.1.0` | `0.2.0 - 0.3.0` | Rigid-substrate BLISS & local BLISS deduplication (`graphatoms>=4.1.0`) |
| `0.3.2` | `3.12 - 3.13` | `4.0.0` | `0.2.0 - 0.3.0` | Adapted to `graphatoms 4.0` and `arrayff>=0.2` |
| `0.3.1` | `3.12 - 3.13` | `3.1.0 - 3.1.1` | `0.0.2 - 0.1.0` | Adds `d_mode="adaptive"`; incompatible with `graphatoms>=4.0` |
| `0.2.0 - 0.3.0` | `3.12 - 3.13` | `3.0.0 - 3.1.1` | `0.0.2 - 0.1.0` | First `adsorption` series using `arrayff` |
| `0.0.4 - 0.1.2` | `3.12 - 3.13` (`3.10+` for `0.0.4 - 0.0.5`) | `1.1.0 - 2.3.3` (`>=1.1.3` for `0.0.6 - 0.1.2`) | — | Legacy WL era; prior to `arrayff` |
| `0.0.1 - 0.0.3` | `>=3.10` (`>=3.9` for `0.0.1`) | `0.0.2 - 1.0.0` (`0.0.1` standalone) | — | Initial prototype releases |

## Citation and license

Code: <https://github.com/LiuGaoyong/Adsorption>, GPL-3.0-or-later.
