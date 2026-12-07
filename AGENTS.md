# AGENTS.md

Conventions for AI coding agents working in this repository.

## Hard rules

- **Do not commit.** Leave every change in the working tree for the
  maintainer to review. Do not run `git commit`, `git push`, `git rebase`,
  `git reset --hard`, `git stash drop` or any other command that rewrites
  history or discards changes. Announce index-only operations (such as
  `git rm --cached`) before running them.
- **Reply in Chinese in conversation by default.** Everything written to the
  repository is English: code, comments, docstrings, `AGENTS.md`, `README.md`
  and the other Markdown files.
- **Prefer the uv virtual environment** (`.venv`):
  - install / sync: `uv sync --all-groups`
  - run: `uv run pytest`, `uv run ruff check src`, `uv run adsorption-run ...`
  - after a dependency change: `uv lock`
- **Use pixi only for `pixi lock`**, to refresh `pixi.lock`. Do not run
  `pixi install`, `pixi run` or `pixi shell`. A dependency change edits both
  `[project].dependencies` and `[tool.pixi.dependencies]` in `pyproject.toml`,
  followed by `uv lock` and `pixi lock`.

## Project overview

`adsorption` enumerates, screens, deduplicates and relaxes adsorption
configurations on top of ASE. Python 3.12-3.13, build backend `uv_build`.
Core dependencies: `arrayff>=0.2` (neighbour lists, Lennard-Jones, optimizers)
and `graphatoms>=4.0` (graphs and systems, Array API, RDKit helpers).

Sources live in `src/adsorption`, tests in `src/tests`:

| Package | Responsibility |
|---|---|
| `base/` | `Trial`, `Verdict`, `canonical_key` (`_fastkey.py`: per-substrate cached rows, byte-identical key), filter base classes, `Pipeline` |
| `geometry/` | Pure geometry: `mic` (cached cell reduction for oblique cells), distances, contacts, `site`, `site_sources`, `quaternion`, `rotation_sets`, grids. `rotation`, `rotations` and `sites` are deprecated aliases; do not import them in new code |
| `generate/` | Candidate generation: `AdsorptionConfigurationGenerator`, random generator, sampling, rigid adsorbates |
| `filters/` | `GeometryFilter` (per-substrate periodic-image cKDTree), energy and optimized-energy filters, Lennard-Jones wrappers, rigid-body constraint |
| `dedup.py` | `TrialDeduplicator`, `BasinDeduplicator` (`method="bondlist"` by default, `"bliss"` optional), `bliss_key` |
| `_bliss.py` | Array implementation of the graphatoms bliss key (byte-identical to `System.from_ase(..., parse_bonds=...).get_canonical_key("bliss", ...)`). `BondRule` mirrors graphatoms' `parse_bonds`: the raw covalent-radius rule (with a per-substrate bond cache) or a pymatgen `NearNeighbors` strategy (no cache) |
| `_engines.py` | Engine selection, thread limits and Ray start-up shared by `runner` and `relax` |
| `runner/` | `config`, `build` (`build_generator`), `storage`, `dedup_global`, `engines` (joblib / Ray); `_run.py` holds `run_config` and the compatibility re-exports |
| `relax/` | Batch relaxation (serial / joblib / Ray) and its CLI |
| `analysis/` | Sampling-quality metrics (`light`), recall, basin clustering |
| `system.py` | `GeometricTolerance` and the graphatoms system wrappers |
| `utils/` | RDKit conformers and rotatable bonds, plotting |

Command-line entry points (`[project.scripts]` in `pyproject.toml`):

- `adsorption-run`: Hydra-driven generation, screening and deduplication;
  default config `runner/run.yaml`
- `adsorption-relax`: `run` (batch relaxation) and `recall` (comparison with
  reference structures)
- `adsorption-light`: quick sampling-quality analysis

## Examples

Two pipelines:

1. `0-SingleSite`, `1-MultiSite`, `2-FlexibleAdsorbate`: `manifest.yaml` and
   `run.template.yaml` are rendered by `examples/build_cases.py` into one
   `run.yaml` per case, which `run_all.sh` passes to `adsorption-run`
   (`BATCH_DRIVER=1` runs them in-process through `run_cases.py`). The
   per-folder `run_all.sh` and `plot_sites.py` are thin wrappers; the logic
   lives in `examples/_shared/`. `density-tiers/` holds five overlays (only
   the keys that differ; lists are replaced whole), applied with
   `OVERLAY=...` or `TEMPLATE=...`. Rendered `run.yaml` files and `results/`
   are not tracked.
2. `dft-ref-case`: `build_refs.py` writes the placements and slurm scripts of
   every case, `sync.sh` pushes them to the cluster, `relax.sbatch` runs
   `adsorption-relax run` and `recall.sh` summarises. Cluster settings live in
   `dft-ref-case/cluster.env` (the `#SBATCH` lines must be kept in sync by
   hand); the defaults target SCNetHPC-HF, so do not run these scripts
   locally.

## Development

- Style: ruff, line length 80, rules `F,E,W,UP,D`, Google-style docstrings.
- Tests: `uv run pytest` (configured in `pyproject.toml`: `--maxfail=1`,
  warnings are errors except `DeprecationWarning`). Add `-n auto` to run in
  parallel. Mark long-running tests with `@pytest.mark.slow`.
- Keep changes minimal and reuse existing code. A change to `canonical_key`,
  `bliss_key`, the minimum-image code or a filter verdict needs a regression
  test that compares the new result with the old one.
- For a performance change, run
  `uv run python benchmarks/bench_pipeline.py --out before.json` first and
  `--compare before.json` afterwards: all four fingerprints must read `same`;
  then read the ms/trial ratios of each stage.
- Scratch reports and drafts go in `.xj-cursor/`; never commit them.
