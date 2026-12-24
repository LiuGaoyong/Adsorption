# AGENTS.md

Conventions for AI coding agents working in this repository.

## Hard rules

- **Do not commit.** Leave every change in the working tree for the
  maintainer to review. Do not run `git commit`, `git push`, `git rebase`,
  `git reset --hard`, `git stash drop` or any other command that rewrites
  history or discards changes. Announce index-only operations (such as
  `git rm --cached`) before running them.
- **Reply in Chinese in conversation by default.** Everything written to the
  repository is English (code, comments, docstrings, `AGENTS.md`, `README.md`,
  and `docs/en/`), except Simplified Chinese user documentation under
  `docs/zh/`.
- **Prefer the uv virtual environment** (`.venv`):
  - install / sync: `uv sync --all-groups`
  - run: `uv run pytest`, `uv run ruff check src`, `uv run adsorption-run ...`
  - keep `pyproject.toml` and `uv.lock` on official PyPI (never hardcode
    third-party mirrors in `pyproject.toml`; use `UV_DEFAULT_INDEX` or
    `~/.config/uv/uv.toml` locally if needed).
- **Use pixi only for `pixi lock`**, to refresh `pixi.lock`. Do not run
  `pixi install`, `pixi run` or `pixi shell`. Whenever `pyproject.toml`
  changes — including **bumping `[project].version`** or modifying
  dependencies (editing both `[project].dependencies` and `[tool.pixi.*]`) —
  run **both `uv lock` and `pixi lock`** in the same change so both lockfiles
  stay in sync.
- **Keep `CHANGELOG.md` synchronized with PyPI releases.** Whenever updating
  `CHANGELOG.md`, verify published releases against PyPI
  (`https://pypi.org/pypi/adsorption/json`) so released version headings,
  release dates (`YYYY-MM-DD`), and PyPI links
  (`https://pypi.org/project/adsorption/<version>/`) match actual PyPI
  releases, while pending work stays under the planned next version /
  `Unreleased` heading.

## Project overview

`adsorption` enumerates, screens, deduplicates and relaxes adsorption
configurations on top of ASE. Python 3.12-3.13, build backend `uv_build`.
Core dependencies: `arrayff>=0.4.0` (neighbour lists, Lennard-Jones,
optimizers, and multi-backend parallelism) and `graphatoms>=4.1.0` (graphs
and systems, local adsorption keys, Array API, RDKit helpers).

Sources live in `src/adsorption`, tests in `src/tests`:

| Package | Responsibility |
|---|---|
| `base/` | `Trial`, `Verdict`, `canonical_key` (`_fastkey.py`: per-substrate cached rows, byte-identical key), filter base classes, `Pipeline` |
| `geometry/` | Pure geometry: `mic` (cached cell reduction for oblique cells), distances, contacts, `site`, `site_sources`, `quaternion`, `rotation_sets`, grids. `rotation`, `rotations` and `sites` are deprecated aliases; do not import them in new code |
| `generate/` | Candidate generation: `AdsorptionConfigurationGenerator`, random generator, sampling, rigid adsorbates |
| `filters/` | `GeometryFilter` (per-substrate periodic-image cKDTree), energy and optimized-energy filters, Lennard-Jones wrappers, rigid-body constraint |
| `dedup.py` | `TrialDeduplicator`, `BasinDeduplicator` (`method="bondlist"` by default, `"bliss"` and `"local_bliss"` optional), `bliss_key`, `local_bliss_key` |
| `_bliss.py` | Thin wrapper around `graphatoms>=4.1.0` (`rigid_substrate_bliss_key` with second-sighting `SubstrateReference` caching, plus `BondRule` config parsing for `raw` and `pymatgen` rules) |
| `_json.py` | Shared strict-JSON serializer (`to_jsonable`) for NumPy, `Path`, and non-finite floats |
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
  `bliss_key`, the minimum-image code or a filter verdict needs a test
  comparing the new result with the old one. Name test files and test
  functions after the module or behavior under test, without specific version
  numbers or `regression`/`regressions` wording.
- For a performance change, run
  `uv run python benchmarks/bench_pipeline.py --out before.json` first and
  `--compare before.json` afterwards: all four fingerprints must read `same`;
  then read the ms/trial ratios of each stage.
- Keep scratch scripts, drafts, and benchmark reports out of version control:
  prefer an external session scratch directory or `$TMPDIR`; if a scratch file
  must live in the working tree, place it in `.scratch/` (ignored globally and
  never committed).
