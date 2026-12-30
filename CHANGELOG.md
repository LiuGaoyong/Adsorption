# Changelog

All notable releases of `adsorption` are linked to their corresponding
[PyPI release history](https://pypi.org/project/adsorption/#history).

## [0.4.1] - 2026-12-30

- **PyPI**: <https://pypi.org/project/adsorption/0.4.1/>

### Fixed

- **Co-adsorbate `adsorbate_groups` extxyz round-trip & resume safety**:
  - Serialized `atoms.info["adsorbate_groups"]` as compact JSON strings in `storage.py`, `coadsorption.py`, and `_relax_frame`, and normalized reads through shared `encode_adsorbate_groups` / `coerce_adsorbate_groups` helpers (fixing `ValueError: inhomogeneous shape` on ragged groups such as `CO + H2O` and ambiguous NumPy truth-value failures in `lj_prerelax`).
  - Restricted `_read_extxyz_recoverable` salvage strictly to torn trailing frames (raising `ValueError` on corrupt mid-file frames), and healed missing trailing newlines in `_done_frames`.
  - Kept a single `MPIWorkerPoolSession` open across all stages of `SequentialAdsorptionRunner.run()` so non-root MPI ranks return cleanly with `stages=()`.
  - Fixed `recall.py` to prefer `n_clean_substrate` when valid, and updated `_reference_plan` (`--reference`) to split multi-group co-adsorbates into separate single-molecule reference relaxations.
  - Marked `lj_prerelax` unconverged (`lj_converged=False`) when `lj_energy` is non-finite (e.g. exact `r == 0` overlap).
  - Lazily MIC-unwrapped legacy `FixRigidBody` references created without `cell`/`pbc`.
- **Periodic geometry, small-cell screening & site detection**:
  - Added small-cell self-image clash detection and explicit `blocked` rejection in `GeometryFilter` (single-trial and batched `evaluate_positions_batch(..., blocked=...)`), backed by cached adsorbate floor matrices, bucketed non-zero lattice shifts, and thread-safe read-only `_PROCESS_IMAGE_CACHE`.
  - Updated `is_periodic` to treat 2D/1D cells with zero non-periodic vacuum vectors as periodic along their full-rank periodic axes.
  - Added unified `O(m^2)` `unwrap_mst(..., contiguous_tol=...)` in `adsorption.geometry.mic`, replacing six duplicate implementations across `geometry`, `strain`, `rigid`, `mc_bridge`, `relax`, and `criteria`.
  - Replaced private `graphatoms.system._sites._collect_site_tuples` calls in `site_sources._all_cores` with public `System.get_site_core(..., active=outer, reduce_method="wl", return_orbits=True)`.
  - Preserved distinct `fcc` and `hcp` hollows on `2x2` close-packed slabs in `AutoSites`, `PymatgenSites`, and `AcatSites`; switched `_environment_key` to a gap-midpoint sphere cutoff; and extended `SiteGeometry.normal` to handle `pbc=TTT` coplanar monolayers.
  - Fixed `adaptive_contact(..., ceiling_mask=None, return_ceiling=True)` to match the standard upper-root `d*`, and raised `ValueError` when `ceiling_mask` is supplied without `return_ceiling=True`.
  - Fixed `AdsorptionPoseProposal` upper-tail truncated-normal precision when `a > 0`, and emitted `DeprecationWarning` for unused `n_azimuth` / `max_poses_per_site` arguments.
  - Fixed `s2` reference-axis selection in `build_orientation` to pick the unique inertia axis for linear (`evecs[0]`) and oblate (`evecs[2]`) molecules with deterministic sign canonicalization.

### Changed

- **Ensemble, ladder, packaging & co-adsorption semantics**:
  - Aligned `LADDER_RUNGS` (`L1`–`L5`) in `adsorption.generate.ladder` to exact convex-hull equal-covering-radius pairs `(7, 71, 58.6°)` through `(100, 3200, 15.6°)`, while keeping `coverage_radius_to_grid` for arbitrary custom target angles.
  - Exposed package-level `adsorption.__version__` lazily via `importlib.metadata.version("adsorption")`, added the root `LICENSE` (GNU GPL v3, matching `GPL-3.0-or-later`), and declared `license-files = ["LICENSE"]` in `pyproject.toml`.
  - Updated `BoltzmannEnsembleResult` documentation to match `n_eff = exp(S_conf / k_B)` (effective microstate count including orbit multiplicities `g_i`) and `n_eff_basins = exp(-sum p ln p)`.
  - Added `pre_relax_dedup: bool = True` to `SequentialAdsorptionRunner` to optionally toggle stage `>= 2` pre-relaxation `BasinDeduplicator(method="local_bliss")`.
  - Documented ascending `+slack` beam truncation in `SequentialAdsorptionRunner` (preferring valid surface-contact placements over detached poses).
  - Subtracted rigid substrate drift in `_exact_orbit_multiplicity` and warned (returning `1`) instead of silently snapping non-dividing stabilizer counts.
  - Updated `AutoSites` `policy` to include `"version": 2` (reflecting summed orbit multiplicities and separated `2x2` hollows).
  - Documented that `label_structure` evaluates bond changes across the union of co-adsorbates (so inter-adsorbate coupling such as `*O + *O -> O2` is labeled `"dissociated"`).
  - Bumped `adsorption` to `0.4.1`; aligned `AGENTS.md` to `arrayff>=0.4.1` and `graphatoms>=4.2.0`, and tagged `_bliss.py` local-key option hints with exact `graphatoms>=4.2.0` / `>=4.2.1` requirements.
- **Rotamer & runner config defaults**:
  - Unified `include_polar_xh=True` as the default across `rdutils.rotatable_bonds`, `rdutils.rdkit_graph`, `RotamerEnsemble`, and `runner/build.py`.
  - Aligned `runner/build.py` default `dihedrals="auto"` and exposed `filter_clashes`, `clash_scale`, `include_polar_xh`, and `preserve_chirality` in `runner/config.py`, `runner/build.py`, and `runner/run.yaml`.
  - Note: enabling `include_polar_xh=True` and `dihedrals="auto"` by default (together with the exact covering-radius `LADDER_RUNGS` counts) changes deterministic candidate counts relative to `0.4.0` for polar protic adsorbates (`-OH`, `-NH2`, `-SH`) under `conformers: auto` / `rotamers` and ladder presets.
- **Internal quality & parallel dedup**:
  - Added public `BasinDeduplicator.deferred()` (used by `runner/engines.py` for serial-parity tail deduplication) and validated `substrate_topology` values.
  - Removed unreachable `else` branch in `AdsorbateStrainFilter._evaluate`, guarded private `_components` access in `analysis/light.py`, and added explicit `n_clean_substrate` parameter to `build_site`.
  - Added `SiteSelection.apply_entries` for external site sources.
  - Split `test_scientific_geometry_mc_and_runner.py` into focused module/behavior test files with parity checks.

## [0.4.0] - 2026-12-26

- **PyPI**: <https://pypi.org/project/adsorption/0.4.0/>

### Breaking changes

- Removed deprecated aliases (`adsorption.geometry.{rotation, rotations, sites}`) and private upstream calls; requires `arrayff>=0.4.1` and `graphatoms>=4.2.0` (`adsorption` targets `arrayff 0.4.2` / `graphatoms 4.2.1`).

### Added

- **Progressive coverage ladder (`Sampling.from_ladder("L1".."L5")`) & RDKit rotamer ensembles (`RotamerEnsemble`)**:
  - Added 5-tier sampling presets (`L1`–`L5`) and hybridization-aware dihedral conformer enumeration (`dihedrals="auto"`, intramolecular clash filtering).
- **Batch zero-`Atoms` geometry & strain screening (`GeometryFilter`, `AdsorbateStrainFilter`)**:
  - Added vectorized batch `GeometryFilter.evaluate_batch` (eliminating per-trial ASE `Atoms` allocations on hot paths, achieving **3.04×** generate speedup on `cu111-orthogonal` with 12/12 identical fingerprints).
  - Added `AdsorbateStrainFilter` powered by `ArrayFF` `PowerRepulsion` / `Mie` potentials and `BatchedLBFGS` / `BatchedBFGS` rigid-substrate pre-relaxation.
- **Sequential co-adsorption & site exclusion**:
  - Added `GraphAtomsSites(exclude_adsorbate_atoms=True, is_adsorbate=...)` forwarding to `GraphAtoms 4.2.1`, `AdsorptionConfigurationGenerator(n_clean_substrate=...)`, and sequential multi-adsorbate builder (`SequentialCoadsorptionGenerator`) with `substrate_topology="binding"|"shell"` and `distance_mode="edge"` deduplication support.
- **Unified multi-node parallel engines & `arrayff.parallel` delegation**:
  - Consolidated external adsorption site sources (`PymatgenSites`, `AcatSites`, `AdsorptionSite`, `find_sites_pymatgen`, `find_sites_acat`) and zero-copy local pose primitives (`SiteFrame`, `compute_site_frame`, `generate_adsorption_poses`) into `adsorption.geometry` / `adsorption.generate`, plus optional `acat` and `pymatgen` extras.
  - Added covalent-radius fallback in `GeometryFilter` for elements absent from OpenKIM LJ tables.
  - Added multi-node parallel engines (`multiprocessing`, `dask`, `dask-mpi`, and `mpi`) to `adsorption-run` and `adsorption-relax` via `arrayff.parallel`'s unified `WorkerPoolProtocol`, `iter_ordered_pool`, and `MPISession`, along with optional `dask`, `dask-mpi`, and `mpi` extras, early `bootstrap_dask_mpi()` SPMD entry, non-root MPI write guards, `max_inflight_per_worker=2` pipelining for distributed Dask pools, `n_jobs < 0` cluster auto-sizing, and `--cluster-address` / `--scheduler-file` / `--interface` options.

### Changed

- Delegated engine selection, thread budgets, Ray startup, and streaming `ReorderBuffer` to `arrayff.parallel`.
- Delegated `PeriodicImageTree`, `displacements_mic`, and `lattice_shifts` in `adsorption.geometry.mic` to `arrayff.neighbors` (`MICKDTree` boundary-skin pruning, zero fingerprint drift).
- Delegated `adsorption.filters.relaxation.call_optimization` to `arrayff.optimize.call_optimization`.
- Achieved strict Pyright cleanliness (`0 errors, 0 warnings`) across `src/adsorption`.

## [0.3.3] - 2026-12-20

- **PyPI**: <https://pypi.org/project/adsorption/0.3.3/>

### Added

- **Local bipartite-cut BLISS motifs and two-level basin clustering**:
  - `local_bliss_key`, `BasinDeduplicator(method="local_bliss", tau_f=...)`,
    and `classify_motifs_and_basins`, backed by `graphatoms>=4.1.0`
    (`SubstrateReference`, `local_adsorption_key`, `local_adsorption_keys`)
    with optional `hbond_min_angle` and `pair_overrides` passthrough.
- **Exact BLISS site symmetry reduction & orbit multiplicities**:
  - `GraphAtomsSites(reduce_method="wl" | "bliss", active=...)` now passes
    `reduce_method` and `return_orbits=True` to `GraphAtoms v4.1.0`, storing
    orbit multiplicity on `SiteSpec.multiplicity`.
- **Multi-GPU Ray relaxation**: `run_relax(..., gpus_per_actor=...)` and
  `adsorption-relax run --gpus-per-actor`, plus parallel `reference=True`
  reference-energy evaluation on joblib and Ray.
- **Shared periodic-image and JSON utilities**: `PeriodicImageTree`,
  `lattice_shifts`, and `wrap_positions_periodic` in `adsorption.geometry.mic`,
  and unified `to_jsonable()` in `adsorption._json`.

### Performance

- **Cold start & thread control**: PEP 562 lazy top-level exports in
  `adsorption` and `adsorption.analysis`, stdlib `blake2b` in
  `canonical_key`, NumPy fast-path in `_quat`, deferred `torch` / `pymatgen` /
  `rdkit` / `matplotlib` imports, immediate `threadpoolctl` thread limits, and
  disabled Ray `uv run` runtime_env hook on local instances (worker cold start
  reduced from ~5.1 s to <0.4 s).
- **Parallel scaling (`runner/` & `relax/`)**:
  - Local Ray skips `runtime_env` (inheriting thread limits via `os.environ`)
    to eliminate the ~28x `runtime_env_agent` actor-spawn slowdown.
  - Ray interval-tiled evaluation (`_FilterActor.evaluate_interval`) with
    `n_actors` clamped to `len(ranges)`, adaptive fine tiling to remove
    hemisphere load skew, decoupled reorder buffers, and compact adsorbate
    payloads.
  - Joblib streaming (`return_as="generator_unordered"` + reorder buffer),
    persistent `loky` worker pool reuse across consecutive `run_config()`
    calls via per-run cached generator files, single-writer SQLite
    (`use_lock_file=False`), and O(1)-memory streaming `_write_xyz`.
  - Persistent unordered `Parallel` in `relax._iter_joblib` without per-batch
    barriers or per-frame `threadpoolctl` scans, plus single-handle
    `relaxed.xyz` output.
- **Single-core hot paths (zero numerical drift)**:
  - `RigidSubstrateLJ` + `RigidSubstrateAdsorbateCalculator` with 2D KIM LJ
    lookup tables, single periodic wrap, pickled scalar substrate self-energy
    cache, zero-copy `LennardJonesScreenFilter`, and adsorbate-subspace BFGS
    for `lj_prerelax` and fixed-substrate `LennardJonesEnergyFilter`.
  - `analysis.basins.fingerprint` migrated from ASE `neighbor_list` to
    `PeriodicImageTree` + `displacements_mic`.
  - `base._fastkey` pre-sorted substrate rows with single wrap and
    `np.searchsorted` linear merge; `AdsorptionConfigurationGenerator` fast
    slab cloning supporting `tags` and `info`; `_bliss.py` delegated to
    `graphatoms.rigid_substrate_bliss_key`.

### Fixed

- Global driver deduplication (`_GlobalDedup`) now honours `local_bliss`
  `tau_f` continuous fingerprints across workers and strips the transient
  fingerprint metadata before writing JSONL.
- `random_quaternions` now samples the Haar-uniform distribution on SO(3)
  (normalised standard Gaussian 4-vectors with `w >= 0`).
- `FixRigidBody` in `OptimizedEnergyFilter` now references the actual starting
  positions (`atoms.positions`) when `start_from="previous"`.
- `RigidSubstrateLJ.energy_forces` handles `n_substrate == 0` without raising.
- `utils.plot` defers matplotlib backend and cache directory setup until
  `plot()` is called; `relax` serialises `NaN`/`Inf` and `Path` as strict JSON.
- Upgraded dependency requirement to `graphatoms>=4.1.0`, moved `uv` config in
  `pyproject.toml` to official PyPI, and aligned CI workflows with
  `GraphAtoms`.

## [0.3.2] - 2026-12-07

- Split campaign runner into `runner/{config,build,storage,dedup_global,engines}`
  and shared `_engines.py`.
- Added fast array BLISS key (`_bliss.py`), split substrate `canonical_key`
  (`_fastkey.py`), cached oblique-cell MIC reduction, and pipeline benchmarks
  (`benchmarks/bench_pipeline.py`).
- Consolidated example drivers under `examples/_shared/` and cluster templates
  under `examples/dft-ref-case/`.

## [0.3.1] - 2026-12-02

- Added adaptive distance bounds (`d_mode="adaptive"`), `GeometricTolerance`
  and `adsorption.system` GraphAtoms tolerance wrappers.

## [0.3.0] - 2026-11-17

- Added multi-site and flexible-adsorbate candidate spaces, Ray parallel
  engine, `adsorption-relax`, `adsorption-light`, and basin recall analysis.

## Earlier PyPI releases

| Version | Release date (PyPI) |
|---|---|
| [0.2.0] | 2026-11-06 |
| [0.1.2] | 2026-06-11 |
| [0.1.1] | 2026-06-11 |
| [0.1.0] | 2026-06-08 |
| [0.0.6] | 2026-06-05 |
| [0.0.5] | 2026-05-24 |
| [0.0.4] | 2026-05-22 |
| [0.0.3] | 2025-09-09 |
| [0.0.2] | 2025-09-07 |
| [0.0.1] | 2025-07-30 |

[0.4.1]: https://pypi.org/project/adsorption/0.4.1/
[0.4.0]: https://pypi.org/project/adsorption/0.4.0/
[0.3.3]: https://pypi.org/project/adsorption/0.3.3/
[0.3.2]: https://pypi.org/project/adsorption/0.3.2/
[0.3.1]: https://pypi.org/project/adsorption/0.3.1/
[0.3.0]: https://pypi.org/project/adsorption/0.3.0/
[0.2.0]: https://pypi.org/project/adsorption/0.2.0/
[0.1.2]: https://pypi.org/project/adsorption/0.1.2/
[0.1.1]: https://pypi.org/project/adsorption/0.1.1/
[0.1.0]: https://pypi.org/project/adsorption/0.1.0/
[0.0.6]: https://pypi.org/project/adsorption/0.0.6/
[0.0.5]: https://pypi.org/project/adsorption/0.0.5/
[0.0.4]: https://pypi.org/project/adsorption/0.0.4/
[0.0.3]: https://pypi.org/project/adsorption/0.0.3/
[0.0.2]: https://pypi.org/project/adsorption/0.0.2/
[0.0.1]: https://pypi.org/project/adsorption/0.0.1/
