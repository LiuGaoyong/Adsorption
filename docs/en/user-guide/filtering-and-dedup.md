# Screening, Strain & Deduplication

Process B evaluates candidate trials sequentially through an
`AdsorptionConfigurationPipeline`, short-circuiting at the first rejection so
expensive stages only inspect geometrically valid, unique structures.

```text
Trial ─► GeometryFilter (batch) ─► TrialDeduplicator ─► AdsorbateStrainFilter
      ─► LennardJonesScreenFilter ─► LennardJonesEnergyFilter ─► BasinDeduplicator
```

## Zero-`Atoms` Batch Geometric Screening

`GeometryFilter` builds a cached per-substrate periodic-image neighbor tree
(`PeriodicImageTree` backed by `arrayff.neighbors` / SciPy cKDTree) and rejects
any trial where an adsorbate–substrate pair falls below the pairwise distance
floor (`pair_floor`, derived from Lennard-Jones $\sigma$ or covalent radii).

In `adsorption 0.4`, `GeometryFilter.evaluate_batch` operates directly on
`(N, n_ads, 3)` coordinate arrays without instantiating intermediate ASE
`Atoms` objects per trial, cutting screening latency to tens of microseconds
per candidate.

## Adsorbate Strain & Lennard-Jones Tiers

- **`AdsorbateStrainFilter`**: evaluates intramolecular distortion energy
  relative to the reference gas-phase conformer using `ArrayFF` potentials,
  discarding unphysically strained placements before relaxation.
- **`LennardJonesScreenFilter`**: single-point rigid-substrate Lennard-Jones
  ceiling screen backed by `ArrayFF` (`PowerRepulsion` / `Mie` / `LJ`).
- **`LennardJonesEnergyFilter`**: rigid-body adsorbate pre-relaxation on a
  fixed substrate powered by `ArrayFF` (`BatchedLBFGS` / `BatchedBFGS`),
  storing the relaxed coordinates and energy in `trial.meta["relaxed"]` and
  `trial.meta["relaxed_energy"]` so subsequent stages can resume with
  `start_from="previous"`.
- **`EnergyFilter` / `OptimizedEnergyFilter`**: calculator-agnostic base
  classes supporting any custom ASE or `ArrayFF` calculator.

## Exchange-Symmetric Deduplication

`adsorption.dedup` provides two pipeline stages that collapse symmetry- and
permutation-equivalent configurations:

| Stage | When Applied | Supported Methods |
| --- | --- | --- |
| `TrialDeduplicator` | Immediately after placement (or geometric screening) | `bondlist` (default), `bliss`, `local_bliss` |
| `BasinDeduplicator` | After a relaxation stage (`LennardJonesEnergyFilter`, etc.) | Distance/graph fingerprint + energy tolerance |

### Deduplication Key Modes

1. **`bondlist` (`canonical_key`)**: value-sorted adsorbate–substrate bond
   length histogram with per-substrate cached rows (`_fastkey.py`), invariant
   to atom permutation and fastest for high-throughput pre-filtering.
2. **`bliss` (`bliss_key`)**: exact canonical graph isomorphism key via
   `graphatoms.rigid_substrate_bliss_key`, caching `SubstrateReference` on
   second sighting so repeated queries on the same slab stay sub-millisecond.
3. **`local_bliss` (`local_bliss_key`)**: localized BLISS motif key via
   `graphatoms.local_adsorption_key`, supporting `substrate_topology="binding"`
   or `"shell"` and `distance_mode="edge"` — ideal for large slabs and
   multi-adsorbate co-adsorption where identical local motifs recur across
   distant surface regions.

!!! info "Worker-count invariance"
    In parallel campaigns (`adsorption-run`), workers filter locally to reduce
    IPC traffic, and the single-writer driver replays `TrialDeduplicator` and
    `BasinDeduplicator` globally in deterministic candidate-index order. As a
    result, accepted structures and `records.jsonl` are bit-for-bit invariant
    to `parallel.n_jobs` and the selected engine.
