# Quick Start

This walkthrough demonstrates the two-process core API: **Process A**
(deterministic candidate generation) followed by **Process B** (geometric,
strain, and energetic screening plus deduplication).

## Single-Site Deterministic Enumeration

```python
from ase import Atoms
from ase.build import fcc111

from adsorption import (
    AdsorptionConfigurationGenerator,
    AdsorptionConfigurationPipeline,
    GeometryFilter,
)

slab = fcc111("Cu", size=(3, 4, 3), vacuum=10.0, orthogonal=True)
oxygen = Atoms("O")

generator = AdsorptionConfigurationGenerator(
    slab,
    0,          # adsorption center: atom index 0
    oxygen,     # adsorbate species
    n_oa=50,    # spherical Fibonacci approach directions
    n_rot=1,    # single atom has no rotational DOF
    n_d=6,      # radial anchor distances
    d_min=2.0,
    d_max=3.0,
)
filt = GeometryFilter(sigma={29: 2.338, 8: 3.0})
pipeline = AdsorptionConfigurationPipeline(generator, [filt])

for record in pipeline.accepted():
    print(record.trial.index, record.trial.meta["distance"])
```

## Multi-Site Molecular Sampling with the `L1`–`L5` Ladder

For polyatomic molecules on periodic slabs or nanoparticles, pair
`GraphAtomsSites` (exact BLISS symmetry reduction), `Sampling.from_ladder`,
`GeometryFilter`, `TrialDeduplicator`, and `LennardJonesScreenFilter`:

```python
from ase.build import fcc111, molecule

from adsorption import (
    AdsorptionConfigurationGenerator,
    AdsorptionConfigurationPipeline,
    GeometryFilter,
    LennardJonesScreenFilter,
    Sampling,
    TrialDeduplicator,
)
from adsorption.geometry import GraphAtomsSites

slab = fcc111("Cu", size=(4, 4, 3), vacuum=10.0, orthogonal=True)
co = molecule("CO")

generator = AdsorptionConfigurationGenerator(
    slab,
    GraphAtomsSites(max_ncore=3, reduce_method="bliss"),
    co,
    sampling=Sampling.from_ladder("L2"),
)

pipeline = AdsorptionConfigurationPipeline(
    generator,
    [
        GeometryFilter(),
        TrialDeduplicator(method="local_bliss"),
        LennardJonesScreenFilter(),
    ],
)

accepted = list(pipeline.accepted())
print(f"Accepted {len(accepted)} unique candidates out of {len(generator)}")
```

## Deterministic vs. Random Baseline

`RandomConfigurationGenerator` exposes the same interface plus a reproducible
`seed`. Each candidate draws its own independent uniform outward approach
direction, Haar-random `SO(3)` rotation, and uniform radial anchor distance as
a pure function of `(seed, index)`, enabling fair fixed-budget recall
comparisons against deterministic grids:

```python
from adsorption.generate import RandomConfigurationGenerator

rng_gen = RandomConfigurationGenerator(
    slab,
    GraphAtomsSites(max_ncore=3, reduce_method="bliss"),
    co,
    sampling=Sampling.from_ladder("L2"),
    seed=42,
)
```

Next steps:

- Run full Hydra campaigns from the command line in
  [CLI & Campaign Runner](cli.md).
- Dive into site sources, `RotamerEnsemble`, and the `L1`–`L5` ladder in
  [Sites, Orientations & Sampling Ladder](../user-guide/generation-and-sites.md).
