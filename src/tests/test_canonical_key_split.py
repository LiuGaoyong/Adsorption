# ruff: noqa: D103
"""The split key must be byte-identical to the full neighbour-list key."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc111, fcc211, hcp0001, molecule

from adsorption.base import canonical_key


def _slabs() -> list[Atoms]:
    cluster = fcc111("Cu", (3, 3, 2), vacuum=8.0)
    cluster.pbc = False
    return [
        fcc111("Cu", (3, 3, 3), vacuum=8.0),
        fcc111("Cu", (4, 4, 3), vacuum=8.0, orthogonal=True),
        hcp0001("Ru", (3, 3, 3), vacuum=6.0),
        fcc211("Pt", (6, 3, 3), vacuum=7.0),
        cluster,
    ]


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("name", ["CO", "CH3CH2OH", "C6H6"])
@pytest.mark.parametrize("resolution", [0.01, 0.1])
def test_split_key_matches_full(index: int, name: str, resolution: float):
    rng = np.random.default_rng(index)
    for _ in range(6):
        slab = _slabs()[index]
        n = len(slab)
        ads = molecule(name)
        ads.rotate(rng.uniform(0, 360), rng.normal(size=3), center="COM")
        offset = tuple(rng.uniform(-3.0, 8.0, 2))
        add_adsorbate(slab, ads, rng.uniform(1.2, 3.0), offset)
        full = canonical_key(slab, cutoff=5.0, resolution=resolution)
        split = canonical_key(
            slab, cutoff=5.0, resolution=resolution, n_substrate=n
        )
        assert split == full


@pytest.mark.parametrize("k", range(1, 6))
def test_split_key_with_unwrapped_adsorbate(k: int) -> None:
    # An adsorbate atom displaced by whole lattice vectors (e.g. after a
    # relaxation) must not lose rows on the split path.
    atoms = Atoms(
        "Cu2CO",
        positions=[[0, 0, 0], [1.8, 1.8, 0], [0.9, 0.9, 1.9], [0.9, 0.9, 3.05]],
        cell=np.diag([3.6, 3.6, 3.6]),
        pbc=True,
    )
    atoms.positions[3] += k * atoms.cell[0] - (k - 1) * atoms.cell[1]
    for cutoff in (2.5, 5.0):
        full = canonical_key(atoms, cutoff=cutoff)
        assert canonical_key(atoms, cutoff=cutoff, n_substrate=2) == full


def test_split_key_with_singular_cell_falls_back() -> None:
    slab = fcc111("Cu", (2, 2, 2), vacuum=None, periodic=False)
    slab.cell = [slab.cell[0], slab.cell[1], [0.0, 0.0, 0.0]]
    slab.pbc = [True, True, False]
    n = len(slab)
    add_adsorbate(slab, molecule("CO"), 1.9, "ontop")
    full = canonical_key(slab, cutoff=5.0)
    assert canonical_key(slab, cutoff=5.0, n_substrate=n) == full
