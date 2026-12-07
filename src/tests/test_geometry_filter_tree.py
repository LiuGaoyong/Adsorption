# ruff: noqa: D103
"""The cached image tree must reproduce the dense cross-pair block."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, fcc211, hcp0001, molecule

from adsorption.filters.geometry import _cross_pairs, _SubstrateImages


def _substrates() -> list[Atoms]:
    oblique = fcc111("Cu", (3, 3, 3), vacuum=8.0)
    cluster = fcc111("Cu", (3, 3, 2), vacuum=8.0)
    cluster.pbc = False
    bulk = fcc111("Pd", (2, 2, 3), vacuum=0.0, periodic=True)
    return [
        oblique,
        fcc111("Cu", (3, 4, 3), vacuum=8.0, orthogonal=True),
        hcp0001("Ru", (2, 2, 3), vacuum=6.0),
        fcc211("Pt", (6, 3, 3), vacuum=7.0),
        cluster,
        bulk,
    ]


@pytest.mark.parametrize("index", range(6))
@pytest.mark.parametrize("cutoff", [1.5, 3.0, 5.5])
def test_image_tree_matches_dense(index: int, cutoff: float) -> None:
    slab = _substrates()[index]
    cell, pbc = slab.cell.array, slab.pbc
    rng = np.random.default_rng(index)
    images = _SubstrateImages(slab.positions, cell, pbc, cutoff)
    ads = molecule("CH3CH2OH").positions
    for _ in range(25):
        # Random placements, including ones far outside the cell.
        shift = rng.uniform(-2.0, 2.0, 3) @ cell + rng.normal(0, 2, 3)
        if not pbc.any():
            anchor = slab.positions[rng.integers(len(slab))]
            shift = anchor + rng.normal(0, 2, 3)
        points = ads - ads.mean(0) + shift
        want = _cross_pairs(slab.positions, points, cell, pbc, cutoff)
        got = images.query(points)
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])
        np.testing.assert_allclose(got[2], want[2], rtol=0, atol=1e-9)
