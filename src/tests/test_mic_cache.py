# ruff: noqa: D103
"""The cached minimum-image path must reproduce ``ase.geometry.find_mic``."""

import numpy as np
import pytest
from ase.build import fcc111, fcc211, hcp0001
from ase.geometry import find_mic

from adsorption.geometry.mic import displacements_mic


def _cells() -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    cells = [
        fcc111("Cu", (3, 3, 3), vacuum=8.0).cell.array,
        hcp0001("Ru", (2, 3, 3), vacuum=6.0).cell.array,
        fcc211("Pt", (6, 3, 3), vacuum=7.0).cell.array,
    ]
    for _ in range(5):
        base = np.diag(rng.uniform(4.0, 9.0, 3))
        cells.append(base + rng.uniform(-3.0, 3.0, (3, 3)) * (1 - np.eye(3)))
    return cells


@pytest.mark.parametrize("pbc", [(1, 1, 0), (1, 1, 1), (1, 0, 0), (0, 1, 1)])
@pytest.mark.parametrize("index", range(8))
def test_displacements_mic_matches_ase(index: int, pbc: tuple) -> None:
    cell = _cells()[index]
    mask = np.asarray(pbc, dtype=bool)
    rng = np.random.default_rng(index)
    for scale in (0.5, 3.0, 20.0):
        vectors = rng.normal(scale=scale, size=(4, 7, 3))
        got = displacements_mic(vectors, cell, mask)
        want, _ = find_mic(vectors.reshape(-1, 3), cell, mask)
        np.testing.assert_allclose(
            got.reshape(-1, 3), want, rtol=0.0, atol=1e-12
        )
        # Repeated calls hit the cache and must not drift.
        again = displacements_mic(vectors, cell, mask)
        np.testing.assert_array_equal(again, got)
