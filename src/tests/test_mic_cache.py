# ruff: noqa: D103
"""Verify cached minimum-image displacements across arbitrary mixed PBC."""

import itertools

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


def _nonperiodic_orthogonal_to_periodic(
    cell: np.ndarray, mask: np.ndarray
) -> bool:
    if bool(mask.all()):
        return True
    per = cell[mask]
    non_per = cell[~mask]
    return bool(np.all(np.abs(per @ non_per.T) < 1e-10))


@pytest.mark.parametrize("pbc", [(1, 1, 0), (1, 1, 1), (1, 0, 0), (0, 1, 1)])
@pytest.mark.parametrize("index", range(8))
def test_displacements_mic_matches_ase(index: int, pbc: tuple) -> None:
    cell = _cells()[index]
    mask = np.asarray(pbc, dtype=bool)
    per_cell = cell[mask]
    pinv_per = np.linalg.pinv(per_cell)
    n_per = int(mask.sum())
    shifts = (
        np.array(
            list(itertools.product((-1, 0, 1), repeat=n_per)), dtype=float
        )
        @ per_cell
    )
    exact_ase_expected = _nonperiodic_orthogonal_to_periodic(cell, mask)

    rng = np.random.default_rng(index)
    for scale in (0.5, 3.0, 20.0):
        vectors = rng.normal(scale=scale, size=(4, 7, 3))
        got = displacements_mic(vectors, cell, mask)
        got_flat = got.reshape(-1, 3)
        vec_flat = vectors.reshape(-1, 3)
        want, _ = find_mic(vec_flat, cell, mask)

        # 1. Exact integer lattice shift restricted to periodic axes only.
        diff = got_flat - vec_flat
        coeffs = diff @ pinv_per
        rounded = np.round(coeffs)
        np.testing.assert_allclose(coeffs, rounded, atol=1e-9, rtol=0.0)
        np.testing.assert_allclose(
            rounded @ per_cell, diff, atol=1e-10, rtol=0.0
        )

        # 2. Exact Voronoi minimality (never longer than any neighbouring image
        #    or ASE's find_mic, which under-reduces tilted partial-PBC cells).
        got_norm = np.linalg.norm(got_flat, axis=1)
        want_norm = np.linalg.norm(want, axis=1)
        assert bool(np.all(got_norm <= want_norm + 1e-10))
        nbr_norms = np.linalg.norm(
            got_flat[:, None, :] + shifts[None, :, :], axis=2
        )
        assert bool(np.all(got_norm[:, None] <= nbr_norms + 1e-10))

        # 3. Exact vector parity with ASE whenever ASE's non-orthogonal mixed
        #    PBC bug does not apply.
        if exact_ase_expected:
            np.testing.assert_allclose(got_flat, want, rtol=0.0, atol=1e-12)

        # 4. Repeated calls hit the cache and must not drift.
        again = displacements_mic(vectors, cell, mask)
        np.testing.assert_array_equal(again, got)
