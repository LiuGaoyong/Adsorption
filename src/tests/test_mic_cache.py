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


def test_zero_vacuum_2d_slab_matches_padded_cell() -> None:
    """2D slabs with zero non-periodic c-vector match full-vacuum MIC."""
    from ase.build import fcc111

    from adsorption.geometry.mic import is_periodic, lattice_shifts

    for orthogonal in (True, False):
        slab = fcc111("Cu", size=(2, 2, 3), vacuum=10.0, orthogonal=orthogonal)
        pbc = np.array([True, True, False])
        full_cell = slab.cell.array.copy()
        flat_cell = full_cell.copy()
        flat_cell[2] = [0.0, 0.0, 0.0]

        assert is_periodic(full_cell, pbc) is True
        assert is_periodic(flat_cell, pbc) is True

        rng = np.random.default_rng(17)
        vecs = rng.uniform(-6.0, 6.0, size=(30, 3))
        got_flat = displacements_mic(vecs, flat_cell, pbc)
        got_full = displacements_mic(vecs, full_cell, pbc)
        np.testing.assert_allclose(got_flat, got_full, rtol=0.0, atol=1e-12)

        s_flat = lattice_shifts(flat_cell, pbc, 6.0)
        s_full = lattice_shifts(full_cell, pbc, 6.0)
        np.testing.assert_allclose(s_flat, s_full, rtol=0.0, atol=1e-12)


def test_unwrap_mst_matches_reference_and_contiguous_tol() -> None:
    """O(m^2) unwrap_mst matches naive Prim MST and respects contiguous_tol."""
    from adsorption.geometry.mic import unwrap_mst

    cell = np.diag([6.0, 6.0, 15.0])
    pbc = np.array([True, True, False])

    # Compact molecule split across the x=0 boundary.
    chain = np.array(
        [[0.2, 1.0, 7.0], [1.4, 1.0, 7.0], [5.0, 1.0, 7.0], [3.8, 1.0, 7.0]]
    )
    unwrapped = unwrap_mst(chain, cell, pbc)
    bond_lengths = np.linalg.norm(
        unwrapped[[1, 0, 3]] - unwrapped[[0, 2, 2]], axis=1
    )
    np.testing.assert_allclose(bond_lengths, 1.2, atol=1e-12)

    # Naive O(m^3) reference parity on randomized wrapped molecule.
    rng = np.random.default_rng(5)
    raw = rng.normal(0.0, 0.8, size=(10, 3)) + np.array([0.0, 0.0, 7.0])
    wrapped = raw.copy()
    wrapped[:, :2] %= 6.0
    got = unwrap_mst(wrapped, cell, pbc)
    diff = wrapped[None, :, :] - wrapped[:, None, :]
    mic_diff = displacements_mic(diff, cell, pbc)
    dists = np.linalg.norm(mic_diff, axis=-1)
    ref = np.empty_like(wrapped)
    ref[0] = wrapped[0]
    vis = np.zeros(len(wrapped), dtype=bool)
    vis[0] = True
    for _ in range(len(wrapped) - 1):
        vi = np.flatnonzero(vis)
        ui = np.flatnonzero(~vis)
        sub = dists[np.ix_(vi, ui)]
        r_l, c_l = divmod(int(np.argmin(sub)), len(ui))
        u, v = int(vi[r_l]), int(ui[c_l])
        ref[v] = ref[u] + mic_diff[u, v]
        vis[v] = True
    np.testing.assert_allclose(got, ref, atol=1e-12)

    # Intact molecule wider than L/2 stays untouched with contiguous_tol=3.0.
    wide = np.array([[0.0, 0.0, 7.0], [2.0, 0.0, 7.0], [4.0, 0.0, 7.0]])
    kept = unwrap_mst(wide, cell, pbc, contiguous_tol=3.0)
    np.testing.assert_array_equal(kept, wide)
