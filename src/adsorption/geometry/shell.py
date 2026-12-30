"""Core-mean and first-neighbour-shell helpers."""

from __future__ import annotations

from functools import reduce
import itertools

import numpy as np
from ase import Atoms
from ase.data import covalent_radii as COV_R

from adsorption.geometry.constants import DELTA_NBR
from adsorption.geometry.mic import (
    _completed_cell,
    displacements_mic,
    is_periodic,
)

__all__ = ["compact_core_centers", "first_neighbor_shell", "mean_mic"]


def compact_core_centers(
    positions: np.ndarray,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
    *,
    tol: float = 1e-4,
) -> list[np.ndarray]:
    """Return all minimum-diameter compact periodic centroids of a core set.

    On small supercells such as ``2x2`` ``fcc(111)``, the same 2-atom bridge
    or 3-atom hollow core can form two distinct compact periodic realizations
    (e.g. ``+0.25 a`` / ``-0.25 a`` bridges or ``fcc`` / ``hcp`` hollows)
    across periodic boundaries. Returning every tied compact centroid allows
    site finders to preserve all inequivalent sites without tearing any core
    across the Wigner-Seitz boundary.

    Args:
        positions: Core atom positions, shape ``(n, 3)``.
        cell: Optional ``(3, 3)`` periodic cell matrix.
        pbc: Optional ``(3,)`` periodic-axis mask.
        tol: Diameter tie tolerance in Angstrom.

    Returns:
        list[np.ndarray]: Deduplicated minimum-diameter centroids.
    """
    pos = np.asarray(positions, dtype=float)
    n = len(pos)
    if n == 0:
        raise ValueError("Cannot take the mean of an empty position set.")
    if n <= 1 or not is_periodic(cell, pbc):
        return [mean_mic(pos, cell, pbc)]
    assert cell is not None
    mask = (
        np.ones(3, dtype=bool)
        if pbc is None
        else np.asarray(pbc, dtype=bool)
    )
    work_cell = _completed_cell(np.asarray(cell, dtype=float), mask)
    inv_cell = np.linalg.inv(work_cell)
    ref = pos[0]
    base_disp = displacements_mic(pos - ref, cell, pbc)
    base_frac = base_disp @ inv_cell

    cand_per_atom: list[list[np.ndarray]] = [[np.zeros(3, dtype=float)]]
    for i in range(1, n):
        axis_opts: list[list[float]] = []
        for ax in range(3):
            f_val = float(base_frac[i, ax])
            if bool(mask[ax]) and abs(f_val) > 0.35:
                alt = f_val - 1.0 if f_val > 0.0 else f_val + 1.0
                axis_opts.append([f_val, alt])
            else:
                axis_opts.append([f_val])
        combos = [
            np.asarray(pt, dtype=float) @ work_cell
            for pt in itertools.product(*axis_opts)
        ]
        cand_per_atom.append(combos)

    total_combos = 1
    for cands in cand_per_atom:
        total_combos *= len(cands)
    if total_combos == 1 or total_combos > 256:
        return [ref + base_disp.mean(axis=0)]

    scored: list[tuple[float, float, np.ndarray]] = []
    for choice in itertools.product(*cand_per_atom):
        pts = np.vstack(choice)
        diff = pts[:, None, :] - pts[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        max_d = float(np.sqrt(np.max(d2)))
        sum_d2 = float(np.sum(d2))
        scored.append((max_d, sum_d2, ref + pts.mean(axis=0)))

    best_max = min(item[0] for item in scored)
    best_sum = min(
        item[1] for item in scored if item[0] <= best_max + float(tol)
    )
    centers: list[np.ndarray] = []
    for max_d, sum_d2, ctr in scored:
        if max_d > best_max + float(tol) or sum_d2 > best_sum + 1e-3:
            continue
        if not any(
            float(np.linalg.norm(displacements_mic(ctr - prev, cell, pbc)))
            <= 1e-4
            for prev in centers
        ):
            centers.append(ctr)
    return centers


def mean_mic(
    positions: np.ndarray,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
    *,
    center_hint: np.ndarray | None = None,
) -> np.ndarray:
    """Return the minimum-image mean of a set of positions.

    For periodic multi-atom cores (``n >= 3``), selects the compact periodic
    image realization minimizing the maximum pairwise intra-core distance so
    small supercells (e.g. ``2x2`` or ``3x3`` slabs) never tear hollow cores
    across Wigner-Seitz boundaries. When ``center_hint`` is provided, unwraps
    each position to the periodic image closest to ``center_hint``.

    Args:
        positions: Positions of shape ``(n, 3)`` with ``n >= 1``.
        cell: Optional ``(3, 3)`` cell matrix.
        pbc: Optional ``(3,)`` periodic-axis mask.
        center_hint: Optional target Cartesian position selecting a specific
            periodic image realization (e.g. ``fcc`` vs ``hcp`` on ``2x2``).

    Returns:
        np.ndarray: The mean position, shape ``(3,)``.
    """
    pos = np.asarray(positions, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must be (n, 3), got {pos.shape}.")
    if pos.shape[0] == 0:
        raise ValueError("Cannot take the mean of an empty position set.")
    if not is_periodic(cell, pbc):
        return pos.mean(axis=0)
    if center_hint is not None:
        hint = np.asarray(center_hint, dtype=float).reshape(3)
        displacement = displacements_mic(pos - hint, cell, pbc)
        return hint + displacement.mean(axis=0)
    if pos.shape[0] <= 2:
        ref = pos[0]
        displacement = displacements_mic(pos - ref, cell, pbc)
        return ref + displacement.mean(axis=0)
    return compact_core_centers(pos, cell, pbc)[0]


def first_neighbor_shell(
    atoms: Atoms,
    core: np.ndarray | list[int] | int,
    *,
    delta_nbr: float = DELTA_NBR,
    origin: object | None = None,
) -> np.ndarray:
    """Detect the first-neighbour shell ``J(s)`` of a core set.

    An atom ``j`` belongs to the shell when its minimum-image distance to a
    core atom ``k`` is smaller than ``R_cov(j) + R_cov(k) + delta_nbr``. The
    core atoms themselves are excluded. When ``origin`` (a ``graphatoms``
    ``System``/``Cluster``) is given, its neighbour lookup is used instead.

    Args:
        atoms: Substrate structure.
        core: Core atom indices.
        delta_nbr: Neighbour-detection tolerance in Angstrom.
        origin: Optional ``graphatoms`` structure used for the neighbour
            lookup.

    Returns:
        np.ndarray: Sorted unique shell indices.
    """
    core_array = np.unique(np.asarray(core, dtype=int))
    if core_array.size == 0:
        raise ValueError("The core set must not be empty.")
    if not np.isfinite(delta_nbr) or delta_nbr < 0.0:
        raise ValueError(f"delta_nbr must be non-negative, got {delta_nbr}.")

    if origin is not None:
        get_neighbors = getattr(origin, "get_neighbors", None)
        if get_neighbors is None:
            raise TypeError(
                "origin must provide a get_neighbors method, got "
                f"{type(origin)}."
            )
        collected = [
            np.asarray(get_neighbors(int(index)), dtype=int)
            for index in core_array
        ]
        neighbors = reduce(
            np.append, collected, np.empty(0, dtype=int)
        ).astype(int)
    else:
        all_indices = np.arange(len(atoms))
        first = np.repeat(core_array, len(all_indices))
        second = np.tile(all_indices, len(core_array))
        distances = atoms.get_distances(first, second, mic=True)
        cutoff = (
            COV_R[atoms.numbers[first]]
            + COV_R[atoms.numbers[second]]
            + float(delta_nbr)
        )
        neighbors = second[distances < cutoff]

    neighbors = np.unique(neighbors)
    return np.setdiff1d(neighbors, core_array)
