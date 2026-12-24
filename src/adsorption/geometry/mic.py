"""Minimum-image helpers delegating to :mod:`arrayff.neighbors`.

Provides a thin compatibility layer over the unified mixed-PBC spatial tree
and cached minimum-image displacement routines in :mod:`arrayff.neighbors`,
preserving Adsorption's exact ``PeriodicImageTree.query_raw`` return ordering
(``owner, ads, distance[, adsorbate - image]``) and Cartesian ``lattice_shifts``
semantics.
"""

from __future__ import annotations

from typing import Literal, overload

import numpy as np
from arrayff.neighbors import (
    MICKDTree,
    cartesian_lattice_shifts,
    displacements_mic as _arrayff_displacements_mic,
    wrap_positions_periodic,
)

__all__ = [
    "PeriodicImageTree",
    "displacements_mic",
    "is_periodic",
    "lattice_shifts",
    "wrap_positions_periodic",
]


def is_periodic(cell: np.ndarray | None, pbc: np.ndarray | None = None) -> bool:
    """Return whether a cell supports minimum-image distances.

    Args:
        cell: A ``(3, 3)`` cell matrix or ``None``.
        pbc: Optional ``(3,)`` boolean periodic-axis mask.

    Returns:
        bool: True when the cell is non-singular and some axis is periodic.
    """
    if cell is None:
        return False
    c = np.asarray(cell, dtype=float)
    if c.shape != (3, 3):
        raise ValueError(f"The cell must be (3, 3), got {c.shape}.")
    if abs(np.linalg.det(c)) < 1e-12:
        return False
    if pbc is None:
        return True
    return bool(np.any(pbc))


def displacements_mic(
    vectors: np.ndarray,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
) -> np.ndarray:
    """Return the minimum-image displacement of Cartesian vectors.

    Args:
        vectors: Displacements of shape ``(..., 3)``.
        cell: Optional ``(3, 3)`` cell matrix.
        pbc: Optional ``(3,)`` periodic-axis mask. ``None`` means all axes
            periodic; it is only consulted when the cell is periodic.

    Returns:
        np.ndarray: Displacements of the same shape as ``vectors``.
    """
    v = np.asarray(vectors, dtype=float)
    if v.shape[-1] != 3:
        raise ValueError(f"The last axis must be 3, got {v.shape}.")
    if not is_periodic(cell, pbc):
        return v.copy()
    mask = None if pbc is None else np.asarray(pbc, dtype=bool)
    if mask is not None and mask.shape != (3,):
        raise ValueError(f"pbc must be (3,), got {mask.shape}.")
    return _arrayff_displacements_mic(v, cell, mask)


def lattice_shifts(
    cell: np.ndarray,
    pbc: np.ndarray | None,
    reach: float,
    *,
    inverse: np.ndarray | None = None,
) -> np.ndarray:
    """Return Cartesian lattice translations that bring images within reach.

    Args:
        cell: ``(3, 3)`` cell matrix.
        pbc: Optional ``(3,)`` periodic-axis mask; all axes when ``None``.
        reach: Search radius in Angstrom.
        inverse: Optional precomputed ``np.linalg.inv(cell)``.

    Returns:
        np.ndarray: Cartesian translation vectors, shape ``(n_shifts, 3)``.
        A single zero vector when no axis is periodic.
    """
    matrix = np.asarray(cell, dtype=float)
    mask = (
        np.ones(3, dtype=bool)
        if pbc is None
        else np.asarray(pbc, dtype=bool)
    )
    if not mask.any() or abs(float(np.linalg.det(matrix))) <= 1e-12:
        return np.zeros((1, 3), dtype=float)
    return cartesian_lattice_shifts(matrix, mask, float(reach), inverse=inverse)


class PeriodicImageTree:
    """Cached neighbour tree backed by :class:`arrayff.neighbors.MICKDTree`.

    Uses boundary-skin ghost pruning from :class:`arrayff.neighbors.MICKDTree`
    while exposing the exact attribute surface and ``query_raw`` sign/order
    convention expected by Adsorption's filters, fast keys and basin analysis.
    """

    def __init__(
        self,
        positions: np.ndarray,
        cell: np.ndarray | None,
        pbc: np.ndarray | None,
        cutoff: float,
    ) -> None:
        """Build the image tree.

        Args:
            positions: Block positions, shape ``(n, 3)``.
            cell: ``(3, 3)`` cell matrix, or ``None`` for a non-periodic set.
            pbc: ``(3,)`` periodic-axis mask, or ``None`` for all axes.
            cutoff: Search cutoff in Angstrom.
        """
        points = np.asarray(positions, dtype=float)
        self.n = int(len(points))
        self.cutoff = float(cutoff)
        self.periodic = cell is not None and is_periodic(cell, pbc)
        if not self.periodic:
            self.cell: np.ndarray | None = None
            self.inverse: np.ndarray | None = None
            self.axes = np.zeros(3, dtype=bool)
            self.shifts = np.zeros((1, 3), dtype=float)
            self._tree = MICKDTree(
                points, cell=None, pbc=False, cutoff=self.cutoff
            )
        else:
            assert cell is not None
            self.cell = np.asarray(cell, dtype=float)
            self.inverse = np.linalg.inv(self.cell)
            mask = (
                np.ones(3, dtype=bool)
                if pbc is None
                else np.asarray(pbc, dtype=bool)
            )
            self.axes = mask & self.cell.any(1)
            self.shifts = lattice_shifts(
                self.cell, self.axes, self.cutoff, inverse=self.inverse
            )
            self._tree = MICKDTree(
                points, cell=self.cell, pbc=self.axes, cutoff=self.cutoff
            )
        self.owner = np.asarray(self._tree.image_owners, dtype=int)
        self.tree = self._tree.kdtree

    def wrap(self, positions: np.ndarray) -> np.ndarray:
        """Wrap positions into the cell along the periodic axes."""
        points = np.asarray(positions, dtype=float)
        if not self.periodic:
            return points
        assert self.cell is not None and self.inverse is not None
        return wrap_positions_periodic(
            points, self.cell, self.inverse, self.axes
        )

    def has_any_within(
        self,
        points: np.ndarray,
        cutoff: float | np.ndarray,
        *,
        wrapped: bool = False,
    ) -> bool:
        """Return whether any query point lies within ``cutoff``."""
        return bool(self._tree.has_any_within(points, cutoff, wrapped=wrapped))

    def query_nearest(
        self,
        points: np.ndarray,
        *,
        k: int = 1,
        wrapped: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(distances, owner_indices)`` of the ``k`` nearest images."""
        return self._tree.query_nearest(points, k=k, wrapped=wrapped)

    @overload
    def query_raw(
        self,
        adsorbate: np.ndarray,
        *,
        return_vectors: Literal[False] = False,
        wrapped: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

    @overload
    def query_raw(
        self,
        adsorbate: np.ndarray,
        *,
        return_vectors: Literal[True],
        wrapped: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...

    def query_raw(
        self,
        adsorbate: np.ndarray,
        *,
        return_vectors: bool = False,
        wrapped: bool = False,
    ) -> (
        tuple[np.ndarray, np.ndarray, np.ndarray]
        | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ):
        """Return every image hit within the cutoff.

        Args:
            adsorbate: Wrapped or unwrapped adsorbate points, shape ``(m, 3)``.
            return_vectors: Also return ``points[ads] - image`` vectors.
            wrapped: Set ``True`` when ``adsorbate`` was already wrapped with
                :meth:`wrap`, avoiding a second periodic wrap.

        Returns:
            tuple: Owner block index, adsorbate index, distance and optionally
            the adsorbate-minus-image displacement vectors.
        """
        ads, owner, distance, delta = self._tree.query_all_images(
            adsorbate,
            cutoff=self.cutoff,
            wrapped=wrapped,
            vector_convention="query_minus_target",
        )
        owner_i = np.asarray(owner, dtype=int)
        ads_i = np.asarray(ads, dtype=int)
        if return_vectors:
            return owner_i, ads_i, distance, delta
        return owner_i, ads_i, distance
