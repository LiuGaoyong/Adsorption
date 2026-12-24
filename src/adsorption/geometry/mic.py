"""Minimum-image helpers delegating to :mod:`arrayff.neighbors`.

Provides a thin compatibility layer over the unified mixed-PBC spatial tree
and cached minimum-image displacement routines in :mod:`arrayff.neighbors`,
preserving Adsorption's exact ``PeriodicImageTree.query_raw`` return ordering
(``owner, ads, distance[, adsorbate - image]``) and Cartesian ``lattice_shifts``
semantics.
"""

from __future__ import annotations

from typing import Any, Literal, overload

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
        owners_raw = getattr(self._tree, "image_owners", None)
        if owners_raw is None:
            owners_raw = getattr(self._tree, "_orig")
        self.owner = np.asarray(owners_raw, dtype=int)
        kd_tree = getattr(self._tree, "kdtree", None)
        if kd_tree is None:
            kd_tree = getattr(self._tree, "_tree")
        self.tree: Any = kd_tree

    def wrap(self, positions: np.ndarray) -> np.ndarray:
        """Wrap positions into the cell along the periodic axes."""
        points = np.asarray(positions, dtype=float)
        if not self.periodic:
            return points
        assert self.cell is not None and self.inverse is not None
        return wrap_positions_periodic(
            points, self.cell, self.inverse, self.axes
        )

    def _query_points(
        self, points: np.ndarray, *, wrapped: bool
    ) -> np.ndarray:
        """Return ``points`` wrapped into the internal tree working cell."""
        if wrapped and bool(getattr(self._tree, "_cell_matches_work", True)):
            return points
        return np.asarray(self._tree.wrap(points), dtype=float)

    def has_any_within(
        self,
        points: np.ndarray,
        cutoff: float | np.ndarray,
        *,
        wrapped: bool = False,
    ) -> bool:
        """Return whether any query point lies within ``cutoff``."""
        native_fn: Any = getattr(self._tree, "has_any_within", None)
        if native_fn is not None:
            return bool(native_fn(points, cutoff, wrapped=wrapped))
        return self._fallback_has_any_within(points, cutoff, wrapped=wrapped)

    def _fallback_has_any_within(
        self,
        points: np.ndarray,
        cutoff: float | np.ndarray,
        *,
        wrapped: bool = False,
    ) -> bool:
        """Compatibility ``has_any_within`` path for ``arrayff 0.4.1``."""
        p1_raw = np.asarray(points, dtype=float)
        p1_arr = p1_raw.reshape(1, 3) if p1_raw.ndim == 1 else p1_raw
        if p1_arr.ndim != 2 or p1_arr.shape[1] != 3:
            raise ValueError(
                f"points must have shape (m, 3) or (3,); got {p1_raw.shape}."
            )
        m = len(p1_arr)
        if m == 0 or self.n == 0 or self.tree is None:
            return False
        r_arr = np.asarray(cutoff, dtype=float)
        if r_arr.ndim == 0:
            r_vec = np.full(m, float(r_arr), dtype=float)
        else:
            r_vec = r_arr.reshape(-1)
            if len(r_vec) != m:
                raise ValueError(
                    f"cutoff length {len(r_vec)} does not match points {m}."
                )
        max_r = float(np.max(r_vec))
        if max_r < 0.0:
            return False
        if self.periodic and max_r > self.cutoff + 1e-12:
            raise ValueError(
                f"Query radius {max_r} exceeds tree cutoff {self.cutoff}."
            )
        q_pts = self._query_points(p1_arr, wrapped=wrapped)
        n_tree = len(self.owner)
        ub = (
            min(self.cutoff, max_r + 1e-12)
            if self.periodic
            else max_r + 1e-12
        )
        dists, raw_idx = self.tree.query(q_pts, k=1, distance_upper_bound=ub)
        dists_arr = np.asarray(dists, dtype=float).reshape(m)
        idx_arr = np.asarray(raw_idx, dtype=np.intp).reshape(m)
        return bool(np.any((idx_arr < n_tree) & (dists_arr <= r_vec)))

    def query_nearest(
        self,
        points: np.ndarray,
        *,
        k: int = 1,
        wrapped: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(distances, owner_indices)`` of the ``k`` nearest images."""
        native_fn: Any = getattr(self._tree, "query_nearest", None)
        if native_fn is not None:
            dists, owners = native_fn(points, k=k, wrapped=wrapped)
            return np.asarray(dists, dtype=float), np.asarray(
                owners, dtype=np.intp
            )
        return self._fallback_query_nearest(points, k=k, wrapped=wrapped)

    def _fallback_query_nearest(
        self,
        points: np.ndarray,
        *,
        k: int = 1,
        wrapped: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compatibility ``query_nearest`` path for ``arrayff 0.4.1``."""
        k_int = int(k)
        if k_int < 1:
            raise ValueError(f"k must be >= 1; got {k}.")
        p1_raw = np.asarray(points, dtype=float)
        single = p1_raw.ndim == 1
        p1_arr = p1_raw.reshape(1, 3) if single else p1_raw
        if p1_arr.ndim != 2 or p1_arr.shape[1] != 3:
            raise ValueError(
                f"points must have shape (m, 3) or (3,); got {p1_raw.shape}."
            )
        m = len(p1_arr)
        bound = self.cutoff if self.periodic else np.inf
        if m == 0 or self.n == 0 or self.tree is None:
            if k_int == 1:
                d_out = np.full(m, np.inf, dtype=float)
                i_out = np.full(m, -1, dtype=np.intp)
                if single:
                    return np.asarray(d_out[0]), np.asarray(i_out[0])
                return d_out, i_out
            d_out = np.full((m, k_int), np.inf, dtype=float)
            i_out = np.full((m, k_int), -1, dtype=np.intp)
            return (d_out[0], i_out[0]) if single else (d_out, i_out)

        q_pts = self._query_points(p1_arr, wrapped=wrapped)
        n_tree = len(self.owner)
        if k_int == 1 or not self.periodic or n_tree == self.n:
            k_eff = min(k_int, n_tree)
            dists_raw, raw_idx = self.tree.query(
                q_pts, k=k_eff, distance_upper_bound=bound
            )
            dists_arr = np.asarray(dists_raw, dtype=float)
            idx_arr = np.asarray(raw_idx, dtype=np.intp)
            valid = idx_arr < n_tree
            mapped = np.full(idx_arr.shape, -1, dtype=np.intp)
            if np.any(valid):
                mapped[valid] = self.owner[idx_arr[valid]]
            if k_int > k_eff:
                d_pad = np.full((m, k_int), np.inf, dtype=float)
                i_pad = np.full((m, k_int), -1, dtype=np.intp)
                if k_eff == 1:
                    d_pad[:, 0] = dists_arr
                    i_pad[:, 0] = mapped
                else:
                    d_pad[:, :k_eff] = dists_arr
                    i_pad[:, :k_eff] = mapped
                dists_arr, mapped = d_pad, i_pad
            if single:
                return np.asarray(dists_arr[0]), np.asarray(mapped[0])
            return dists_arr, mapped

        k_probe = min(n_tree, max(k_int * 4, k_int + 8))
        dists_raw, raw_idx = self.tree.query(
            q_pts, k=k_probe, distance_upper_bound=bound
        )
        dists_2d = np.asarray(dists_raw, dtype=float).reshape(m, k_probe)
        idx_2d = np.asarray(raw_idx, dtype=np.intp).reshape(m, k_probe)
        d_out = np.full((m, k_int), np.inf, dtype=float)
        i_out = np.full((m, k_int), -1, dtype=np.intp)
        for row in range(m):
            seen: set[int] = set()
            filled = 0
            for col in range(k_probe):
                ridx = int(idx_2d[row, col])
                if ridx >= n_tree:
                    break
                orig_j = int(self.owner[ridx])
                if orig_j in seen:
                    continue
                seen.add(orig_j)
                d_out[row, filled] = float(dists_2d[row, col])
                i_out[row, filled] = orig_j
                filled += 1
                if filled == k_int:
                    break
        if single:
            return d_out[0], i_out[0]
        return d_out, i_out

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
