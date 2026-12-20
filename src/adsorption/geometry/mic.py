"""Minimum-image helpers shared by the geometric construction.

The functions here are the only place where periodic boundary conditions enter
the geometry. A structure is treated as periodic only when its cell is
non-singular and at least one axis is periodic; the periodic axes are then
handed to :func:`ase.geometry.find_mic`.
"""

from __future__ import annotations

import itertools

import numpy as np
from ase.geometry import complete_cell, minkowski_reduce, wrap_positions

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


def _axis_mask(pbc: np.ndarray | None) -> np.ndarray | bool:
    if pbc is None:
        return True
    mask = np.asarray(pbc, dtype=bool)
    if mask.shape != (3,):
        raise ValueError(f"pbc must be (3,), got {mask.shape}.")
    return mask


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
    c = np.asarray(cell, dtype=float)
    mask = _axis_mask(pbc)
    axes = np.ones(3, dtype=bool) if mask is True else mask
    if _is_orthorhombic(c):
        # Exact minimum image for a diagonal cell: wrap each periodic axis
        # independently. ASE's general path runs a Minkowski reduction per
        # call, which dominates small evaluations such as a slab cross block.
        lengths = np.diag(c)
        out = v.copy()
        for axis in np.flatnonzero(axes):
            length = lengths[axis]
            out[..., axis] -= length * np.round(out[..., axis] / length)
        return out
    flat = v.reshape(-1, 3)
    out = _general_mic(flat, c, axes)
    return out.reshape(v.shape)


_REDUCED: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
_REDUCED_LIMIT = 64


def _reduced_cell(
    cell: np.ndarray, pbc: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the cached Minkowski-reduced cell and its image vectors.

    ASE's ``find_mic`` reduces the cell on every call; the screening loop
    asks for the same cell thousands of times, so the reduction and the
    Voronoi-relevant translations are memoised by the exact cell bytes.
    """
    key = cell.tobytes() + pbc.tobytes()
    hit = _REDUCED.get(key)
    if hit is not None:
        return hit
    rcell, _ = minkowski_reduce(complete_cell(cell), pbc=pbc)
    ranges = [np.arange(-1 * p, p + 1) for p in pbc]
    hkls = np.array([(0, 0, 0)] + list(itertools.product(*ranges)))
    if len(_REDUCED) >= _REDUCED_LIMIT:
        _REDUCED.clear()
    _REDUCED[key] = (rcell, hkls @ rcell)
    return _REDUCED[key]


def _general_mic(
    v: np.ndarray, cell: np.ndarray, axes: np.ndarray
) -> np.ndarray:
    """Return ``ase.geometry.find_mic(v, cell, axes)[0]`` with a cached cell.

    The steps mirror ASE (naive wrap when it is provably safe for a fully
    periodic cell, otherwise the Minkowski path) so the result is identical.
    """
    pbc = np.asarray(cell, dtype=bool).any(1) & np.asarray(axes, dtype=bool)
    if not pbc.any() or len(v) == 0:
        return v.copy()
    if pbc.all():
        frac = np.linalg.solve(cell.T, v.T).T
        frac -= np.floor(frac + 0.5)
        vmin = frac @ cell
        lengths = np.linalg.norm(cell, axis=1)
        if (np.linalg.norm(vmin, axis=1) < 0.5 * lengths.min()).all():
            return vmin
    rcell, vrvecs = _reduced_cell(cell, pbc)
    positions = wrap_positions(v, rcell, pbc=pbc, eps=0)
    x = positions + vrvecs[:, None]
    indices = np.argmin(np.linalg.norm(x, axis=2), axis=0)
    return x[indices, np.arange(len(positions)), :]


def _is_orthorhombic(cell: np.ndarray, tol: float = 1e-10) -> bool:
    """Return whether the cell matrix is diagonal with positive lengths."""
    off = cell - np.diag(np.diag(cell))
    return bool(np.all(np.abs(off) < tol) and np.all(np.diag(cell) > tol))


def lattice_shifts(
    cell: np.ndarray,
    pbc: np.ndarray | None,
    reach: float,
    *,
    inverse: np.ndarray | None = None,
) -> np.ndarray:
    """Return the lattice translations that can bring an image within reach.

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
    inv = np.linalg.inv(matrix) if inverse is None else inverse
    spacing = 1.0 / np.linalg.norm(inv.T, axis=1)
    counts = np.where(
        mask, 1 + np.ceil(float(reach) / spacing).astype(int), 0
    )
    ranges = [
        np.arange(-int(count), int(count) + 1, dtype=int)
        for count in counts
    ]
    grid = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    return grid.astype(float) @ matrix


def wrap_positions_periodic(
    positions: np.ndarray,
    cell: np.ndarray,
    inverse: np.ndarray,
    axes: np.ndarray,
) -> np.ndarray:
    """Wrap Cartesian positions into the cell along ``axes``."""
    frac = np.asarray(positions, dtype=float) @ inverse
    frac[:, axes] -= np.floor(frac[:, axes])
    return frac @ cell


class PeriodicImageTree:
    """Cached neighbour tree over the periodic images of a rigid point set.

    The points are wrapped into the cell, replicated over the translations
    that can bring an image within ``cutoff`` of a wrapped query point and
    stored in a :class:`scipy.spatial.cKDTree`. Repeated queries against
    the same rigid block then avoid rebuilding the tree and re-inverting
    the cell.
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
        from scipy.spatial import cKDTree  # noqa: PLC0415

        points = np.asarray(positions, dtype=float)
        self.n = int(len(points))
        self.cutoff = float(cutoff)
        self.periodic = cell is not None and is_periodic(cell, pbc)
        if not self.periodic:
            self.cell = None
            self.inverse = None
            self.axes = np.zeros(3, dtype=bool)
            self.shifts = np.zeros((1, 3), dtype=float)
            wrapped = points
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
            wrapped = self.wrap(points)
        self.owner = np.tile(np.arange(self.n, dtype=int), len(self.shifts))
        images = (
            wrapped[None, :, :] + self.shifts[:, None, :]
        ).reshape(-1, 3)
        self.tree = cKDTree(images)

    def wrap(self, positions: np.ndarray) -> np.ndarray:
        """Wrap positions into the cell along the periodic axes."""
        points = np.asarray(positions, dtype=float)
        if not self.periodic:
            return points
        assert self.cell is not None and self.inverse is not None
        return wrap_positions_periodic(
            points, self.cell, self.inverse, self.axes
        )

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
        points = (
            np.asarray(adsorbate, dtype=float)
            if wrapped
            else self.wrap(adsorbate)
        )
        found = self.tree.query_ball_point(points, self.cutoff)
        counts = np.fromiter(
            (len(neighbors) for neighbors in found), dtype=int, count=len(found)
        )
        if counts.sum() == 0:
            empty = np.zeros(0, dtype=int)
            zeros = np.zeros((0, 3), dtype=float)
            if return_vectors:
                return empty, empty, np.zeros(0, dtype=float), zeros
            return empty, empty, np.zeros(0, dtype=float)
        image = np.concatenate([np.asarray(f, dtype=int) for f in found])
        ads = np.repeat(np.arange(len(points)), counts)
        owner = self.owner[image]
        delta = points[ads] - self.tree.data[image]
        distance = np.linalg.norm(delta, axis=1)
        if return_vectors:
            return owner, ads, distance, delta
        return owner, ads, distance
