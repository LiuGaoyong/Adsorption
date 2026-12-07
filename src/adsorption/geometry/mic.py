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
