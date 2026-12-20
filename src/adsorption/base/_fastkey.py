"""Split evaluation of the bond-list key for a rigid substrate.

:func:`adsorption.base.canonical_key` hashes every directed pair within the
cutoff. In a screening campaign the substrate is the same for thousands of
trials, so its internal pairs are computed once per substrate and only the
substrate-adsorbate and adsorbate-adsorbate pairs are evaluated per trial.
The rows are hashed after one value sort, so the split changes no byte of
the key.
"""

from __future__ import annotations

import numpy as np
from arrayff.neighbors import neighbor_list
from ase import Atoms

from adsorption.geometry.mic import PeriodicImageTree

__all__ = ["pair_rows", "sorted_payload", "supports"]

_CACHE_LIMIT = 16
_SORT_CACHE_LIMIT = 8
# Packed sort key: Z_i (12 bits) << 52 | Z_j (12 bits) << 40 | int_d (40 bits)
_Z_BITS = 12
_D_BITS = 40
_Z_MASK = (1 << _Z_BITS) - 1
_D_MASK = (1 << _D_BITS) - 1


def supports(atoms: Atoms) -> bool:
    """Return whether the split path applies to this structure.

    A periodic structure needs an invertible cell to wrap its atoms; a cell
    with a zero vector (or a non-periodic one) is left to the plain
    neighbour list, which handles it.
    """
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if not pbc.any():
        return True
    cell = np.asarray(atoms.cell.array, dtype=float)
    return bool(abs(np.linalg.det(cell)) > 1e-12)


def _pack_keys(rows: np.ndarray) -> np.ndarray | None:
    """Pack non-negative ``(Z_i, Z_j, int_d)`` rows into uint64 sort keys.

    Returns ``None`` when a field does not fit the 12/12/40-bit layout.
    """
    if len(rows) == 0:
        return np.zeros(0, dtype=np.uint64)
    z_i = rows[:, 0]
    z_j = rows[:, 1]
    int_d = rows[:, 2]
    if (
        int(z_i.min()) < 0
        or int(z_j.min()) < 0
        or int(int_d.min()) < 0
        or int(z_i.max()) > _Z_MASK
        or int(z_j.max()) > _Z_MASK
        or int(int_d.max()) > _D_MASK
    ):
        return None
    return (
        (z_i.astype(np.uint64) << np.uint64(_D_BITS + _Z_BITS))
        | (z_j.astype(np.uint64) << np.uint64(_D_BITS))
        | int_d.astype(np.uint64)
    )


class _SubstrateBlock:
    """The cached substrate rows and the image tree of one substrate."""

    def __init__(self, substrate: Atoms, cutoff: float) -> None:
        i, j, distance = neighbor_list("ijd", substrate, cutoff=cutoff)
        numbers = np.asarray(substrate.numbers, dtype=np.int64)
        self.numbers = numbers
        self.z_i = numbers[np.asarray(i, dtype=int)]
        self.z_j = numbers[np.asarray(j, dtype=int)]
        self.distance = np.asarray(distance, dtype=float)
        self.cutoff = float(cutoff)
        self.images = PeriodicImageTree(
            substrate.positions, substrate.cell.array, substrate.pbc, cutoff
        )
        self.shifts = self.images.shifts
        self.pbc = self.images.axes
        self.cell = self.images.cell
        self.inverse = self.images.inverse
        self.owner = self.images.owner
        self.tree = self.images.tree
        self._sorted_cache: dict[
            float, tuple[np.ndarray, np.ndarray | None, bytes]
        ] = {}

    def wrap(self, positions: np.ndarray) -> np.ndarray:
        """Wrap positions into the cell along the periodic axes."""
        return self.images.wrap(positions)

    def sorted_rows(
        self, resolution: float
    ) -> tuple[np.ndarray, np.ndarray | None, bytes]:
        """Return pre-sorted quantised substrate rows, packed keys and bytes."""
        cached = self._sorted_cache.get(resolution)
        if cached is None:
            int_d = np.rint(self.distance / resolution).astype(np.int64)
            rows = np.column_stack([self.z_i, self.z_j, int_d])
            order = np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))
            rows = np.ascontiguousarray(rows[order], dtype="<i8")
            keys = _pack_keys(rows)
            raw_bytes = rows.tobytes()
            if len(self._sorted_cache) >= _SORT_CACHE_LIMIT:
                self._sorted_cache.clear()
            cached = (rows, keys, raw_bytes)
            self._sorted_cache[resolution] = cached
        return cached

    def cross(
        self, adsorbate: np.ndarray, *, wrapped: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return substrate owner, distance and adsorbate of cross images."""
        owner, ads, distance = self.images.query_raw(
            adsorbate, wrapped=wrapped
        )
        return owner, distance, ads

    def internal(
        self, adsorbate: np.ndarray, *, wrapped: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(i, j, d)`` of every adsorbate-adsorbate image pair."""
        # Wrapped points differ by less than one lattice vector per axis, the
        # bound the translation reach is sized for.
        points = (
            np.asarray(adsorbate, dtype=float)
            if wrapped
            else self.wrap(adsorbate)
        )
        m = len(points)
        if m == 0:
            empty = np.zeros(0, dtype=int)
            return empty, empty, np.zeros(0, dtype=float)
        shifts = self.shifts
        if self.inverse is not None:
            center = points.mean(axis=0)
            radius = float(np.linalg.norm(points - center, axis=1).max())
            keep = (
                np.linalg.norm(shifts, axis=1)
                <= self.cutoff + 2.0 * radius + 1e-9
            )
            shifts = shifts[keep]
        if len(shifts) == 1 and np.all(shifts[0] == 0.0):
            if m == 1:
                empty = np.zeros(0, dtype=int)
                return empty, empty, np.zeros(0, dtype=float)
            delta = points[None, :, :] - points[:, None, :]
            distance = np.linalg.norm(delta, axis=-1)
            mask = (distance < self.cutoff) & ~np.eye(m, dtype=bool)
            i, j = np.nonzero(mask)
            return i, j, distance[i, j]
        delta = points[None, :, :] - points[:, None, :]
        vectors = delta[None, :, :, :] + shifts[:, None, None, :]
        distance = np.linalg.norm(vectors, axis=-1)
        mask = distance < self.cutoff
        zero = np.all(shifts == 0.0, axis=1)
        if np.any(zero):
            eye = np.eye(m, dtype=bool)
            mask[zero] &= ~eye
        s, i, j = np.nonzero(mask)
        return i, j, distance[s, i, j]


_BLOCKS: dict[tuple, _SubstrateBlock] = {}
_SEEN: set[tuple] = set()


def _block(
    atoms: Atoms, n_substrate: int, cutoff: float
) -> _SubstrateBlock | None:
    key = (
        np.ascontiguousarray(atoms.positions[:n_substrate]).tobytes(),
        np.asarray(atoms.numbers[:n_substrate], dtype=np.int64).tobytes(),
        np.asarray(atoms.cell.array, dtype=float).tobytes(),
        np.asarray(atoms.pbc, dtype=bool).tobytes(),
        float(cutoff),
    )
    block = _BLOCKS.get(key)
    if block is not None:
        return block
    # Build the block on the second sighting only: a substrate that moves in
    # every structure (a relaxed one) then never pays for a tree.
    if key not in _SEEN:
        if len(_SEEN) >= 4 * _CACHE_LIMIT:
            _SEEN.clear()
        _SEEN.add(key)
        return None
    if len(_BLOCKS) >= _CACHE_LIMIT:
        _BLOCKS.clear()
    block = _SubstrateBlock(atoms[:n_substrate], cutoff)
    _BLOCKS[key] = block
    return block


def _full_rows(
    atoms: Atoms, cutoff: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return directed rows of the full neighbour list, mapped to Z."""
    i, j, distance = neighbor_list("ijd", atoms, cutoff=cutoff)
    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    z_i = numbers[np.asarray(i, dtype=int)]
    z_j = numbers[np.asarray(j, dtype=int)]
    return z_i, z_j, np.asarray(distance, dtype=float)


def pair_rows(
    atoms: Atoms, cutoff: float, n_substrate: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(Z_i, Z_j, d)`` of every directed pair within ``cutoff``.

    The multiset of rows equals the one of
    ``neighbor_list("ijd", atoms, cutoff)`` mapped to atomic numbers: the
    substrate rows come from a cached neighbour list of the substrate alone,
    each cross image contributes its two directed rows, and the adsorbate
    rows include every periodic image except the zero self pair.

    Args:
        atoms: The structure, substrate atoms first.
        cutoff: Neighbor cutoff in Angstrom.
        n_substrate: Number of leading substrate atoms.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Atomic numbers of the two
        atoms of every row and the row distances.
    """
    block = _block(atoms, n_substrate, cutoff)
    if block is None:
        return _full_rows(atoms, cutoff)
    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    z_ads = numbers[n_substrate:]
    wrapped_ads = block.wrap(
        np.asarray(atoms.positions[n_substrate:], dtype=float)
    )

    owner, d_cross, ads = block.cross(wrapped_ads, wrapped=True)
    z_sub = block.numbers[owner]
    z_cross = z_ads[ads]
    i, j, d_ads = block.internal(wrapped_ads, wrapped=True)
    z_i = np.concatenate([block.z_i, z_sub, z_cross, z_ads[i]])
    z_j = np.concatenate([block.z_j, z_cross, z_sub, z_ads[j]])
    distance = np.concatenate([block.distance, d_cross, d_cross, d_ads])
    return z_i, z_j, distance


def sorted_payload(
    atoms: Atoms,
    cutoff: float,
    n_substrate: int,
    resolution: float,
) -> bytes | None:
    """Return the sorted little-endian row bytes of the split path.

    Returns ``None`` when the substrate block is not cached yet, so the
    caller falls back to the full neighbour-list path on the first sighting
    while recording the substrate for later calls.
    """
    block = _block(atoms, n_substrate, cutoff)
    if block is None:
        return None
    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    z_ads = numbers[n_substrate:]
    wrapped_ads = block.wrap(
        np.asarray(atoms.positions[n_substrate:], dtype=float)
    )

    owner, d_cross, ads = block.cross(wrapped_ads, wrapped=True)
    z_sub = block.numbers[owner]
    z_cross = z_ads[ads]
    i, j, d_ads = block.internal(wrapped_ads, wrapped=True)
    extra_d = np.concatenate([d_cross, d_cross, d_ads])
    sub_rows, sub_keys, sub_bytes = block.sorted_rows(resolution)
    n_extra = len(extra_d)
    if n_extra == 0:
        return sub_bytes
    extra_z_i = np.concatenate([z_sub, z_cross, z_ads[i]])
    extra_z_j = np.concatenate([z_cross, z_sub, z_ads[j]])
    extra_int = np.rint(extra_d / resolution).astype(np.int64)
    extra_rows = np.column_stack([extra_z_i, extra_z_j, extra_int]).astype(
        "<i8", copy=False
    )
    extra_keys = _pack_keys(extra_rows)
    if sub_keys is not None and extra_keys is not None:
        order = np.argsort(extra_keys, kind="stable")
        extra_keys = extra_keys[order]
        extra_rows = extra_rows[order]
        total = len(sub_rows) + n_extra
        dst_extra = (
            np.searchsorted(sub_keys, extra_keys, side="left")
            + np.arange(n_extra)
        )
        mask = np.ones(total, dtype=bool)
        mask[dst_extra] = False
        merged = np.empty((total, 3), dtype="<i8")
        merged[mask] = sub_rows
        merged[dst_extra] = extra_rows
        return merged.tobytes()
    extra_order = np.lexsort(
        (extra_rows[:, 2], extra_rows[:, 1], extra_rows[:, 0])
    )
    extra_rows = extra_rows[extra_order]
    all_rows = np.concatenate([sub_rows, extra_rows])
    if len(all_rows):
        order = np.lexsort(
            (all_rows[:, 2], all_rows[:, 1], all_rows[:, 0])
        )
        all_rows = all_rows[order]
    return all_rows.astype("<i8", copy=False).tobytes()
