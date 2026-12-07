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
from scipy.spatial import cKDTree

__all__ = ["pair_rows", "supports"]

_CACHE_LIMIT = 16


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

        cell = np.asarray(substrate.cell.array, dtype=float)
        pbc = np.asarray(substrate.pbc, dtype=bool) & cell.any(1)
        self.pbc = pbc
        self.cell = cell
        positions = np.asarray(substrate.positions, dtype=float)
        if pbc.any():
            self.inverse = np.linalg.inv(cell)
            spacing = 1.0 / np.linalg.norm(self.inverse.T, axis=1)
            reach = np.where(pbc, 1 + np.ceil(cutoff / spacing), 0)
            reach = reach.astype(int)
            grid = np.array(
                np.meshgrid(
                    *[np.arange(-r, r + 1) for r in reach], indexing="ij"
                )
            ).reshape(3, -1).T
            self.shifts = grid @ cell
            wrapped = self.wrap(positions)
        else:
            self.inverse = None
            self.shifts = np.zeros((1, 3))
            wrapped = positions
        images = wrapped[None, :, :] + self.shifts[:, None, :]
        images = images.reshape(-1, 3)
        self.owner = np.tile(np.arange(len(positions)), len(self.shifts))
        self.tree = cKDTree(images)

    def wrap(self, positions: np.ndarray) -> np.ndarray:
        """Wrap positions into the cell along the periodic axes."""
        if self.inverse is None:
            return positions
        frac = positions @ self.inverse
        frac[:, self.pbc] -= np.floor(frac[:, self.pbc])
        return frac @ self.cell

    def cross(
        self, adsorbate: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return substrate owner, distance and adsorbate of cross images."""
        points = self.wrap(adsorbate)
        found = self.tree.query_ball_point(points, self.cutoff)
        counts = np.fromiter(
            (len(f) for f in found), dtype=int, count=len(found)
        )
        if counts.sum() == 0:
            empty = np.zeros(0, dtype=int)
            return empty, np.zeros(0, dtype=float), empty
        image = np.concatenate([np.asarray(f, dtype=int) for f in found])
        ads = np.repeat(np.arange(len(points)), counts)
        delta = points[ads] - self.tree.data[image]
        return self.owner[image], np.linalg.norm(delta, axis=1), ads

    def internal(
        self, adsorbate: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(i, j, d)`` of every adsorbate-adsorbate image pair."""
        # Wrapped points differ by less than one lattice vector per axis, the
        # bound the translation reach is sized for.
        adsorbate = self.wrap(adsorbate)
        delta = adsorbate[None, :, :] - adsorbate[:, None, :]
        vectors = delta[None, :, :, :] + self.shifts[:, None, None, :]
        distance = np.linalg.norm(vectors, axis=-1)
        zero = np.all(self.shifts == 0.0, axis=1)
        mask = distance < self.cutoff
        eye = np.eye(len(adsorbate), dtype=bool)
        mask[zero] &= ~eye
        s, i, j = np.nonzero(mask)
        return i, j, distance[s, i, j]


_BLOCKS: dict[tuple, _SubstrateBlock] = {}


def _block(atoms: Atoms, n_substrate: int, cutoff: float) -> _SubstrateBlock:
    key = (
        np.ascontiguousarray(atoms.positions[:n_substrate]).tobytes(),
        np.asarray(atoms.numbers[:n_substrate], dtype=np.int64).tobytes(),
        np.asarray(atoms.cell.array, dtype=float).tobytes(),
        np.asarray(atoms.pbc, dtype=bool).tobytes(),
        float(cutoff),
    )
    block = _BLOCKS.get(key)
    if block is None:
        if len(_BLOCKS) >= _CACHE_LIMIT:
            _BLOCKS.clear()
        block = _SubstrateBlock(atoms[:n_substrate], cutoff)
        _BLOCKS[key] = block
    return block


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
    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    z_ads = numbers[n_substrate:]
    adsorbate = np.asarray(atoms.positions[n_substrate:], dtype=float)

    owner, d_cross, ads = block.cross(adsorbate)
    z_sub = block.numbers[owner]
    z_cross = z_ads[ads]
    i, j, d_ads = block.internal(adsorbate)
    z_i = np.concatenate([block.z_i, z_sub, z_cross, z_ads[i]])
    z_j = np.concatenate([block.z_j, z_cross, z_sub, z_ads[j]])
    distance = np.concatenate([block.distance, d_cross, d_cross, d_ads])
    return z_i, z_j, distance
