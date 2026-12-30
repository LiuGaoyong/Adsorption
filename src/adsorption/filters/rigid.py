"""A rigid-body constraint for the adsorbate of a relaxation tier.

The pairwise tier relaxes the placement of the adsorbate, not its shape. A
bond-length constraint is not enough for that: it leaves bond angles and
torsions free, so a generic pairwise model folds a ring or closes an H-O-H
angle through its intramolecular terms, and its iterative solver fails on the
large forces of a close contact. :class:`FixRigidBody` instead restricts a
group of atoms to the six rigid-body degrees of freedom in closed form:

* forces are projected onto the rigid motions, i.e. replaced by the net force
  and the net torque about the centroid, distributed as a translation plus a
  rotation (the orthogonal projection for unit masses). Internal forces of
  the group cancel in both, so intramolecular terms of the model have no
  effect on the motion;
* positions proposed by the optimizer are replaced by the rigid image of the
  reference shape that is closest to them in the least-squares sense (the
  Kabsch superposition), so every intramolecular distance is preserved to
  round-off.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixConstraint

from adsorption.geometry.mic import is_periodic, unwrap_mst

__all__ = ["FixRigidBody"]


class FixRigidBody(FixConstraint):
    """Constrain a group of atoms to move as one rigid body.

    Attributes:
        index: Indices of the atoms of the body.
        reference: Reference shape, centred on its centroid, shape ``(n, 3)``.
    """

    def __init__(
        self,
        indices: Sequence[int] | np.ndarray,
        reference: np.ndarray,
        *,
        cell: np.ndarray | None = None,
        pbc: Sequence[bool] | np.ndarray | None = None,
    ) -> None:
        """Store the atoms of the body and its reference shape.

        Args:
            indices: Indices of the atoms of the body.
            reference: Positions that define the shape, one row per index.
            cell: Optional ``(3, 3)`` periodic cell used to MIC-unwrap
                ``reference`` when it straddles a periodic boundary.
            pbc: Optional ``(3,)`` periodic-axis mask paired with ``cell``.

        Raises:
            ValueError: If the group is empty or the shapes do not match.
        """
        self.index = np.asarray(indices, dtype=int).ravel()
        shape = np.asarray(reference, dtype=float)
        if self.index.size == 0:
            raise ValueError("A rigid body needs at least one atom.")
        if shape.shape != (self.index.size, 3):
            raise ValueError(
                f"reference must be ({self.index.size}, 3), got {shape.shape}."
            )
        self._ref_unwrapped = False
        if cell is not None and self.index.size > 1:
            cell_arr = np.asarray(cell, dtype=float)
            pbc_arr = (
                np.ones(3, dtype=bool)
                if pbc is None
                else np.asarray(pbc, dtype=bool)
            )
            if is_periodic(cell_arr, pbc_arr):
                shape = unwrap_mst(shape, cell_arr, pbc_arr)
                self._ref_unwrapped = True
        self.reference = shape - shape.mean(axis=0)

    def _ensure_reference_unwrapped(
        self, cell: np.ndarray, pbc: np.ndarray
    ) -> None:
        """Lazily MIC-unwrap a legacy reference created without ``cell``."""
        if (
            not getattr(self, "_ref_unwrapped", True)
            and self.index.size > 1
            and is_periodic(cell, pbc)
        ):
            shape = unwrap_mst(self.reference, cell, pbc)
            self.reference = shape - shape.mean(axis=0)
            self._ref_unwrapped = True

    def get_removed_dof(self, atoms: Atoms) -> int:
        """Return the number of degrees of freedom the constraint removes."""
        rank = int(np.linalg.matrix_rank(self.reference, tol=1e-8))
        # A point keeps 3, a line 5 and a general body 6 degrees of freedom.
        kept = {0: 3, 1: 5}.get(rank, 6)
        return 3 * int(self.index.size) - kept

    def adjust_positions(self, atoms: Atoms, new: np.ndarray) -> None:
        """Replace the proposed positions by their closest rigid image.

        MIC-unwraps periodic-boundary-straddling coordinates before computing
        the centroid and Kabsch superposition, then restores the exact integer
        lattice shifts so optimizer displacement histories stay continuous.

        Args:
            atoms: The structure being optimised.
            new: Proposed positions, modified in place.
        """
        proposed = np.asarray(new[self.index], dtype=float)
        cell = np.asarray(atoms.cell.array, dtype=float)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if self.index.size > 1 and is_periodic(cell, pbc):
            self._ensure_reference_unwrapped(cell, pbc)
            unwrapped = unwrap_mst(proposed, cell, pbc)
            shifts = unwrapped - proposed
        else:
            unwrapped = proposed
            shifts = None
        centroid = unwrapped.mean(axis=0)
        covariance = self.reference.T @ (unwrapped - centroid)
        u, _, vt = np.linalg.svd(covariance)
        sign = np.sign(np.linalg.det(vt.T @ u.T)) or 1.0
        rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
        fitted = self.reference @ rotation.T + centroid
        new[self.index] = fitted if shifts is None else fitted - shifts

    def adjust_forces(self, atoms: Atoms, forces: np.ndarray) -> None:
        """Project the forces of the body onto the rigid motions.

        Args:
            atoms: The structure being optimised.
            forces: Forces, modified in place.
        """
        positions = np.asarray(atoms.positions[self.index], dtype=float)
        cell = np.asarray(atoms.cell.array, dtype=float)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if self.index.size > 1 and is_periodic(cell, pbc):
            self._ensure_reference_unwrapped(cell, pbc)
            positions = unwrap_mst(positions, cell, pbc)
        arm = positions - positions.mean(axis=0)
        group = forces[self.index]
        net = group.mean(axis=0)
        torque = np.cross(arm, group).sum(axis=0)
        inertia = (arm**2).sum() * np.eye(3) - arm.T @ arm
        omega = np.linalg.pinv(inertia) @ torque
        forces[self.index] = net + np.cross(omega, arm)

    def index_shuffle(self, atoms: Atoms, ind: np.ndarray) -> None:
        """Refuse a reordering: the reference shape is tied to the indices."""
        raise IndexError("FixRigidBody does not support reordering the atoms.")

    def todict(self) -> dict[str, Any]:  # type: ignore[override]
        """Return a serialisable description of the constraint."""
        return {
            "name": "FixRigidBody",
            "kwargs": {
                "indices": self.index.tolist(),
                "reference": self.reference.tolist(),
            },
        }

    def __repr__(self) -> str:
        """Return a short description."""
        return f"FixRigidBody(n={self.index.size})"
