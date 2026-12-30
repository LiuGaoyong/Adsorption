"""Choose the orientation manifold of an adsorbate.

A linear molecule has a continuous rotation symmetry about its axis, so its
orientation space is ``SO(3) / C_inf_v ~ S^2``. A planar molecule only has a
finite point group, so its orientation space is still three-dimensional and
must be sampled on ``SO(3)``. A single atom has no orientation at all.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from ase import Atoms

from adsorption.geometry import (
    FixedRotation,
    RotationSet,
    ShortestArcSet,
    SuperFibonacciSO3,
)

__all__ = ["OrientationShape", "build_orientation", "detect_shape"]

type OrientationShape = Literal["fixed", "s2", "so3", "auto"]


def detect_shape(
    adsorbate: Atoms,
    *,
    linear_tol: float = 1e-3,
) -> Literal["fixed", "s2", "so3"]:
    """Classify the adsorbate by its principal moments.

    Only the linear case reduces the orientation manifold: a single atom has no
    orientation at all, a linear rotor collapses ``SO(3)`` to ``S^2``, and every
    other adsorbate - planar ones included, since a planar body still has a
    finite point group - is sampled on the full ``SO(3)``.

    Args:
        adsorbate: The adsorbate structure.
        linear_tol: Relative threshold on the smallest principal moment.

    Returns:
        str: ``"fixed"``, ``"s2"`` or ``"so3"``.
    """
    if len(adsorbate) <= 1:
        return "fixed"
    moments = np.asarray(adsorbate.get_moments_of_inertia(), dtype=float)
    total = float(moments.sum())
    if not np.isfinite(total) or total <= 1e-12:
        return "fixed"
    if moments[0] / total < linear_tol:
        return "s2"
    return "so3"


def build_orientation(
    kind: OrientationShape,
    adsorbate: Atoms,
    *,
    n: int,
    axis: np.ndarray | None = None,
    linear_tol: float = 1e-3,
) -> tuple[str, RotationSet]:
    """Build the rotation set of an adsorbate.

    Args:
        kind: ``"auto"``, ``"fixed"``, ``"s2"`` or ``"so3"``.
        adsorbate: The adsorbate structure.
        n: Number of orientations.
        axis: Optional body-frame reference axis.
        linear_tol: Linearity threshold forwarded to :func:`detect_shape`.

    Returns:
        tuple[str, RotationSet]: The resolved kind and the rotation set.

    Raises:
        ValueError: If ``kind`` is unknown.
    """
    if kind not in {"auto", "fixed", "s2", "so3"}:
        raise ValueError(f"Unknown orientation kind: {kind!r}.")
    resolved = (
        detect_shape(
            adsorbate=adsorbate,
            linear_tol=linear_tol,
        )
        if kind == "auto"
        else kind
    )
    if resolved == "fixed":
        return resolved, FixedRotation()
    if resolved == "s2":
        if axis is None:
            evals, evecs = adsorbate.get_moments_of_inertia(vectors=True)
            # Linear/prolate rods have I0 << I1 ~= I2 (axis = evecs[0]);
            # oblate symmetric tops have I0 ~= I1 < I2 (axis = evecs[2]).
            axis_idx = (
                0 if (evals[1] - evals[0]) >= (evals[2] - evals[1]) else 2
            )
            principal = np.asarray(evecs[axis_idx], dtype=float)
            norm = float(np.linalg.norm(principal))
            if np.isfinite(norm) and norm > 1e-12:
                principal = principal / norm
                max_abs = float(np.max(np.abs(principal)))
                # Canonicalize eigenvector sign deterministically (prefer +z,
                # then +y, then +x on ties) so results do not vary by LAPACK.
                for comp in (2, 1, 0):
                    if abs(principal[comp]) >= max_abs - 1e-9:
                        if principal[comp] < 0.0:
                            principal = -principal
                        break
                ref_axis = principal
            else:
                ref_axis = np.array([0.0, 0.0, 1.0])
        else:
            ref_axis = axis
        return resolved, ShortestArcSet(ref_axis, int(n))
    return resolved, SuperFibonacciSO3(int(n), axis=axis)
