"""Adsorption-site geometry: core set, centre, shell, and direction sphere.

The site is the first factor of the adsorption event. It is defined by a
non-empty core set ``C_s``; its centre is the minimum-image mean of the core
positions and its first-neighbour shell ``J(s)`` is detected from covalent
radii. The direction sphere has radius ``r_s = max_cov(C_s) * scale``, and the
filter set is ``J(s)`` for a single-core site and ``C_s union J(s)`` for a
multi-core site.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.data import covalent_radii as COV_R

from adsorption.geometry.constants import (
    DELTA_NBR,
    MAX_CORE_SIZE,
    default_scale,
    default_skin,
)
from adsorption.geometry.mic import (
    displacements_mic,
    is_periodic,
    lattice_shifts,
)
from adsorption.geometry.shell import first_neighbor_shell, mean_mic

__all__ = ["SiteGeometry", "build_site"]


def _lattice_shifts(
    cell: np.ndarray,
    pbc: np.ndarray | None,
    reach: float,
) -> np.ndarray:
    """Return translations covering all periodic images within ``reach``."""
    return lattice_shifts(cell, pbc, reach)


@dataclass(frozen=True)
class SiteGeometry:
    """The geometric description of one adsorption site.

    The arrays are aligned with the substrate index space (``core_indices``
    and ``neighbor_indices`` index into the substrate atoms). ``core_positions``
    and ``neighbor_positions`` cache ``atoms.positions`` at construction time.

    Attributes:
        core_indices: Indices of the core atoms, shape ``(k,)``.
        neighbor_indices: Indices of the first-neighbour shell, shape ``(m,)``.
        core_positions: Core positions, shape ``(k, 3)``.
        neighbor_positions: Shell positions, shape ``(m, 3)``.
        core_numbers: Atomic numbers of the core atoms, shape ``(k,)``.
        neighbor_numbers: Atomic numbers of the shell, shape ``(m,)``.
        center: Site centre ``O_s``, shape ``(3,)``.
        cell: ``(3, 3)`` cell matrix, or ``None`` for a non-periodic structure.
        pbc: ``(3,)`` periodic-axis mask, or ``None`` when non-periodic.
        scale: Direction-sphere scale factor.
        skin: Steric margin in Angstrom.
        delta_nbr: Neighbour-detection tolerance in Angstrom.
    """

    core_indices: np.ndarray
    neighbor_indices: np.ndarray
    core_positions: np.ndarray
    neighbor_positions: np.ndarray
    core_numbers: np.ndarray
    neighbor_numbers: np.ndarray
    center: np.ndarray
    cell: np.ndarray | None = None
    pbc: np.ndarray | None = None
    scale: float = 1.2
    skin: float = 1.0
    delta_nbr: float = DELTA_NBR
    _normal_cache: np.ndarray | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Validate the shapes and the scalar parameters."""
        for name in ("core_indices", "neighbor_indices"):
            value = np.asarray(getattr(self, name), dtype=int)
            if value.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional.")
        for name in ("core_positions", "neighbor_positions"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.ndim != 2 or value.shape[-1] != 3:
                raise ValueError(f"{name} must be (n, 3), got {value.shape}.")
        for name in ("core_numbers", "neighbor_numbers"):
            value = np.asarray(getattr(self, name), dtype=int)
            if value.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional.")
        center = np.asarray(self.center, dtype=float)
        if center.shape != (3,):
            raise ValueError(f"center must be (3,), got {center.shape}.")
        if self.cell is not None:
            cell = np.asarray(self.cell, dtype=float)
            if cell.shape != (3, 3):
                raise ValueError(f"cell must be (3, 3), got {cell.shape}.")
        if self.pbc is not None:
            pbc = np.asarray(self.pbc, dtype=bool)
            if pbc.shape != (3,):
                raise ValueError(f"pbc must be (3,), got {pbc.shape}.")
        if len(self.core_positions) == 0:
            raise ValueError("The core set must not be empty.")
        if len(self.neighbor_positions) == 0:
            raise ValueError("The first-neighbour shell must not be empty.")
        if not np.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError(f"scale must be positive, got {self.scale}.")
        if not np.isfinite(self.skin) or self.skin < 0.0:
            raise ValueError(f"skin must be non-negative, got {self.skin}.")
        if not np.isfinite(self.delta_nbr) or self.delta_nbr < 0.0:
            raise ValueError(
                f"delta_nbr must be non-negative, got {self.delta_nbr}."
            )

    @property
    def core_size(self) -> int:
        """Return the number of core atoms."""
        return int(len(self.core_positions))

    @property
    def radius(self) -> float:
        """Return the direction-sphere radius ``r_s``.

        Note:
            Used only by the optional direction-level steric filter of
            Algorithm 1, which the default protocol leaves disabled: the
            present construction enumerates every grid point and enforces
            steric exclusion downstream, so ``r_s`` enters no default
            computation. It is kept because the extension is specified and
            recorded in the protocol.
        """
        cov = np.asarray(COV_R[np.asarray(self.core_numbers, dtype=int)])
        return float(np.max(cov)) * float(self.scale)

    @property
    def filter_positions(self) -> np.ndarray:
        """Return the positions of the steric filter set ``P(s)``.

        Note:
            Like :attr:`radius`, this is consumed only by the disabled
            direction-level filter of Algorithm 1.
        """
        if self.core_size == 1:
            return np.asarray(self.neighbor_positions, dtype=float)
        return np.vstack(
            (
                np.asarray(self.core_positions, dtype=float),
                np.asarray(self.neighbor_positions, dtype=float),
            )
        )

    @property
    def normal(self) -> np.ndarray:
        """Return the outward unit normal of the site.

        The normal points from the centroid of the local atom cloud (core set
        plus first-neighbour shell, in minimum-image representation) towards
        the site centre. On a terrace the shell lies around and below the
        centre, so the vector points out of the surface; at a cluster vertex
        it points away from the cluster. It only restricts the approach
        directions when the hemisphere option of the sampling protocol is
        enabled.

        Raises:
            ValueError: If the local environment is centrosymmetric about the
                site centre and no unique 2D sheet normal exists.
        """
        cached = self._normal_cache
        if cached is not None:
            return cached.copy()
        center = np.asarray(self.center, dtype=float)
        core_pos = np.asarray(self.core_positions, dtype=float)
        nbr_pos = np.asarray(self.neighbor_positions, dtype=float)
        if is_periodic(self.cell, self.pbc):
            assert self.cell is not None
            core_rel = displacements_mic(core_pos - center, self.cell, self.pbc)
            core_cov = np.asarray(
                COV_R[np.asarray(self.core_numbers, dtype=int)], dtype=float
            )
            nbr_cov = np.asarray(
                COV_R[np.asarray(self.neighbor_numbers, dtype=int)], dtype=float
            )
            base_rel = displacements_mic(
                np.vstack((core_pos, nbr_pos)) - center, self.cell, self.pbc
            )
            base_cov = np.concatenate((core_cov, nbr_cov))
            max_core_r = float(np.linalg.norm(core_rel, axis=1).max())
            reach = (
                max_core_r
                + float(core_cov.max())
                + float(base_cov.max())
                + float(self.delta_nbr)
            )
            shifts = _lattice_shifts(self.cell, self.pbc, reach)
            cand_rel = (
                base_rel[None, :, :] + shifts[:, None, :]
            ).reshape(-1, 3)
            cand_cov = np.tile(base_cov, len(shifts))
            diff = np.linalg.norm(
                cand_rel[:, None, :] - core_rel[None, :, :], axis=-1
            )
            not_core = diff.min(axis=1) > 1e-5
            cutoff = (
                cand_cov[:, None]
                + core_cov[None, :]
                + float(self.delta_nbr)
            )
            bonded = np.any(diff < cutoff, axis=1) & not_core
            if np.any(bonded):
                offsets = np.vstack((core_rel, cand_rel[bonded]))
            else:
                cloud = np.vstack((core_pos, nbr_pos))
                offsets = displacements_mic(cloud - center, self.cell, self.pbc)
        else:
            cloud = np.vstack((core_pos, nbr_pos))
            offsets = cloud - center
        vector = -offsets.mean(axis=0)
        norm = float(np.linalg.norm(vector))
        if norm < 1e-6:
            # 2D centrosymmetric monolayer (e.g. graphene): use the unit
            # vector perpendicular to the two periodic lattice vectors.
            if (
                self.cell is not None
                and self.pbc is not None
                and int(np.sum(np.asarray(self.pbc, dtype=bool))) >= 2
            ):
                pbc_b = np.asarray(self.pbc, dtype=bool)
                cell_arr = np.asarray(self.cell, dtype=float)
                sheet_n: np.ndarray | None = None
                if int(np.sum(pbc_b)) == 2:
                    p_vecs = cell_arr[pbc_b]
                    cand = np.cross(p_vecs[0], p_vecs[1])
                    s_norm = float(np.linalg.norm(cand))
                    if s_norm > 1e-12:
                        sheet_n = cand / s_norm
                else:
                    # pbc=TTT 2D monolayer with vacuum: normal from SVD of the
                    # coplanar core+shell cloud when strictly planar.
                    centered = offsets - offsets.mean(axis=0)
                    _, sv, vt = np.linalg.svd(centered, full_matrices=False)
                    if len(sv) >= 3 and sv[0] > 1e-6 and sv[2] < 1e-4 * sv[0]:
                        sheet_n = vt[2] / max(
                            float(np.linalg.norm(vt[2])), 1e-12
                        )
                if sheet_n is not None:
                    if abs(float(sheet_n[2])) > 1e-9:
                        if sheet_n[2] < 0.0:
                            sheet_n = -sheet_n
                    elif sheet_n[int(np.argmax(np.abs(sheet_n)))] < 0.0:
                        sheet_n = -sheet_n
                    object.__setattr__(self, "_normal_cache", sheet_n)
                    return sheet_n.copy()
            raise ValueError(
                "The site has no outward normal: its core and shell are "
                "centrosymmetric about the centre."
            )
        unit = vector / norm
        object.__setattr__(self, "_normal_cache", unit)
        return unit.copy()


def build_site(
    atoms: Atoms,
    core: np.ndarray | Sequence[int] | int,
    *,
    neighbors: np.ndarray | Sequence[int] | None = None,
    origin: object | None = None,
    scale: float | None = None,
    skin: float | None = None,
    delta_nbr: float = DELTA_NBR,
    max_core_size: int | None = MAX_CORE_SIZE,
    center_hint: np.ndarray | Sequence[float] | None = None,
    n_clean_substrate: int | None = None,
) -> SiteGeometry:
    """Build the geometry of one adsorption site.

    Args:
        atoms: Substrate structure.
        core: Core atom indices (one atom for a top site, two for a bridge,
            three or four for a hollow, and any finite size ``|C_s| >= 1``
            when ``max_core_size=None``).
        neighbors: First-neighbour shell indices. Detected from covalent radii
            when ``None``.
        origin: Optional ``graphatoms`` ``System``/``Cluster`` used for the
            neighbour lookup instead of the covalent-radius detection.
        scale: Direction-sphere scale factor. Defaults to the value tabulated
            in the manuscript for the core size.
        skin: Steric margin. Defaults to the tabulated value for the core size.
        delta_nbr: Neighbour-detection tolerance in Angstrom.
        max_core_size: Upper cap on ``|C_s|``, or ``None`` for arbitrary finite
            core size.
        center_hint: Optional Cartesian hint selecting a specific periodic
            image realization of a multi-atom core (e.g. ``fcc`` vs ``hcp`` on
            small supercells).
        n_clean_substrate: Optional clean-substrate atom count used to exclude
            pre-adsorbed atoms from the first-neighbour shell. When ``None``,
            falls back to ``atoms.info["n_clean_substrate"]`` or
            ``atoms.info["n_substrate"]`` when present.

    Returns:
        SiteGeometry: The site geometry.

    Raises:
        ValueError: If the core is empty, out of range, larger than
            ``MAX_CORE_SIZE``, or has no first-neighbour shell.
    """
    if not isinstance(atoms, Atoms):
        raise TypeError(f"atoms must be an ase.Atoms, got {type(atoms)}.")
    core_array = np.unique(np.asarray(core, dtype=int))
    if core_array.size == 0:
        raise ValueError("The core set must not be empty.")
    if max_core_size is not None and core_array.size > int(max_core_size):
        raise ValueError(
            "The core size must be less than or equal to "
            f"{max_core_size}, got {core_array.size}."
        )
    if core_array[0] < 0 or core_array[-1] >= len(atoms):
        raise ValueError(
            f"Core indices must be in [0, {len(atoms)}), got {core_array}."
        )

    if neighbors is None:
        neighbor_array = first_neighbor_shell(
            atoms,
            core_array,
            delta_nbr=delta_nbr,
            origin=origin,
        )
        info_n = (
            n_clean_substrate
            if n_clean_substrate is not None
            else atoms.info.get(
                "n_clean_substrate", atoms.info.get("n_substrate")
            )
        )
        if (
            isinstance(info_n, (int, np.integer))
            and 0 < int(info_n) < len(atoms)
            and bool(np.all(core_array < int(info_n)))
        ):
            sub_only = neighbor_array[neighbor_array < int(info_n)]
            if sub_only.size > 0:
                neighbor_array = sub_only
    else:
        neighbor_array = np.unique(np.asarray(neighbors, dtype=int))
        neighbor_array = np.setdiff1d(neighbor_array, core_array)
    if neighbor_array.size == 0:
        raise ValueError(
            f"No first-neighbour shell found for the core {core_array}."
        )
    if neighbor_array[0] < 0 or neighbor_array[-1] >= len(atoms):
        raise ValueError(
            "Neighbour indices must be in "
            f"[0, {len(atoms)}), got {neighbor_array}."
        )

    cell = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if not is_periodic(cell, pbc):
        cell_arg, pbc_arg = None, None
    else:
        cell_arg, pbc_arg = cell, pbc

    core_positions = np.asarray(atoms.positions[core_array], dtype=float)
    neighbor_positions = np.asarray(
        atoms.positions[neighbor_array], dtype=float
    )
    hint_arr = (
        None
        if center_hint is None
        else np.asarray(center_hint, dtype=float).reshape(3)
    )
    center = mean_mic(core_positions, cell_arg, pbc_arg, center_hint=hint_arr)

    return SiteGeometry(
        core_indices=core_array,
        neighbor_indices=neighbor_array,
        core_positions=core_positions,
        neighbor_positions=neighbor_positions,
        core_numbers=np.asarray(atoms.numbers[core_array], dtype=int),
        neighbor_numbers=np.asarray(atoms.numbers[neighbor_array], dtype=int),
        center=center,
        cell=cell_arg,
        pbc=pbc_arg,
        scale=default_scale(core_array.size) if scale is None else float(scale),
        skin=default_skin(core_array.size) if skin is None else float(skin),
        delta_nbr=float(delta_nbr),
    )
