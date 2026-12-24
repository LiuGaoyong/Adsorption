"""GraphAtoms system classes with the geometric tolerances of the method.

The construction and the analysis use one set of geometric tolerances:

``bond_delta``
    Bond tolerance ``delta`` of the bond graph, ``r_ab < R_a + R_b + delta``.
    GraphAtoms applies it when it builds the bond list (``plus_factor``); it
    is recorded here so that the whole set lives in one place.
``floor_scale``
    Coefficient of the pairwise floor ``f_ab = scale * sigma_ab``, the zero
    crossing of the KIM universal Lennard-Jones model at ``scale = 1``
    (``2**(-1/6) (R_a + R_b)``). It defines the screen
    ``min (r_ab - f_ab) >= 0`` over the substrate-adsorbate pairs, the
    contact distance and the adaptive lower end point.
``bond_scale``, ``desorb_scale``, ``max_substrate_shift``
    Thresholds of the geometric label of a relaxed structure.
``fingerprint_cut``, ``fingerprint_length``, ``tau_f``, ``tau_e``
    Capping distance and block length of the distance fingerprint and the
    tolerances that identify two relaxed structures as one minimum.
``d_floor``, ``d_pad``
    Ends of the adaptive distance array, ``max(d*, d_floor)`` and
    ``rho_c + d_pad``.

:class:`GeometricToleranceMixin` turns these into methods of a structure, and
:class:`SysGraph`, :class:`System`, :class:`Cluster` and :class:`Gas` combine
the mixin with the GraphAtoms classes of the same name. Methods that need an
interface read ``is_adsorbate``: atoms flagged ``True`` are the adsorbate and
the rest is the substrate.

Example:
    >>> import numpy as np
    >>> from ase.build import fcc111, molecule
    >>> from adsorption.system import System
    >>> slab = fcc111("Cu", (2, 2, 3), vacuum=8.0)
    >>> co = molecule("CO")
    >>> co.translate(slab.positions[-1] + [0, 0, 2.5] - co.positions[1])
    >>> system = System.from_ase(
    ...     slab + co, is_adsorbate=np.arange(14) >= 12
    ... )
    >>> bool(system.passes_screen())
    True
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from ase import Atoms
from graphatoms.system import Cluster as _Cluster
from graphatoms.system import Gas as _Gas
from graphatoms.system import SysGraph as _SysGraph
from graphatoms.system import System as _System

from adsorption.analysis.basins import fingerprint as _fingerprint
from adsorption.analysis.labels import LabelThresholds, label_structure
from adsorption.filters.geometry import cross_pairs as _cross_pairs
from adsorption.geometry.contact import (
    _floor_table,
    adaptive_contact,
    adaptive_environment,
)
from adsorption.geometry.contact import adsorbate_radius as _radius
from adsorption.geometry.contact import contact_distance as _contact_distance
from adsorption.geometry.distance import distance_array
from adsorption.geometry.quaternion import apply_quaternion
from adsorption.geometry.site import build_site

__all__ = [
    "Cluster",
    "Gas",
    "GeometricTolerance",
    "GeometricToleranceMixin",
    "SysGraph",
    "System",
]


@dataclass(frozen=True)
class GeometricTolerance:
    """The geometric tolerances of the construction and the analysis.

    Attributes:
        bond_delta: Bond tolerance of the bond graph, in Angstrom.
        floor_scale: Coefficient of the pairwise Lennard-Jones floor.
        bond_scale: Intramolecular bond threshold, in covalent-radius sums.
        desorb_scale: Desorption threshold, in covalent-radius sums.
        max_substrate_shift: Largest substrate displacement of an
            unreconstructed surface, in Angstrom.
        fingerprint_cut: Capping distance of the fingerprint, in Angstrom.
        fingerprint_length: Distances kept per element pair.
        tau_f: Fingerprint tolerance, in Angstrom.
        tau_e: Energy tolerance, in eV.
        d_floor: Smallest lower end point of the adaptive array.
        d_pad: Distance added to ``rho_c`` for the adaptive upper end point.
    """

    bond_delta: float = 0.3
    floor_scale: float = 1.0
    bond_scale: float = 1.25
    desorb_scale: float = 1.5
    max_substrate_shift: float = 1.0
    fingerprint_cut: float = 6.0
    fingerprint_length: int = 32
    tau_f: float = 0.2
    tau_e: float = 0.05
    d_floor: float = 0.5
    d_pad: float = 3.0

    def __post_init__(self) -> None:
        """Validate the tolerances."""
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}.")
        for name in ("floor_scale", "bond_scale", "desorb_scale"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive.")
        if int(self.fingerprint_length) < 1:
            raise ValueError("fingerprint_length must be positive.")

    def tight(self) -> GeometricTolerance:
        """Return the tighter identification setting (0.1 A, 0.02 eV)."""
        return replace(self, tau_f=0.1, tau_e=0.02)

    @property
    def label_thresholds(self) -> LabelThresholds:
        """Return the thresholds of the geometric label."""
        return LabelThresholds(
            bond_scale=self.bond_scale,
            desorb_scale=self.desorb_scale,
            max_substrate_shift=self.max_substrate_shift,
        )


class GeometricToleranceMixin:
    """Geometric-tolerance methods for a GraphAtoms structure.

    The mixin owns no field. It reads ``numbers``, ``positions``, ``cell``,
    ``pbc``, ``energy`` and ``is_adsorbate`` of the class it is mixed into,
    and its defaults come from the class attribute :attr:`tolerance`.
    """

    tolerance: ClassVar[GeometricTolerance] = GeometricTolerance()

    if TYPE_CHECKING:
        numbers: Any
        positions: Any
        cell: Any
        pbc: Any
        energy: float | None
        is_adsorbate: Any

    # -- partition ----------------------------------------------------------

    def _atoms(self, mask: np.ndarray | None = None) -> Atoms:
        """Return the selected atoms as a bare ``ase.Atoms``."""
        numbers = np.asarray(self.numbers, dtype=int)
        positions = np.asarray(self.positions, dtype=float)
        if mask is not None:
            numbers, positions = numbers[mask], positions[mask]
        has_cell = self.cell is not None
        return Atoms(
            numbers=numbers,
            positions=positions,
            cell=np.asarray(self.cell, dtype=float) if has_cell else None,
            pbc=(
                np.asarray(self.pbc, dtype=bool)
                if has_cell and self.pbc is not None
                else False
            ),
        )

    def _adsorbate_mask(self, required: bool = True) -> np.ndarray:
        """Return the adsorbate mask, all ``False`` when it is not set."""
        if self.is_adsorbate is None:
            if required:
                raise ValueError(
                    "is_adsorbate is not set, so the structure has no "
                    "substrate-adsorbate interface."
                )
            return np.zeros(len(self.numbers), dtype=bool)
        mask = np.asarray(self.is_adsorbate, dtype=bool)
        if required and not (0 < int(mask.sum()) < len(mask)):
            raise ValueError(
                "is_adsorbate must flag some but not all atoms, got "
                f"{int(mask.sum())} of {len(mask)}."
            )
        return mask

    def substrate_atoms(self) -> Atoms:
        """Return the substrate, i.e. every atom not flagged as adsorbate."""
        return self._atoms(~self._adsorbate_mask(required=False))

    def adsorbate_atoms(self) -> Atoms:
        """Return the adsorbate atoms."""
        return self._atoms(self._adsorbate_mask())

    def split_atoms(self) -> tuple[Atoms, int]:
        """Return the structure with the substrate first and its size."""
        mask = self._adsorbate_mask()
        order = np.concatenate([np.flatnonzero(~mask), np.flatnonzero(mask)])
        atoms = self._atoms()[order]
        return atoms, int((~mask).sum())

    # -- floors and screen --------------------------------------------------

    def _scale(self, scale: float | None) -> float:
        return float(self.tolerance.floor_scale if scale is None else scale)

    def pair_floors(
        self,
        left: Sequence[int] | np.ndarray,
        right: Sequence[int] | np.ndarray,
        *,
        scale: float | None = None,
    ) -> np.ndarray:
        """Return the matrix of pairwise floors ``f_ab``, in Angstrom.

        Args:
            left: Atomic numbers of the rows.
            right: Atomic numbers of the columns.
            scale: Floor coefficient; ``tolerance.floor_scale`` when ``None``.

        Returns:
            np.ndarray: Shape ``(len(left), len(right))``.
        """
        return _floor_table(
            np.asarray(left, dtype=int).ravel(),
            np.asarray(right, dtype=int).ravel(),
            scale=self._scale(scale),
            sigma=None,
        )

    def interface_slack(self, *, scale: float | None = None) -> float:
        """Return ``min (r_ab - f_ab)`` over the substrate-adsorbate pairs.

        Periodic images are included through the minimum image; pairs
        farther apart than every floor do not enter.

        Args:
            scale: Floor coefficient; ``tolerance.floor_scale`` when ``None``.

        Returns:
            float: The smallest slack in Angstrom, ``inf`` without close pairs.
        """
        atoms, n_substrate = self.split_atoms()
        numbers = np.asarray(atoms.numbers, dtype=int)
        substrate_kinds, substrate_index = np.unique(
            numbers[:n_substrate], return_inverse=True
        )
        adsorbate_kinds, adsorbate_index = np.unique(
            numbers[n_substrate:], return_inverse=True
        )
        table = self.pair_floors(substrate_kinds, adsorbate_kinds, scale=scale)
        left, right, distance = _cross_pairs(
            atoms.positions[:n_substrate],
            atoms.positions[n_substrate:],
            atoms.cell.array,
            atoms.pbc,
            1.05 * float(table.max()),
        )
        if len(left) == 0:
            return float("inf")
        floors = table[substrate_index[left], adsorbate_index[right]]
        return float(np.min(distance - floors))

    def passes_screen(self, *, scale: float | None = None) -> bool:
        """Return whether no substrate-adsorbate pair is below its floor."""
        return self.interface_slack(scale=scale) >= 0.0

    # -- distances ----------------------------------------------------------

    def _substrate_local(
        self, core: Sequence[int] | np.ndarray | int
    ) -> list[int]:
        """Map core indices of the whole structure onto the substrate."""
        mask = self._adsorbate_mask(required=False)
        lookup = np.full(len(mask), -1, dtype=int)
        lookup[~mask] = np.arange(int((~mask).sum()))
        indices = np.atleast_1d(np.asarray(core, dtype=int))
        local = lookup[indices]
        if np.any(local < 0):
            raise ValueError("Core atoms must belong to the substrate.")
        return [int(value) for value in local]

    def site_center(self, core: Sequence[int] | np.ndarray | int) -> np.ndarray:
        """Return the centre of the site with the given core atoms."""
        site = build_site(self.substrate_atoms(), self._substrate_local(core))
        return np.asarray(site.center, dtype=float)

    def contact_distance(
        self,
        core: Sequence[int] | np.ndarray | int,
        adsorbate_numbers: Sequence[int] | np.ndarray | None = None,
        *,
        scale: float | None = None,
    ) -> float:
        """Return the probe contact distance of a site.

        Args:
            core: Core atom indices in the whole structure.
            adsorbate_numbers: Atomic numbers of the adsorbate; those of the
                flagged adsorbate when ``None``.
            scale: Floor coefficient; ``tolerance.floor_scale`` when ``None``.

        Returns:
            float: The contact distance in Angstrom.
        """
        if adsorbate_numbers is None:
            adsorbate_numbers = self.adsorbate_atoms().numbers
        site = build_site(self.substrate_atoms(), self._substrate_local(core))
        return _contact_distance(
            site, adsorbate_numbers, scale=self._scale(scale)
        )

    def adsorbate_radius(self, adsorbate: Atoms | None = None) -> float:
        """Return ``rho_c`` of the given or the flagged adsorbate."""
        molecule = self.adsorbate_atoms() if adsorbate is None else adsorbate
        return _radius(molecule)

    def adaptive_bounds(
        self,
        center: Sequence[float] | np.ndarray,
        directions: Sequence[Sequence[float]] | np.ndarray,
        adsorbate: Atoms | None = None,
        quaternion: Sequence[float] | np.ndarray | None = None,
        *,
        scale: float | None = None,
        d_floor: float | None = None,
        d_pad: float | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Return the ends of the adaptive distance array.

        The adsorbate is anchored at its centre of mass, rotated by
        ``quaternion`` and moved along each direction from ``center``; the
        substrate is every atom not flagged as adsorbate.

        Args:
            center: Site centre, shape ``(3,)``.
            directions: Unit approach directions, shape ``(n, 3)``.
            adsorbate: The rigid adsorbate; the flagged atoms when ``None``.
            quaternion: Unit quaternion ``(w, x, y, z)``; the identity when
                ``None``.
            scale: Floor coefficient; ``tolerance.floor_scale`` when ``None``.
            d_floor: Smallest lower end point; ``tolerance.d_floor`` when
                ``None``.
            d_pad: Upper padding; ``tolerance.d_pad`` when ``None``.

        Returns:
            tuple[np.ndarray, float, np.ndarray]: The lower end points
            ``max(d*, d_floor)`` per direction, the upper end point
            ``rho_c + d_pad`` and the mask of blocked directions.
        """
        molecule = self.adsorbate_atoms() if adsorbate is None else adsorbate
        floor = self.tolerance.d_floor if d_floor is None else float(d_floor)
        pad = self.tolerance.d_pad if d_pad is None else float(d_pad)
        body = np.asarray(molecule.positions, dtype=float) - np.asarray(
            molecule.get_center_of_mass(), dtype=float
        )
        if quaternion is not None:
            body = apply_quaternion(np.asarray(quaternion, dtype=float), body)
        high = _radius(molecule) + pad
        substrate = self.substrate_atoms()
        table = self.pair_floors(
            np.unique(substrate.numbers),
            np.unique(molecule.numbers),
            scale=scale,
        )
        reach = (
            high
            + float(np.linalg.norm(body, axis=1).max())
            + float(table.max())
        )
        offsets, numbers = adaptive_environment(
            substrate.positions,
            substrate.numbers,
            np.asarray(center, dtype=float),
            reach,
            cell=substrate.cell.array if substrate.pbc.any() else None,
            pbc=substrate.pbc,
        )
        d_star = adaptive_contact(
            offsets,
            numbers,
            np.atleast_2d(np.asarray(directions, dtype=float)),
            body,
            molecule.numbers,
            scale=self._scale(scale),
        )
        low = np.maximum(d_star, floor)
        return low, high, low > high

    def adaptive_distances(
        self,
        center: Sequence[float] | np.ndarray,
        directions: Sequence[Sequence[float]] | np.ndarray,
        n_d: int,
        adsorbate: Atoms | None = None,
        quaternion: Sequence[float] | np.ndarray | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Return ``n_d`` evenly spaced distances per direction.

        Args:
            center: Site centre, shape ``(3,)``.
            directions: Unit approach directions, shape ``(n, 3)``.
            n_d: Number of distances per direction.
            adsorbate: The rigid adsorbate; the flagged atoms when ``None``.
            quaternion: Unit quaternion of the adsorbate.
            **kwargs: ``scale``, ``d_floor`` and ``d_pad`` of
                :meth:`adaptive_bounds`.

        Returns:
            np.ndarray: Shape ``(n, n_d)``; a blocked direction repeats its
            lower end point.
        """
        lows, high, _ = self.adaptive_bounds(
            center, directions, adsorbate, quaternion, **kwargs
        )
        return np.stack(
            [
                np.full(int(n_d), low)
                if low >= high
                else distance_array(float(low), high, n=int(n_d))
                for low in lows
            ]
        )

    # -- analysis -----------------------------------------------------------

    def geometric_label(
        self,
        initial: GeometricToleranceMixin | Atoms,
    ) -> Mapping[str, Any]:
        """Classify this relaxed structure against its starting point.

        Args:
            initial: The starting structure, same atoms in the same order; an
                ``ase.Atoms`` must already have the substrate first.

        Returns:
            Mapping[str, Any]: The label and the measured quantities of
            :func:`adsorption.analysis.labels.label_structure`.
        """
        relaxed, n_substrate = self.split_atoms()
        if isinstance(initial, GeometricToleranceMixin):
            start, _ = initial.split_atoms()
        else:
            start = initial
        return label_structure(
            start, relaxed, n_substrate, self.tolerance.label_thresholds
        )

    def fingerprint(self) -> np.ndarray:
        """Return the sorted-distance fingerprint, in Angstrom."""
        atoms, n_substrate = self.split_atoms()
        return _fingerprint(
            atoms,
            n_substrate,
            r_cut=self.tolerance.fingerprint_cut,
            length=int(self.tolerance.fingerprint_length),
        )

    def is_same_minimum(
        self,
        other: GeometricToleranceMixin,
        *,
        tight: bool = False,
    ) -> bool:
        """Return whether two relaxed structures are linked as one minimum.

        The fingerprints must agree within ``tau_f`` in the maximum norm and
        the energies within ``tau_e``; the energy test is skipped when either
        energy is unknown.

        Args:
            other: The other relaxed structure of the same system.
            tight: Use the tighter setting of :meth:`GeometricTolerance.tight`.

        Returns:
            bool: Whether the two structures are linked.
        """
        tolerance = self.tolerance.tight() if tight else self.tolerance
        left, right = self.fingerprint(), other.fingerprint()
        if left.shape != right.shape:
            return False
        if float(np.abs(left - right).max()) > tolerance.tau_f:
            return False
        if self.energy is None or other.energy is None:
            return True
        return abs(float(self.energy) - float(other.energy)) <= tolerance.tau_e


class SysGraph(GeometricToleranceMixin, _SysGraph):
    """:class:`graphatoms.system.SysGraph` with the geometric tolerances."""


class System(GeometricToleranceMixin, _System):
    """:class:`graphatoms.system.System` with the geometric tolerances."""


class Cluster(GeometricToleranceMixin, _Cluster):
    """:class:`graphatoms.system.Cluster` with the geometric tolerances."""


class Gas(GeometricToleranceMixin, _Gas):
    """:class:`graphatoms.system.Gas` with the geometric tolerances."""
