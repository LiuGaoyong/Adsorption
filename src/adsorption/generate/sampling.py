"""Sampling protocol: approach directions, orientations and distances.

A :class:`Sampling` object is the three-grid protocol of the construction:
``n_oa`` directions on the unit sphere, ``n_rot`` orientations on the rotation
set, and ``n_d`` anchor-centre distances. :meth:`Sampling.bind` resolves the
protocol against one rigid adsorbate on one site and returns a
:class:`BoundAdsorbate`, which is what the generator places.

Two parts of the protocol depend on the site:

* The lower distance bound. With ``d_min=None`` (the default) it is the
  hard-sphere contact distance of :func:`adsorption.geometry.contact_distance`,
  i.e. the anchor-centre distance at which a probe carrying the smallest
  adsorbate Lennard-Jones floor touches the core atoms. A fixed ``d_min`` in
  Angstrom restores the absolute array.
* The direction set. With ``hemisphere=True`` only the grid points on the
  outward side of the site (``u . n > 0`` with ``n`` the site normal) enter the
  enumeration; the realised ``n_oa`` is then about half the request. The
  default keeps the full sphere.

With ``d_mode="adaptive"`` the distance array depends on the direction and
the orientation as well: for every pair of them the generator takes the
smallest overlap-free anchor distance ``d*`` of
:func:`adsorption.geometry.adaptive_contact` and spaces ``n_d`` distances
evenly between ``max(d*, d_floor)`` and ``rho_c + d_pad``, with ``rho_c`` the
largest distance of an adsorbate atom from its centre of mass. The bound
adsorbate then only carries ``n_d`` and the upper end point.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from adsorption.generate.orientation import OrientationShape, build_orientation
from adsorption.geometry.contact import (
    DEFAULT_ADAPTIVE_D_FLOOR,
    DEFAULT_ADAPTIVE_D_PAD,
    adsorbate_radius,
    contact_distance,
)
from adsorption.geometry.distance import distance_array
from adsorption.geometry.grids import DirectionGrid, FibonacciGrid
from adsorption.geometry.rotation_sets import RotationSet
from adsorption.geometry.site import SiteGeometry

if TYPE_CHECKING:
    from adsorption.generate.adsorbate import RigidAdsorbate

__all__ = [
    "BoundAdsorbate",
    "DEFAULT_D_CONTACT_SCALE",
    "DEFAULT_D_FLOOR",
    "DEFAULT_D_MAX",
    "DEFAULT_D_MAX_RADIUS_SCALE",
    "DEFAULT_D_MIN",
    "DEFAULT_D_MIN_RADIUS_SCALE",
    "DEFAULT_D_MODE",
    "DEFAULT_D_PAD",
    "DEFAULT_HEMISPHERE",
    "DEFAULT_INCLUDE_NORMAL",
    "DEFAULT_N_D",
    "DEFAULT_N_OA",
    "DEFAULT_N_ROT",
    "DistanceMode",
    "Sampling",
]

type DistanceMode = Literal["array", "adaptive"]
"""``"array"``: one distance array per binding; ``"adaptive"``: one per
direction and orientation, starting at the smallest overlap-free distance."""

DEFAULT_D_MODE: DistanceMode = "array"
"""Default distance mode."""

DEFAULT_D_FLOOR = DEFAULT_ADAPTIVE_D_FLOOR
"""Default smallest lower end point of the adaptive array, in Angstrom."""

DEFAULT_D_PAD = DEFAULT_ADAPTIVE_D_PAD
"""Default distance added to ``rho_c`` for the adaptive upper end point."""

DEFAULT_N_OA = 200
"""Default number of approach directions (the protocol value of ``N``)."""

DEFAULT_N_ROT = 200
"""Default number of orientations (the protocol value of ``N_AB``)."""

DEFAULT_N_D = 12
"""Default length of the anchor-distance array (the protocol value of ``M``)."""

DEFAULT_D_MIN: float | None = None
"""Default lower bound of the anchor-distance array.

``None`` selects the hard-sphere contact distance of the site and adsorbate.
"""

DEFAULT_D_MAX = 3.0
"""Default upper bound of the anchor-distance array, in Angstrom."""

DEFAULT_D_MIN_RADIUS_SCALE = 0.0
"""Default radius coefficient added to the lower distance bound."""

DEFAULT_D_MAX_RADIUS_SCALE = 0.0
"""Default radius coefficient added to the upper distance bound."""

DEFAULT_D_CONTACT_SCALE = 1.0
"""Default coefficient of the pairwise floor used for the contact distance."""

DEFAULT_HEMISPHERE = False
"""Whether the direction set is restricted to the outward hemisphere."""

DEFAULT_INCLUDE_NORMAL = False
"""Whether the exact outward site normal is anchored into the direction set."""


@dataclass(frozen=True)
class BoundAdsorbate:
    """A rigid adsorbate bound to the three sampling grids.

    Attributes:
        rigid: The rigid adsorbate.
        directions: Unit approach directions, shape ``(n_oa, 3)``.
        orientation: The rotation set.
        distances: Anchor-centre distances, shape ``(n_d,)``. In the adaptive
            mode they only fix ``n_d``; the generator replaces them per
            direction and orientation.
        direction_indices: Index of every direction in the full grid, shape
            ``(n_oa,)``; the identity when the grid is unfiltered.
        d_mode: ``"array"`` or ``"adaptive"``.
        d_floor: Smallest lower end point of the adaptive array.
        d_hi: Upper end point of the adaptive array, ``rho_c + d_pad``.
        d_contact_scale: Coefficient of the pairwise floor used by the
            adaptive lower end point.
    """

    rigid: RigidAdsorbate
    directions: np.ndarray
    orientation: RotationSet
    distances: np.ndarray
    direction_indices: np.ndarray | None = None
    d_mode: DistanceMode = DEFAULT_D_MODE
    d_floor: float = DEFAULT_D_FLOOR
    d_hi: float | None = None
    d_contact_scale: float = 1.0

    def __post_init__(self) -> None:
        """Validate the grid shapes and sizes."""
        directions = np.asarray(self.directions, dtype=float)
        if directions.ndim != 2 or directions.shape[1] != 3:
            raise ValueError(
                f"directions must be (n, 3), got {directions.shape}."
            )
        if len(directions) == 0:
            raise ValueError("directions must not be empty.")
        if not np.all(np.isfinite(directions)):
            raise ValueError("directions must be finite.")
        distances = np.asarray(self.distances, dtype=float).ravel()
        if len(distances) == 0:
            raise ValueError("distances must not be empty.")
        if not np.all(np.isfinite(distances)):
            raise ValueError("distances must be finite.")
        if self.direction_indices is None:
            indices = np.arange(len(directions), dtype=int)
        else:
            indices = np.asarray(self.direction_indices, dtype=int).ravel()
            if len(indices) != len(directions):
                raise ValueError(
                    "direction_indices must match the directions, got "
                    f"{len(indices)} and {len(directions)}."
                )
        object.__setattr__(self, "directions", directions)
        object.__setattr__(self, "distances", distances)
        object.__setattr__(self, "direction_indices", indices)
        if self.d_mode not in ("array", "adaptive"):
            raise ValueError(f"Unknown d_mode: {self.d_mode!r}.")
        if self.d_mode == "adaptive" and self.d_hi is None:
            raise ValueError("An adaptive binding needs d_hi.")

    @property
    def adaptive(self) -> bool:
        """Return whether the distances depend on direction and orientation."""
        return self.d_mode == "adaptive"

    @property
    def n_oa(self) -> int:
        """Return the number of realised approach directions."""
        return int(len(self.directions))

    @property
    def n_rot(self) -> int:
        """Return the number of realised orientations."""
        return int(self.orientation.count())

    @property
    def n_d(self) -> int:
        """Return the number of realised distances."""
        return int(len(self.distances))

    def signature(self) -> Mapping[str, Any]:
        """Return the realised grid sizes of this binding.

        Unlike :meth:`Sampling.signature`, which records the *requested*
        protocol, these are the sizes that actually enter the candidate index
        (a single atom realises ``n_rot = 1`` whatever was requested, and a
        hemisphere binding realises about half the requested directions).

        Returns:
            Mapping[str, Any]: ``n_oa``, ``n_rot``, ``n_d``, the rotation set
            name and the realised distance bounds; in the adaptive mode the
            lower bound is ``"adaptive"`` and ``d_floor`` is added.
        """
        if self.adaptive:
            return {
                "n_oa": self.n_oa,
                "n_rot": self.n_rot,
                "n_d": self.n_d,
                "orientation": getattr(self.orientation, "name", ""),
                "d_min": "adaptive",
                "d_floor": float(self.d_floor),
                "d_max": float(self.d_hi),  # type: ignore[arg-type]
            }
        return {
            "n_oa": self.n_oa,
            "n_rot": self.n_rot,
            "n_d": self.n_d,
            "orientation": getattr(self.orientation, "name", ""),
            "d_min": float(self.distances.min()),
            "d_max": float(self.distances.max()),
        }


@dataclass(frozen=True)
class Sampling:
    """The three-grid sampling protocol.

    Attributes:
        n_oa: Requested number of approach directions (grid size ``N``).
        n_rot: Requested number of orientations; ignored when ``orientation``
            is given.
        n_d: Requested number of distances; ignored when ``distances`` is
            given.
        d_min: Lower bound of the distance array in Angstrom, or ``None`` for
            the hard-sphere contact distance of the site and adsorbate.
        d_max: Upper bound of the distance array, in Angstrom.
        d_min_radius_scale: Coefficient of the adsorbate radius added to
            the lower bound. With a centre-of-mass anchor the lowest adsorbate
            atom lies up to one radius below the anchor, which this term
            compensates.
        d_max_radius_scale: Coefficient of the adsorbate radius added to
            ``d_max``.
        d_contact_scale: Coefficient of the pairwise Lennard-Jones floor used
            by the contact distance; match it to the ``scale`` of the
            geometric screen.
        hemisphere: Whether to keep only the directions on the outward side
            of the site.
        include_normal: Whether to prepend the exact outward site normal
            ``n_s`` as a polar anchor direction whenever no retained grid ray
            lies within ``1e-3`` rad of ``n_s``.
        d_mode: ``"array"`` for one distance array per binding (the
            default), ``"adaptive"`` for one per direction and orientation.
        d_floor: Smallest lower end point of the adaptive array, in Angstrom.
        d_pad: Distance added to ``rho_c`` for the adaptive upper end point.
        distances: Explicit distance array; overrides the bounds.
        orientation: Explicit rotation set; overrides ``orientation_kind``
            and ``n_rot``.
        orientation_kind: How to build the rotation set.
        grid: Direction grid; the spherical Fibonacci lattice when ``None``.
    """

    n_oa: int = DEFAULT_N_OA
    n_rot: int = DEFAULT_N_ROT
    n_d: int = DEFAULT_N_D
    d_min: float | None = DEFAULT_D_MIN
    d_max: float = DEFAULT_D_MAX
    d_min_radius_scale: float = DEFAULT_D_MIN_RADIUS_SCALE
    d_max_radius_scale: float = DEFAULT_D_MAX_RADIUS_SCALE
    d_contact_scale: float = DEFAULT_D_CONTACT_SCALE
    hemisphere: bool = DEFAULT_HEMISPHERE
    include_normal: bool = DEFAULT_INCLUDE_NORMAL
    d_mode: DistanceMode = DEFAULT_D_MODE
    d_floor: float = DEFAULT_D_FLOOR
    d_pad: float = DEFAULT_D_PAD
    d_step: float | None = None
    distances: Sequence[float] | np.ndarray | None = None
    orientation: RotationSet | None = None
    orientation_kind: OrientationShape = "auto"
    grid: DirectionGrid | None = None

    @classmethod
    def from_ladder(
        cls,
        level: str | float,
        *,
        hemisphere: bool = True,
        include_normal: bool = True,
        d_mode: DistanceMode = DEFAULT_D_MODE,
        d_min: float | None = DEFAULT_D_MIN,
        d_max: float = DEFAULT_D_MAX,
        d_min_radius_scale: float = DEFAULT_D_MIN_RADIUS_SCALE,
        d_max_radius_scale: float = DEFAULT_D_MAX_RADIUS_SCALE,
        d_step: float | None = None,
        d_floor: float = DEFAULT_D_FLOOR,
        d_pad: float = DEFAULT_D_PAD,
        d_contact_scale: float = DEFAULT_D_CONTACT_SCALE,
        orientation_kind: OrientationShape = "auto",
        grid: DirectionGrid | None = None,
    ) -> Sampling:
        """Construct a balanced :class:`Sampling` from ladder rung or angle."""
        from adsorption.generate.ladder import (  # noqa: PLC0415
            sampling_from_ladder,
        )

        return sampling_from_ladder(
            level,
            hemisphere=hemisphere,
            include_normal=include_normal,
            d_mode=d_mode,
            d_min=d_min,
            d_max=d_max,
            d_min_radius_scale=d_min_radius_scale,
            d_max_radius_scale=d_max_radius_scale,
            d_step=d_step,
            d_floor=d_floor,
            d_pad=d_pad,
            d_contact_scale=d_contact_scale,
            orientation_kind=orientation_kind,
            grid=grid,
        )

    def __post_init__(self) -> None:
        """Validate the sizes and the scalar parameters."""
        if int(self.n_oa) < 1:
            raise ValueError(f"n_oa must be positive, got {self.n_oa}.")
        if self.orientation is None and int(self.n_rot) < 1:
            raise ValueError(f"n_rot must be positive, got {self.n_rot}.")
        if self.orientation is not None and int(self.orientation.count()) < 1:
            raise ValueError("orientation must contain at least one rotation.")
        for name in ("d_min_radius_scale", "d_max_radius_scale", "d_max"):
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}.")
        if self.d_min is not None:
            d_min = float(self.d_min)
            if not np.isfinite(d_min) or d_min < 0.0:
                raise ValueError(
                    f"d_min must be non-negative or None, got {self.d_min}."
                )
            if self.distances is None and float(self.d_max) < d_min:
                raise ValueError(
                    "d_max must be at least d_min, got "
                    f"{self.d_max} < {self.d_min}."
                )
        scale = float(self.d_contact_scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                f"d_contact_scale must be positive, got {self.d_contact_scale}."
            )
        if self.distances is not None:
            values = np.asarray(self.distances, dtype=float).ravel()
            if len(values) == 0:
                raise ValueError("distances must not be empty.")
            if not np.all(np.isfinite(values)):
                raise ValueError("distances must be finite.")
            object.__setattr__(self, "distances", values)
        if self.d_mode not in ("array", "adaptive"):
            raise ValueError(
                f"d_mode must be 'array' or 'adaptive', got {self.d_mode!r}."
            )
        for name in ("d_floor", "d_pad"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value}.")
        if self.d_step is not None:
            step = float(self.d_step)
            if not np.isfinite(step) or step <= 0.0:
                raise ValueError(
                    f"d_step must be positive or None, got {self.d_step}."
                )
        if self.d_mode == "adaptive" and self.distances is not None:
            raise ValueError(
                "An explicit distance array cannot be combined with "
                "d_mode='adaptive'."
            )

    @property
    def adaptive(self) -> bool:
        """Return whether the distances depend on direction and orientation."""
        return self.d_mode == "adaptive"

    @property
    def site_dependent(self) -> bool:
        """Return whether a binding depends on the site geometry.

        The contact-based lower bound and the hemisphere restriction both read
        the site, so a binding cannot be shared across sites when either is
        active.
        """
        return (
            bool(self.hemisphere)
            or bool(self.include_normal)
            or (
                self.distances is None
                and self.d_min is None
                and not self.adaptive
            )
        )

    def _directions(
        self,
        site: SiteGeometry | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the direction set and the grid indices it keeps."""
        grid: DirectionGrid = (
            FibonacciGrid() if self.grid is None else self.grid
        )
        points = np.asarray(grid.points(int(self.n_oa)), dtype=float)
        indices = np.arange(len(points), dtype=int)
        if self.hemisphere:
            if site is None:
                raise ValueError(
                    "hemisphere=True needs a site geometry to define the "
                    "normal."
                )
            normal = np.asarray(site.normal, dtype=float)
            keep = points @ normal > 0.0
            if not np.any(keep):
                if not self.include_normal:
                    raise ValueError(
                        "No direction of the grid lies in the outward "
                        "hemisphere."
                    )
                points = np.empty((0, 3), dtype=float)
                indices = np.empty(0, dtype=int)
            else:
                points, indices = points[keep], indices[keep]
        if self.include_normal:
            if site is None:
                raise ValueError(
                    "include_normal=True needs a site geometry to define the "
                    "normal."
                )
            normal = np.asarray(site.normal, dtype=float)
            normal = normal / float(np.linalg.norm(normal))
            if len(points) == 0 or not np.any(points @ normal > 1.0 - 5e-7):
                points = (
                    normal[None, :]
                    if len(points) == 0
                    else np.vstack((normal[None, :], points))
                )
                indices = np.concatenate((np.array([-1], dtype=int), indices))
        return points, indices

    def _distances(
        self,
        rigid: RigidAdsorbate,
        site: SiteGeometry | None,
    ) -> np.ndarray:
        """Return the anchor-distance array of one binding."""
        if self.distances is not None:
            return np.asarray(self.distances, dtype=float)
        if self.adaptive:
            high = self._adaptive_hi(rigid)
            span_hi = max(high, float(self.d_floor))
            if self.d_step is not None:
                n_pts = max(
                    2,
                    int(round((span_hi - float(self.d_floor)) / self.d_step))
                    + 1,
                )
            else:
                n_pts = int(self.n_d)
            return distance_array(
                float(self.d_floor),
                span_hi,
                n=n_pts,
            )
        if self.d_min is None:
            if site is None:
                raise ValueError(
                    "d_min=None needs a site geometry to define the contact "
                    "distance; pass d_min explicitly for a site-free binding."
                )
            d_min = contact_distance(
                site,
                rigid.atoms.numbers,
                scale=float(self.d_contact_scale),
            )
        else:
            d_min = float(self.d_min)
        d_max = float(self.d_max)
        if (
            float(self.d_min_radius_scale) != 0.0
            or float(self.d_max_radius_scale) != 0.0
        ):
            radius = adsorbate_radius(
                rigid.atoms, anchor=rigid.anchor.position
            )
            d_min += float(self.d_min_radius_scale) * radius
            d_max += float(self.d_max_radius_scale) * radius
        if d_max < d_min:
            raise ValueError(
                f"The distance array is empty: the lower bound {d_min:.3f} A "
                f"exceeds d_max={d_max:.3f} A. Raise d_max or set d_min."
            )
        if self.d_step is not None:
            if d_max <= d_min:
                n_pts = 1
            else:
                n_pts = max(
                    2, int(round((d_max - d_min) / float(self.d_step))) + 1
                )
            return distance_array(d_min, d_max, n=n_pts)
        return distance_array(d_min, d_max, n=int(self.n_d))

    def _adaptive_hi(self, rigid: RigidAdsorbate) -> float:
        """Return the adaptive upper end point ``rho_anchor + d_pad``."""
        return (
            adsorbate_radius(rigid.atoms, anchor=rigid.anchor.position)
            + float(self.d_pad)
        )

    def bind(
        self,
        rigid: RigidAdsorbate,
        site: SiteGeometry | None = None,
    ) -> BoundAdsorbate:
        """Bind the protocol to one rigid adsorbate on one site.

        Args:
            rigid: The rigid adsorbate.
            site: The site geometry. Required when the protocol is site
                dependent (see :attr:`site_dependent`).

        Returns:
            BoundAdsorbate: The adsorbate with its three grids.

        Raises:
            ValueError: If the rotation set or the distances are invalid, or a
                site-dependent protocol is bound without a site.
        """
        directions, indices = self._directions(site)
        if self.orientation is None:
            _, orientation = build_orientation(
                self.orientation_kind,
                rigid.atoms,
                n=int(self.n_rot),
            )
        else:
            orientation = self.orientation
        return BoundAdsorbate(
            rigid=rigid,
            directions=directions,
            orientation=orientation,
            distances=self._distances(rigid, site),
            direction_indices=indices,
            d_mode=self.d_mode,
            d_floor=float(self.d_floor),
            d_hi=self._adaptive_hi(rigid) if self.adaptive else None,
            d_contact_scale=float(self.d_contact_scale),
        )

    def with_n_oa(self, n_oa: int) -> Sampling:
        """Return a copy with a different number of approach directions.

        Args:
            n_oa: The new number of directions.

        Returns:
            Sampling: The copy.
        """
        return replace(self, n_oa=int(n_oa))

    def signature(self) -> Mapping[str, Any]:
        """Return a JSON-serialisable description of the requested protocol.

        ``n_rot`` is the requested orientation count; the realised count
        depends on the adsorbate (see :meth:`BoundAdsorbate.signature`).
        ``d_min`` is ``"contact"`` when the lower bound is the contact
        distance, and ``n_oa`` is the grid size, of which the hemisphere
        binding keeps a site-dependent subset.
        """
        sig: dict[str, Any] = {
            "n_oa": int(self.n_oa),
            "hemisphere": bool(self.hemisphere),
            "n_rot": (
                int(self.n_rot)
                if self.orientation is None
                else int(self.orientation.count())
            ),
            "n_rot_is_requested": self.orientation is None,
            "n_d": (
                int(self.n_d)
                if self.distances is None
                else int(len(np.asarray(self.distances, dtype=float).ravel()))
            ),
            "d_min": "contact" if self.d_min is None else float(self.d_min),
            "d_max": float(self.d_max),
            "d_min_radius_scale": float(self.d_min_radius_scale),
            "d_max_radius_scale": float(self.d_max_radius_scale),
            "d_contact_scale": float(self.d_contact_scale),
            "d_mode": self.d_mode,
            "d_floor": float(self.d_floor),
            "d_pad": float(self.d_pad),
            "orientation_kind": self.orientation_kind,
            "grid": getattr(self.grid, "name", "fibonacci"),
        }
        if self.include_normal:
            sig["include_normal"] = True
        if self.d_step is not None:
            sig["d_step"] = float(self.d_step)
        return sig
