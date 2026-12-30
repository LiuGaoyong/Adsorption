"""Equal-angle covering-radius sampling ladder (L1-L5) and inverse sizing.

Maps a single physically meaningful angular covering radius ``theta_cov``
(in degrees) onto matched sphere (``n_oa``), rotation (``n_rot``), and radial
(``d_step`` / ``n_d``) discretizations so the three grids remain balanced as
sampling density increases.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from adsorption.generate.sampling import (
    DEFAULT_D_CONTACT_SCALE,
    DEFAULT_D_FLOOR,
    DEFAULT_D_MAX,
    DEFAULT_D_MAX_RADIUS_SCALE,
    DEFAULT_D_MIN,
    DEFAULT_D_MIN_RADIUS_SCALE,
    DEFAULT_D_MODE,
    DEFAULT_D_PAD,
    DistanceMode,
    Sampling,
)
from adsorption.generate.orientation import OrientationShape
from adsorption.geometry.grids import DirectionGrid

__all__ = [
    "LADDER_RUNGS",
    "LadderLevel",
    "LadderRung",
    "coverage_radius_to_grid",
    "ladder_rung",
    "sampling_from_ladder",
]

type LadderLevel = Literal["L1", "L2", "L3", "L4", "L5"]


@dataclass(frozen=True)
class LadderRung:
    """One rung of the equal-angle covering-radius ladder.

    Attributes:
        level: Rung label (``"L1"``..``"L5"`` or ``"custom"``).
        theta_cov_deg: Angular covering radius in degrees on both ``S^2`` and
            ``SO(3)``.
        n_oa: Approach directions on the full sphere (halved automatically when
            ``hemisphere=True`` during binding).
        n_rot: Orientations on ``SO(3)`` (Super-Fibonacci).
        d_step: Radial anchor-distance step in Angstrom.
        n_d: Nominal radial point count for a 3.0 A span.
    """

    level: str
    theta_cov_deg: float
    n_oa: int
    n_rot: int
    d_step: float
    n_d: int


def coverage_radius_to_grid(
    theta_cov_deg: float,
    *,
    d_step: float | None = None,
    d_span: float = 3.0,
    level: str = "custom",
) -> LadderRung:
    """Invert an angular covering radius ``theta_cov_deg`` into grid counts.

    On the unit sphere ``S^2`` of area ``4*pi``, spherical caps of angular
    radius ``theta`` have area ``2*pi*(1 - cos(theta))``, giving the spherical
    Fibonacci count ``N_oa = ceil(1.25 * 4*pi / (2*pi*(1 - cos(theta))))``.
    On ``SO(3) ~ RP^3`` (unit-quaternion hemisphere volume ``pi^2`` in
    half-angle metric ``r = theta / 2``), the exact geodesic ball of radius
    ``r`` on unit ``S^3`` has volume ``2*pi*(r - 0.5*sin(2*r))`` (approaching
    ``(4*pi/3) * r^3`` at small angles), yielding
    ``N_rot = ceil(1.5 * pi^2 / V_{S^3}(theta/2))``. Note that the factor
    ``1.5`` is a compact budget-calibrated lower bound; empirical
    Super-Fibonacci covering radii are modestly larger than ``theta_cov_deg``.

    Args:
        theta_cov_deg: Target angular covering radius in degrees
            (``0 < theta_cov_deg <= 90``).
        d_step: Optional radial step in Angstrom. When ``None``, scales
            proportionally with ``theta_cov_deg`` (``0.25 A`` at ``20 deg``).
        d_span: Nominal radial span in Angstrom used to compute nominal
            ``n_d`` (default ``3.0`` A).
        level: Human-readable rung tag.

    Returns:
        LadderRung: Matched ``(n_oa, n_rot, d_step, n_d)`` parameters.

    Raises:
        ValueError: If ``theta_cov_deg``, ``d_step``, or ``d_span`` is invalid.
    """
    theta_deg = float(theta_cov_deg)
    if not math.isfinite(theta_deg) or not (0.0 < theta_deg <= 90.0):
        raise ValueError(
            f"theta_cov_deg must lie in (0, 90], got {theta_cov_deg!r}."
        )
    if not math.isfinite(d_span) or d_span <= 0.0:
        raise ValueError(f"d_span must be positive, got {d_span!r}.")

    theta = math.radians(theta_deg)
    # Spherical cap packing on S^2 (covering factor ~1.25 for Fibonacci).
    cap_area = 2.0 * math.pi * (1.0 - math.cos(theta))
    n_oa = max(4, int(math.ceil(1.25 * (4.0 * math.pi) / max(cap_area, 1e-12))))

    # Exact geodesic ball volume on unit S^3 / RP^3 (total volume pi^2) for
    # half-angle radius r = theta / 2: V(r) = 2*pi*(r - 0.5*sin(2*r)).
    half_angle = 0.5 * theta
    if half_angle < 1e-4:
        ball_vol = (
            (4.0 / 3.0)
            * math.pi
            * (half_angle**3)
            * (1.0 - 0.4 * half_angle * half_angle)
        )
    else:
        ball_vol = (
            2.0 * math.pi * (half_angle - 0.5 * math.sin(2.0 * half_angle))
        )
    n_rot = max(
        4, int(math.ceil(1.5 * (math.pi**2) / max(ball_vol, 1e-12)))
    )

    if d_step is None:
        step = round(max(0.05, min(0.75, 0.25 * (theta_deg / 20.0))), 4)
    else:
        step = float(d_step)
        if not math.isfinite(step) or step <= 0.0:
            raise ValueError(f"d_step must be positive, got {d_step!r}.")
    n_d = max(2, int(round(float(d_span) / step)) + 1)
    return LadderRung(
        level=str(level),
        theta_cov_deg=theta_deg,
        n_oa=n_oa,
        n_rot=n_rot,
        d_step=step,
        n_d=n_d,
    )


LADDER_RUNGS: dict[LadderLevel, LadderRung] = {
    "L1": LadderRung(
        level="L1",
        theta_cov_deg=58.6,
        n_oa=7,
        n_rot=71,
        d_step=0.50,
        n_d=7,
    ),
    "L2": LadderRung(
        level="L2",
        theta_cov_deg=45.1,
        n_oa=12,
        n_rot=141,
        d_step=0.35,
        n_d=10,
    ),
    "L3": LadderRung(
        level="L3",
        theta_cov_deg=31.3,
        n_oa=25,
        n_rot=438,
        d_step=0.25,
        n_d=13,
    ),
    "L4": LadderRung(
        level="L4",
        theta_cov_deg=22.2,
        n_oa=50,
        n_rot=1116,
        d_step=0.20,
        n_d=16,
    ),
    "L5": LadderRung(
        level="L5",
        theta_cov_deg=15.6,
        n_oa=100,
        n_rot=3200,
        d_step=0.15,
        n_d=21,
    ),
}
"""Exact convex-hull equal-covering-radius rungs from coarse L1 to fine L5.

Pairs spherical Fibonacci direction counts ``n_oa`` on ``S^2`` with
Super-Fibonacci quaternion counts ``n_rot`` on ``SO(3)`` whose exact
convex-hull covering radii agree within 0.2 deg (58.6 deg down to 15.6 deg).
Use :func:`coverage_radius_to_grid` for analytical inversion at arbitrary
custom target angles.
"""


def ladder_rung(level: str | float) -> LadderRung:
    """Resolve a rung name (``"L1"``..``"L5"``) or numeric angle in degrees."""
    if isinstance(level, (int, float)) and not isinstance(level, bool):
        return coverage_radius_to_grid(float(level))
    key = str(level).strip().upper()
    if key in LADDER_RUNGS:
        return LADDER_RUNGS[key]  # type: ignore[index]
    raise ValueError(
        f"Unknown ladder level {level!r}; expected one of "
        f"{tuple(LADDER_RUNGS)} or a positive angle in degrees."
    )


def sampling_from_ladder(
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
    """Construct a :class:`Sampling` protocol from a ladder rung or angle.

    Args:
        level: One of ``"L1"``..``"L5"`` or an arbitrary covering radius in
            degrees.
        hemisphere: Restrict approach directions to the outward hemisphere
            (default ``True``).
        include_normal: Anchor the exact site outward normal into the
            direction set (default ``True``).
        d_mode: ``"array"`` or ``"adaptive"``.
        d_min: Lower anchor distance bound (``None`` for contact distance).
        d_max: Upper anchor distance bound in Angstrom.
        d_min_radius_scale: Radius coefficient added to ``d_min``.
        d_max_radius_scale: Radius coefficient added to ``d_max``.
        d_step: Optional radial step override in Angstrom (defaults to the
            rung's bijective ``d_step``).
        d_floor: Adaptive lower floor in Angstrom.
        d_pad: Adaptive upper padding in Angstrom.
        d_contact_scale: Contact floor scale.
        orientation_kind: Rotation-set selection mode.
        grid: Optional custom direction grid.

    Returns:
        Sampling: Ready-to-bind sampling protocol.
    """
    rung = ladder_rung(level)
    eff_step = rung.d_step if d_step is None else float(d_step)
    return Sampling(
        n_oa=rung.n_oa,
        n_rot=rung.n_rot,
        n_d=rung.n_d,
        d_step=eff_step,
        d_min=d_min,
        d_max=d_max,
        d_min_radius_scale=d_min_radius_scale,
        d_max_radius_scale=d_max_radius_scale,
        d_contact_scale=d_contact_scale,
        hemisphere=hemisphere,
        include_normal=include_normal,
        d_mode=d_mode,
        d_floor=d_floor,
        d_pad=d_pad,
        orientation_kind=orientation_kind,
        grid=grid,
    )
