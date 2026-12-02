"""Hard-sphere contact distances derived from the KIM Lennard-Jones radii.

The pairwise floor of the geometric screen and the lower bound of the
anchor-distance array share one table: the ``sigma`` of the OpenKIM universal
Lennard-Jones model, which is built from covalent radii
(``sigma_a = 2 R_a^cov / 2^(1/6)``). The floor of a pair is
``scale * sigma_ab`` with the Lorentz-Berthelot mean
``sigma_ab = (sigma_a + sigma_b) / 2``; at ``scale = 1`` it is the
Lennard-Jones zero crossing, ``0.89 (R_a^cov + R_b^cov)``.

:func:`contact_distance` turns that floor into an anchor-centre distance for a
site: the distance along the site normal at which a point probe carrying the
smallest adsorbate floor touches the core atoms. For a top site the core atom
sits at the centre and the contact distance is the floor itself; for a bridge
or hollow site the core atoms lie at an in-plane offset ``rho_k`` from the
centre, so the probe touches them lower, at ``sqrt(floor^2 - rho_k^2)``.

:func:`adaptive_contact` drops the probe and uses the placed molecule itself:
for one approach direction and one orientation it returns the smallest
anchor-centre distance ``d*`` from which every substrate-adsorbate pair,
periodic images included, clears its floor at ``d*`` and at every larger
distance. :func:`adaptive_bounds` turns ``d*`` into the two end points of the
adaptive distance array, ``max(d*, d_floor)`` and ``rho_c + d_pad``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
from ase import Atoms
from arrayff.potentials.pairwise.lj_kim import KIM_LJ_PARAMETERS

from adsorption.geometry.mic import displacements_mic, is_periodic
from adsorption.geometry.site import SiteGeometry

__all__ = [
    "DEFAULT_ADAPTIVE_D_FLOOR",
    "DEFAULT_ADAPTIVE_D_PAD",
    "DEFAULT_SIGMA",
    "adaptive_bounds",
    "adaptive_contact",
    "adaptive_environment",
    "adsorbate_radius",
    "contact_distance",
    "pair_floor",
]

DEFAULT_ADAPTIVE_D_FLOOR = 0.5
"""Smallest lower end point of the adaptive distance array, in Angstrom."""

DEFAULT_ADAPTIVE_D_PAD = 3.0
"""Distance added to the adsorbate radius for the upper end point."""

_DIRECTION_CHUNK = 64
"""Directions evaluated per block by :func:`adaptive_contact`."""

DEFAULT_SIGMA: Mapping[int, float] = {
    number: parameters[2] for number, parameters in KIM_LJ_PARAMETERS.items()
}
"""Per-element Lennard-Jones ``sigma`` in Angstrom (KIM universal model)."""


def pair_floor(
    left: int,
    right: int,
    *,
    scale: float = 1.0,
    sigma: Mapping[int, float] | None = None,
) -> float:
    """Return the hard-sphere floor of one element pair.

    Args:
        left: Atomic number of the first atom.
        right: Atomic number of the second atom.
        scale: Coefficient of the Lorentz-Berthelot ``sigma_ab``.
        sigma: Per-element ``sigma`` table; the KIM table when ``None``.

    Returns:
        float: ``scale * (sigma_left + sigma_right) / 2`` in Angstrom.

    Raises:
        KeyError: If an element has no ``sigma``.
        ValueError: If ``scale`` is not positive.
    """
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}.")
    table = DEFAULT_SIGMA if sigma is None else sigma
    try:
        left_sigma = float(table[int(left)])
        right_sigma = float(table[int(right)])
        return 0.5 * float(scale) * (left_sigma + right_sigma)
    except KeyError as error:
        raise KeyError(f"No sigma for Z={error.args[0]}.") from error


def contact_distance(
    site: SiteGeometry,
    adsorbate_numbers: Iterable[int],
    *,
    scale: float = 1.0,
    sigma: Mapping[int, float] | None = None,
) -> float:
    """Return the anchor-centre distance at which the probe touches the core.

    For every core atom ``k`` at in-plane offset ``rho_k = |R_k - O_s|`` the
    probe clears the atom along the site normal once
    ``d >= sqrt(max(f_k^2 - rho_k^2, 0))``, where ``f_k`` is the smallest
    floor between ``k`` and any heavy adsorbate element. Hydrogen is ignored
    unless the adsorbate consists of hydrogen only: the anchor sits on the
    heavy-atom skeleton, and a hydrogen floor would place the skeleton inside
    the core. The contact distance is the largest of these values, so the
    probe clears every core atom. Core atoms are assumed to lie in the plane
    through ``O_s`` perpendicular to the normal, which is exact for coplanar
    cores and conservative otherwise.

    Args:
        site: The site geometry.
        adsorbate_numbers: Atomic numbers of the adsorbate.
        scale: Coefficient of the pairwise floor.
        sigma: Per-element ``sigma`` table; the KIM table when ``None``.

    Returns:
        float: The contact distance in Angstrom.

    Raises:
        ValueError: If the adsorbate has no atoms.
    """
    numbers = sorted({int(value) for value in adsorbate_numbers})
    if len(numbers) == 0:
        raise ValueError("adsorbate_numbers must not be empty.")
    heavy = [number for number in numbers if number > 1]
    if heavy:
        numbers = heavy
    offsets = displacements_mic(
        np.asarray(site.core_positions, dtype=float)
        - np.asarray(site.center, dtype=float),
        site.cell,
        site.pbc,
    )
    rho = np.linalg.norm(offsets, axis=1)
    distance = 0.0
    for core_number, offset in zip(site.core_numbers, rho):
        floor = min(
            pair_floor(int(core_number), number, scale=scale, sigma=sigma)
            for number in numbers
        )
        distance = max(distance, float(np.sqrt(max(floor**2 - offset**2, 0.0))))
    return distance


def adsorbate_radius(atoms: Atoms) -> float:
    """Return ``rho_c``, the largest distance of an atom from the mass centre.

    Args:
        atoms: The rigid adsorbate.

    Returns:
        float: The radius in Angstrom; zero for a single atom.
    """
    if len(atoms) == 0:
        raise ValueError("The adsorbate has no atoms.")
    center = np.asarray(atoms.get_center_of_mass(), dtype=float)
    offsets = np.asarray(atoms.positions, dtype=float) - center
    return float(np.linalg.norm(offsets, axis=1).max())


def _floor_table(
    left: np.ndarray,
    right: np.ndarray,
    *,
    scale: float,
    sigma: Mapping[int, float] | None,
) -> np.ndarray:
    """Return the ``(len(left), len(right))`` matrix of pairwise floors."""
    left_unique, left_inverse = np.unique(left, return_inverse=True)
    right_unique, right_inverse = np.unique(right, return_inverse=True)
    table = np.array(
        [
            [
                pair_floor(int(a), int(b), scale=scale, sigma=sigma)
                for b in right_unique
            ]
            for a in left_unique
        ],
        dtype=float,
    ).reshape(len(left_unique), len(right_unique))
    return table[np.ix_(left_inverse.ravel(), right_inverse.ravel())]


def _translations(
    cell: np.ndarray | None,
    pbc: np.ndarray | None,
    reach: float,
) -> np.ndarray:
    """Return the lattice translations that can bring an image within reach.

    The offsets are minimum-image wrapped before the translations are added,
    so on a periodic axis of height ``h`` the repeats ``|n| <= ceil(reach /
    h) + 1`` cover every image within ``reach``.
    """
    if not is_periodic(cell, pbc):
        return np.zeros((1, 3), dtype=float)
    matrix = np.asarray(cell, dtype=float)
    mask = (
        np.ones(3, dtype=bool)
        if pbc is None
        else np.asarray(pbc, dtype=bool)
    )
    volume = abs(float(np.linalg.det(matrix)))
    ranges = []
    for axis in range(3):
        if not mask[axis]:
            ranges.append(np.zeros(1, dtype=int))
            continue
        other = [index for index in range(3) if index != axis]
        normal = np.cross(matrix[other[0]], matrix[other[1]])
        area = float(np.linalg.norm(normal))
        count = int(np.ceil(reach * area / volume)) + 1
        ranges.append(np.arange(-count, count + 1, dtype=int))
    grid = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid.astype(float) @ matrix


def adaptive_environment(
    substrate_positions: np.ndarray,
    substrate_numbers: np.ndarray,
    center: np.ndarray,
    reach: float,
    *,
    cell: np.ndarray | None = None,
    pbc: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the substrate images that can constrain an adaptive placement.

    Args:
        substrate_positions: Substrate positions, shape ``(n, 3)``.
        substrate_numbers: Substrate atomic numbers, shape ``(n,)``.
        center: Site centre, shape ``(3,)``.
        reach: Radius around the centre beyond which no image can come
            within its floor of an adsorbate atom.
        cell: Optional ``(3, 3)`` cell matrix.
        pbc: Optional ``(3,)`` periodic-axis mask.

    Returns:
        tuple[np.ndarray, np.ndarray]: The offsets ``center - image`` of the
        images within ``reach``, shape ``(s, 3)``, and their atomic numbers.
    """
    positions = np.asarray(substrate_positions, dtype=float).reshape(-1, 3)
    numbers = np.asarray(substrate_numbers, dtype=int).ravel()
    if len(positions) != len(numbers):
        raise ValueError("substrate positions and numbers must match.")
    if not np.isfinite(reach) or reach < 0.0:
        raise ValueError(f"reach must be non-negative, got {reach}.")
    offsets = displacements_mic(
        np.asarray(center, dtype=float)[None, :] - positions, cell, pbc
    )
    shifts = _translations(cell, pbc, float(reach))
    images = (offsets[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
    image_numbers = np.repeat(numbers, len(shifts))
    keep = np.linalg.norm(images, axis=1) <= float(reach)
    return images[keep], image_numbers[keep]


def adaptive_contact(
    offsets: np.ndarray,
    substrate_numbers: np.ndarray,
    directions: np.ndarray,
    body: np.ndarray,
    body_numbers: np.ndarray,
    *,
    scale: float = 1.0,
    sigma: Mapping[int, float] | None = None,
) -> np.ndarray:
    """Return the smallest overlap-free anchor distance of every direction.

    With the anchor at ``O + d n`` an adsorbate atom sits at ``O + d n + u_b``
    (``u_b`` the rotated body vector) and its distance to a substrate image
    at ``r_a`` is ``|w + d n|`` with ``w = O - r_a + u_b``. Writing
    ``s = w . n`` and ``p^2 = |w|^2 - s^2``, the pair is below its floor
    ``f_ab`` only for ``d`` inside ``(-s - q, -s + q)`` with
    ``q = sqrt(f_ab^2 - p^2)``, and never when ``p >= f_ab``. The returned
    ``d*`` is the largest upper root over all pairs, so every pair clears its
    floor at ``d*`` and at every larger distance.

    Args:
        offsets: ``center - image`` of the substrate images, shape ``(s, 3)``
            (see :func:`adaptive_environment`).
        substrate_numbers: Atomic numbers of the images, shape ``(s,)``.
        directions: Unit approach directions, shape ``(n, 3)``.
        body: Rotated anchor-relative adsorbate vectors, shape ``(m, 3)``.
        body_numbers: Adsorbate atomic numbers, shape ``(m,)``.
        scale: Coefficient of the pairwise floor.
        sigma: Per-element ``sigma`` table; the KIM table when ``None``.

    Returns:
        np.ndarray: ``d*`` per direction, shape ``(n,)``; ``-inf`` where no
        pair constrains the distance.
    """
    offsets = np.asarray(offsets, dtype=float).reshape(-1, 3)
    image_numbers = np.asarray(substrate_numbers, dtype=int).ravel()
    units = np.asarray(directions, dtype=float).reshape(-1, 3)
    units = units / np.linalg.norm(units, axis=1)[:, None]
    vectors = np.asarray(body, dtype=float).reshape(-1, 3)
    numbers = np.asarray(body_numbers, dtype=int).ravel()
    if len(vectors) != len(numbers):
        raise ValueError("body vectors and numbers must match.")
    result = np.full(len(units), -np.inf, dtype=float)
    if len(offsets) == 0 or len(vectors) == 0:
        return result
    floors = _floor_table(image_numbers, numbers, scale=scale, sigma=sigma)
    relative = offsets[:, None, :] + vectors[None, :, :]
    squared = np.einsum("smk,smk->sm", relative, relative)
    budget = floors**2 - squared
    for start in range(0, len(units), _DIRECTION_CHUNK):
        block = units[start : start + _DIRECTION_CHUNK]
        along = np.einsum("nk,smk->nsm", block, relative)
        discriminant = budget[None, :, :] + along**2
        roots = np.where(
            discriminant > 0.0,
            -along + np.sqrt(np.maximum(discriminant, 0.0)),
            -np.inf,
        )
        result[start : start + len(block)] = roots.reshape(len(block), -1).max(
            axis=1
        )
    return result


def adaptive_bounds(
    d_star: np.ndarray | float,
    radius: float,
    *,
    d_floor: float = DEFAULT_ADAPTIVE_D_FLOOR,
    d_pad: float = DEFAULT_ADAPTIVE_D_PAD,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Return the end points of the adaptive distance array.

    Args:
        d_star: Smallest overlap-free distance(s) from
            :func:`adaptive_contact`.
        radius: ``rho_c`` of the adsorbate (:func:`adsorbate_radius`).
        d_floor: Smallest lower end point, in Angstrom.
        d_pad: Distance added to ``rho_c`` for the upper end point.

    Returns:
        tuple[np.ndarray, float, np.ndarray]: The lower end points
        ``max(d*, d_floor)``, the upper end point ``rho_c + d_pad`` and a mask
        of the blocked entries, whose lower end point exceeds the upper one.
    """
    low = np.maximum(np.asarray(d_star, dtype=float), float(d_floor))
    high = float(radius) + float(d_pad)
    return low, high, low > high
