"""Classify a relaxed adsorption structure.

A relaxed structure receives one geometric label:

``desorbed``
    No adsorbate atom is within bonding range of a substrate atom.
``dissociated``
    The bond graph of the adsorbate differs from the one it was placed with.
    This is a legitimate class of minima, not an error: formic acid on
    CaO(001), for example, adsorbs dissociatively.
``reconstructed``
    The adsorbate is intact and bound, but a substrate atom moved further
    than the displacement threshold.
``intact``
    None of the above.

Whether the optimizer converged is recorded separately; it is a property of
the run, not of the geometry.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import covalent_radii

from adsorption._json import coerce_adsorbate_groups
from adsorption.geometry.mic import displacements_mic, is_periodic

__all__ = ["LabelThresholds", "adsorbate_bonds", "label_structure"]

LABELS = ("intact", "dissociated", "desorbed", "reconstructed")


@dataclass(frozen=True)
class LabelThresholds:
    """Thresholds of the classification.

    Attributes:
        bond_scale: Two adsorbate atoms are bonded when their distance is at
            most ``bond_scale`` times the sum of their covalent radii.
        desorb_scale: The adsorbate is bound when some adsorbate-substrate
            distance is at most ``desorb_scale`` times the sum of the two
            covalent radii.
        max_substrate_shift: Largest substrate displacement, in Angstrom,
            that still counts as an unreconstructed surface.
    """

    bond_scale: float = 1.25
    desorb_scale: float = 1.5
    max_substrate_shift: float = 1.0

    def __post_init__(self) -> None:
        """Validate the thresholds."""
        for name, value in asdict(self).items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive, got {value}.")


def _cell(atoms: Atoms) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return the cell and the periodic mask, or ``(None, None)``."""
    cell = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if not is_periodic(cell, pbc):
        return None, None
    return cell, pbc


def _pairwise_distances_mic(
    left: np.ndarray,
    right: np.ndarray,
    cell: np.ndarray | None,
    pbc: np.ndarray | None,
) -> np.ndarray:
    """Return ``(len(left), len(right))`` MIC Euclidean distance matrix."""
    diff = right[None, :, :] - left[:, None, :]
    if cell is not None and pbc is not None:
        diff = displacements_mic(diff, cell, pbc)
    return np.linalg.norm(diff, axis=-1)


def adsorbate_bonds(
    atoms: Atoms,
    n_substrate: int,
    *,
    bond_scale: float = 1.25,
) -> frozenset[tuple[int, int]]:
    """Return the bonded pairs of the adsorbate.

    Args:
        atoms: The whole structure, substrate atoms first.
        n_substrate: Number of substrate atoms.
        bond_scale: Coefficient of the covalent-radius sum.

    Returns:
        frozenset[tuple[int, int]]: Pairs ``(a, b)`` with ``a < b``, indexed
        within the adsorbate.
    """
    positions = np.asarray(atoms.positions[n_substrate:], dtype=float)
    numbers = np.asarray(atoms.numbers[n_substrate:], dtype=int)
    if len(positions) < 2:
        return frozenset()
    cell, pbc = _cell(atoms)
    distance = _pairwise_distances_mic(positions, positions, cell, pbc)
    radii = covalent_radii[numbers]
    limit = float(bond_scale) * (radii[:, None] + radii[None, :])
    first, second = np.nonzero(np.triu(distance <= limit, k=1))
    return frozenset(zip(first.tolist(), second.tolist()))


def label_structure(
    initial: Atoms,
    relaxed: Atoms,
    n_substrate: int,
    thresholds: LabelThresholds | None = None,
    *,
    n_clean_substrate: int | None = None,
    adsorbate_groups: Sequence[Sequence[int]] | None = None,
) -> Mapping[str, Any]:
    """Classify one relaxed structure against its starting point.

    Supports both the classic two-role layout (``[:n_substrate]`` substrate,
    ``[n_substrate:]`` adsorbate) and the three-role co-adsorption layout
    (``[:n_clean_substrate]`` clean substrate, plus ``adsorbate_groups``).

    Args:
        initial: The structure the relaxation started from.
        relaxed: The relaxed structure, same atom order.
        n_substrate: Number of leading substrate atoms (the rigid/host block
            for placement).
        thresholds: The classification thresholds.
        n_clean_substrate: Optional clean-substrate atom count for
            co-adsorption structures (defaults to ``n_substrate``).
        adsorbate_groups: Optional explicit atom-index groups for multiple
            co-adsorbed molecules (sequence, ndarray, or JSON string).
            When provided, bond formation and cleavage are evaluated across
            the union of all adsorbate atoms, so inter-adsorbate coupling
            (e.g. ``*O + *O -> O2``) is classified as ``"dissociated"``
            (bond-topology changed).

    Returns:
        Mapping[str, Any]: ``label`` and the measured quantities
        ``n_bonds_broken``, ``n_bonds_formed``, ``min_contact_ratio`` (the
        smallest adsorbate-substrate distance in units of the covalent-radius
        sum) and ``max_substrate_shift`` (Angstrom).

    Raises:
        ValueError: If the structures do not match or ``n_substrate`` is out
            of range.
    """
    limits = LabelThresholds() if thresholds is None else thresholds
    if len(initial) != len(relaxed):
        raise ValueError("initial and relaxed must have the same atoms.")
    if not 0 < int(n_substrate) < len(relaxed):
        raise ValueError(
            f"n_substrate must be in (0, {len(relaxed)}), got {n_substrate}."
        )
    n_substrate = int(n_substrate)
    clean_n = (
        n_substrate if n_clean_substrate is None else int(n_clean_substrate)
    )
    if not 0 < clean_n <= n_substrate:
        raise ValueError(
            f"n_clean_substrate must be in (0, {n_substrate}], got {clean_n}."
        )

    cell, pbc = _cell(relaxed)
    radii = covalent_radii[relaxed.numbers]

    parsed_groups = coerce_adsorbate_groups(adsorbate_groups)
    if parsed_groups is not None and len(parsed_groups) > 0:
        cell_i, pbc_i = _cell(initial)
        group_arrays = [
            np.asarray(grp, dtype=int).ravel()
            for grp in parsed_groups
            if len(grp) > 0
        ]
        all_ads = (
            np.unique(np.concatenate(group_arrays))
            if group_arrays
            else np.empty(0, dtype=int)
        )
        if all_ads.size >= 2:
            # Evaluate bond-graph diff across the union of all adsorbate atoms
            # so inter-adsorbate coupling (e.g. *O+*O -> *O2) is detected.
            d_before = _pairwise_distances_mic(
                np.asarray(initial.positions[all_ads], dtype=float),
                np.asarray(initial.positions[all_ads], dtype=float),
                cell_i,
                pbc_i,
            )
            d_after = _pairwise_distances_mic(
                np.asarray(relaxed.positions[all_ads], dtype=float),
                np.asarray(relaxed.positions[all_ads], dtype=float),
                cell,
                pbc,
            )
            a_rad = radii[all_ads]
            lim = float(limits.bond_scale) * (a_rad[:, None] + a_rad[None, :])
            b_before = set(zip(*np.nonzero(np.triu(d_before <= lim, k=1))))
            b_after = set(zip(*np.nonzero(np.triu(d_after <= lim, k=1))))
            broken = len(b_before - b_after)
            formed = len(b_after - b_before)
        else:
            broken = 0
            formed = 0
        group_contacts: list[float] = []
        sub_pos = np.asarray(relaxed.positions[:clean_n], dtype=float)
        sub_rad = radii[:clean_n]
        for g_idx in group_arrays:
            d_cs = _pairwise_distances_mic(
                np.asarray(relaxed.positions[g_idx], dtype=float),
                sub_pos,
                cell,
                pbc,
            )
            reach = radii[g_idx, None] + sub_rad[None, :]
            group_contacts.append(float((d_cs / reach).min()))
        contact = max(group_contacts) if group_contacts else float("inf")
    else:
        before = adsorbate_bonds(
            initial, n_substrate, bond_scale=limits.bond_scale
        )
        after = adsorbate_bonds(
            relaxed, n_substrate, bond_scale=limits.bond_scale
        )
        broken, formed = len(before - after), len(after - before)
        distance = _pairwise_distances_mic(
            np.asarray(relaxed.positions[n_substrate:], dtype=float),
            np.asarray(relaxed.positions[:n_substrate], dtype=float),
            cell,
            pbc,
        )
        reach = radii[n_substrate:, None] + radii[None, :n_substrate]
        contact = float((distance / reach).min())

    shift = (
        np.asarray(relaxed.positions[:clean_n], dtype=float)
        - np.asarray(initial.positions[:clean_n], dtype=float)
    )
    if cell is not None and pbc is not None:
        shift = displacements_mic(shift, cell, pbc)
    largest = float(np.linalg.norm(shift, axis=1).max())

    if contact > limits.desorb_scale:
        label = "desorbed"
    elif broken or formed:
        label = "dissociated"
    elif largest > limits.max_substrate_shift:
        label = "reconstructed"
    else:
        label = "intact"
    return {
        "label": label,
        "n_bonds_broken": broken,
        "n_bonds_formed": formed,
        "min_contact_ratio": contact,
        "max_substrate_shift": largest,
    }
