"""Decide which relaxed structures are the same minimum.

Two relaxed structures are the same minimum when a permutation-invariant
fingerprint and the energy both agree within a tolerance. The fingerprint is
built from clamped, sorted interatomic distances:

* for every pair of an adsorbate element and a substrate element, the
  adsorbate-substrate distances (periodic images included) are clamped at
  ``r_cut``, sorted in increasing order and cut or padded with ``r_cut`` to
  ``length`` values;
* for every pair of adsorbate elements the same is done with the
  intramolecular distances, which identifies the conformer and tells a
  dissociated molecule from an intact one.

Clamping and taking order statistics are both non-expansive in the maximum
norm, so moving the atoms by a small amount changes every entry by at most
the change of one distance. The tolerance ``tau_f`` is therefore a length in
Angstrom, and two structures that differ only by residual forces can never
be split by a bin boundary, as they can be by a hash of rounded distances.

The fingerprint is invariant under translation, rotation, reflection and
permutation of like atoms, so symmetry-equivalent minima of a surface count
once.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from ase import Atoms

from adsorption.geometry.mic import (
    PeriodicImageTree,
    displacements_mic,
    is_periodic,
)

__all__ = ["classify_motifs_and_basins", "cluster_minima", "fingerprint"]

_FP_TREE_CACHE: dict[tuple[bytes, bytes, bytes, float], PeriodicImageTree] = {}
_FP_TREE_SEEN: set[tuple[bytes, bytes, bytes, float]] = set()
_FP_TREE_LIMIT = 16


def _substrate_tree(
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    r_cut: float,
) -> PeriodicImageTree:
    """Return a periodic image tree over substrate atoms, caching rigid ones.

    Uses a second-sighting guard so relaxed structures whose substrate atoms
    move on every frame never pollute the cache, while rigid-substrate
    campaigns reuse the KD-tree across thousands of frames.
    """
    sub_pos = np.ascontiguousarray(positions, dtype=np.float64)
    cell_arr = np.ascontiguousarray(cell, dtype=np.float64)
    pbc_arr = np.ascontiguousarray(pbc, dtype=bool)
    key = (
        sub_pos.tobytes(),
        cell_arr.tobytes(),
        pbc_arr.tobytes(),
        float(r_cut),
    )
    tree = _FP_TREE_CACHE.get(key)
    if tree is not None:
        return tree
    tree = PeriodicImageTree(sub_pos, cell_arr, pbc_arr, float(r_cut))
    if key in _FP_TREE_SEEN:
        if len(_FP_TREE_CACHE) >= _FP_TREE_LIMIT:
            _FP_TREE_CACHE.clear()
        _FP_TREE_CACHE[key] = tree
    else:
        if len(_FP_TREE_SEEN) >= 4 * _FP_TREE_LIMIT:
            _FP_TREE_SEEN.clear()
        _FP_TREE_SEEN.add(key)
    return tree


def _padded(values: np.ndarray, length: int, r_cut: float) -> np.ndarray:
    """Return the ``length`` smallest values, padded with ``r_cut``."""
    block = np.full(int(length), float(r_cut), dtype=float)
    ordered = np.sort(np.minimum(values, r_cut))[: int(length)]
    block[: len(ordered)] = ordered
    return block


def fingerprint(
    atoms: Atoms,
    n_substrate: int,
    *,
    r_cut: float = 6.0,
    length: int = 32,
) -> np.ndarray:
    """Return the distance fingerprint of one adsorption structure.

    The element pairs are taken from the composition, not from the geometry,
    so every structure of one system has a fingerprint of the same layout.

    Args:
        atoms: The whole structure, substrate atoms first.
        n_substrate: Number of substrate atoms.
        r_cut: Clamping distance in Angstrom.
        length: Number of distances kept per element pair.

    Returns:
        np.ndarray: The fingerprint, in Angstrom.

    Raises:
        ValueError: If a parameter is out of range.
    """
    n_substrate = int(n_substrate)
    if not 0 < n_substrate < len(atoms):
        raise ValueError(
            f"n_substrate must be in (0, {len(atoms)}), got {n_substrate}."
        )
    if not np.isfinite(r_cut) or r_cut <= 0.0 or int(length) < 1:
        raise ValueError("r_cut and length must be positive.")
    numbers = np.asarray(atoms.numbers, dtype=int)
    sub_numbers = numbers[:n_substrate]
    ads_numbers = numbers[n_substrate:]
    ads_elements = sorted(set(ads_numbers.tolist()))
    sub_elements = sorted(set(sub_numbers.tolist()))

    cell = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    sub_pos = np.asarray(atoms.positions[:n_substrate], dtype=float)
    ads_pos = np.asarray(atoms.positions[n_substrate:], dtype=float)

    tree = _substrate_tree(sub_pos, cell, pbc, float(r_cut))
    owner, ads_idx, distance = tree.query_raw(ads_pos)
    if len(distance):
        within = distance < float(r_cut)
        owner = owner[within]
        ads_idx = ads_idx[within]
        distance = distance[within]
    hit_sub_z = sub_numbers[owner]
    hit_ads_z = ads_numbers[ads_idx]

    blocks: list[np.ndarray] = []
    for ads in ads_elements:
        for sub in sub_elements:
            mask = (hit_ads_z == ads) & (hit_sub_z == sub)
            blocks.append(_padded(distance[mask], length, r_cut))

    if len(ads_pos) > 1:
        rows, cols = np.triu_indices(len(ads_pos), k=1)
        delta = ads_pos[cols] - ads_pos[rows]
        if is_periodic(cell, pbc):
            delta = displacements_mic(delta, cell, pbc)
        values = np.linalg.norm(delta, axis=1)
        for position, left in enumerate(ads_elements):
            for right in ads_elements[position:]:
                mask = (
                    (ads_numbers[rows] == left) & (ads_numbers[cols] == right)
                ) | (
                    (ads_numbers[rows] == right) & (ads_numbers[cols] == left)
                )
                blocks.append(_padded(values[mask], length, r_cut))
    return np.concatenate(blocks)


def cluster_minima(
    fingerprints: Sequence[np.ndarray] | np.ndarray,
    energies: Sequence[float] | np.ndarray,
    *,
    tau_f: float = 0.2,
    tau_e: float = 0.05,
) -> np.ndarray:
    """Group structures into minima.

    Two structures are linked when their fingerprints differ by at most
    ``tau_f`` in the maximum norm and their energies by at most ``tau_e``;
    a minimum is a connected component of that relation.

    Args:
        fingerprints: One fingerprint per structure, equal lengths.
        energies: One energy per structure, in eV.
        tau_f: Fingerprint tolerance in Angstrom. The default was calibrated
            on the reference cases of ``examples/dft-ref-case``: repeats of
            one minimum from coordinates perturbed by 0.02-0.05 Angstrom
            re-relax to fingerprints within 0.1 Angstrom of the parent in
            95% and within 0.2 Angstrom in 98% of the cases (the rest left
            the basin); the number of minima of a flat landscape falls
            steeply up to 0.2 and slowly beyond.
        tau_e: Energy tolerance in eV. Same calibration: the largest energy
            difference of a repeat that stayed in its basin was 0.042 eV.

    Returns:
        np.ndarray: The minimum of every structure, numbered from zero in
        order of increasing lowest energy.

    Raises:
        ValueError: If the inputs are inconsistent or a tolerance is
            negative.
    """
    matrix = np.asarray(fingerprints, dtype=float)
    energy = np.asarray(energies, dtype=float)
    if matrix.ndim != 2 or len(matrix) != len(energy):
        raise ValueError("fingerprints and energies must have equal lengths.")
    if tau_f < 0.0 or tau_e < 0.0:
        raise ValueError("tau_f and tau_e must not be negative.")
    count = len(energy)
    if count == 0:
        return np.empty(0, dtype=int)
    order = np.argsort(energy, kind="stable")
    sorted_energy = energy[order]
    parent = np.arange(count)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = int(parent[node])
        return node

    for position in range(count):
        upper = int(
            np.searchsorted(
                sorted_energy, sorted_energy[position] + tau_e, side="right"
            )
        )
        if upper <= position + 1:
            continue
        others = order[position + 1 : upper]
        gap = np.abs(matrix[others] - matrix[order[position]]).max(axis=1)
        root = find(int(order[position]))
        for other in others[gap <= tau_f]:
            other_root = find(int(other))
            if other_root != root:
                parent[other_root] = root
    roots = np.array([find(index) for index in range(count)])
    labels = np.full(count, -1, dtype=int)
    next_label = 0
    for index in order:
        root = roots[index]
        if labels[root] < 0:
            labels[root] = next_label
            next_label += 1
    return labels[roots]


def classify_motifs_and_basins(
    structures: Sequence[Atoms],
    energies: Sequence[float] | np.ndarray,
    n_substrate: int,
    *,
    reference_substrate: Any = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    include_hbonds: bool = True,
    hbond_min_angle: float | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    tau_f: float = 0.08,
    tau_e: float = 0.01,
    r_cut: float = 6.0,
    length: int = 32,
    bonds: Mapping[str, Any] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Classify relaxed structures into discrete motifs and geometric basins.

    Level 1 computes the local bipartite-cut BLISS motif key
    (:func:`graphatoms.local_adsorption_keys`) of each structure, which
    partitions structures strictly by their chemical-bonding topology,
    hydrogen-bond pattern, and clean-substrate site symmetry without any
    rounding-grid boundary. Level 2 applies continuous local distance
    fingerprints (:func:`fingerprint` and :func:`cluster_minima`) strictly
    within each discrete motif bucket, resolving distinct rotamers or tilt
    sub-basins that share one bonding motif.

    Args:
        structures: Relaxed complexes with leading substrate atoms.
        energies: Relaxed energies in eV, matching ``structures``.
        n_substrate: Number of leading substrate atoms.
        reference_substrate: Optional clean reference substrate (:class:`Atoms`
            or ``graphatoms.SubstrateReference``).
        substrate_color: Substrate vertex color resolution (``"wl"``, ``"cn"``,
            or ``"element"``).
        include_hbonds: Insert virtual hydrogen-bond vertices for
            non-covalent ``H...X`` contacts (``X in {N, O, F}``).
        hbond_min_angle: Optional minimum ``D-H...A`` angle in degrees for
            hydrogen bonds.
        pair_overrides: Optional element-pair covalent cutoff overrides.
        tau_f: Intra-motif fingerprint tolerance in Angstrom.
        tau_e: Intra-motif energy tolerance in eV.
        r_cut: Clamping cutoff in Angstrom for :func:`fingerprint`.
        length: Distances kept per element pair in :func:`fingerprint`.
        bonds: Optional bond-perception config mapping.

    Returns:
        tuple[list[str], np.ndarray, np.ndarray]: ``(motif_keys, motif_ids,
        basin_ids)``, where both ``motif_ids`` and ``basin_ids`` are numbered
        from zero in order of increasing lowest energy.

    Raises:
        ValueError: If ``structures`` and ``energies`` have different lengths
            or tolerances are negative.
    """
    from graphatoms import local_adsorption_keys  # noqa: PLC0415

    from adsorption._bliss import BondRule  # noqa: PLC0415
    from adsorption.dedup import _cached_reference  # noqa: PLC0415

    energy = np.asarray(energies, dtype=float)
    if len(structures) != len(energy):
        raise ValueError("structures and energies must have equal lengths.")
    if tau_f < 0.0 or tau_e < 0.0:
        raise ValueError("tau_f and tau_e must not be negative.")
    count = len(structures)
    if count == 0:
        empty = np.empty(0, dtype=int)
        return [], empty, empty

    rule = BondRule.from_config(bonds)
    ref = _cached_reference(
        reference_substrate, rule, pair_overrides=pair_overrides
    )
    motif_keys = list(
        local_adsorption_keys(
            structures,
            is_adsorbate=int(n_substrate),
            reference=ref,
            substrate_color=substrate_color,
            include_hbonds=include_hbonds,
            hbond_min_angle=hbond_min_angle,
            pair_overrides=pair_overrides,
            method="bliss",
            parse_bonds=rule.to_parse_bonds(),
        )
    )
    fps = np.vstack(
        [
            fingerprint(
                atoms, int(n_substrate), r_cut=float(r_cut), length=int(length)
            )
            for atoms in structures
        ]
    )

    by_motif: dict[str, list[int]] = {}
    for idx, key in enumerate(motif_keys):
        by_motif.setdefault(key, []).append(idx)

    ordered_motifs = sorted(
        by_motif,
        key=lambda k: (float(np.min(energy[by_motif[k]])), by_motif[k][0]),
    )
    motif_ids = np.empty(count, dtype=int)
    raw_pairs: list[tuple[float, int, list[int]]] = []
    for m_id, key in enumerate(ordered_motifs):
        members = by_motif[key]
        motif_ids[members] = m_id
        sub_labels = cluster_minima(
            fps[members], energy[members], tau_f=tau_f, tau_e=tau_e
        )
        for b_local in range(int(sub_labels.max()) + 1):
            sub_idx = [
                members[pos]
                for pos, lab in enumerate(sub_labels.tolist())
                if lab == b_local
            ]
            raw_pairs.append(
                (float(np.min(energy[sub_idx])), sub_idx[0], sub_idx)
            )

    raw_pairs.sort(key=lambda item: (item[0], item[1]))
    basin_ids = np.empty(count, dtype=int)
    for b_id, (_, _, members) in enumerate(raw_pairs):
        basin_ids[members] = b_id
    return motif_keys, motif_ids, basin_ids
