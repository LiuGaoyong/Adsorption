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
    include_substrate_shell: bool = False,
    shell_cut: float | None = None,
) -> np.ndarray:
    """Return the distance fingerprint of one adsorption structure.

    The element pairs are taken from the composition, not from the geometry,
    so every structure of one system has a fingerprint of the same layout.

    Args:
        atoms: The whole structure, substrate atoms first.
        n_substrate: Number of substrate atoms.
        r_cut: Clamping distance in Angstrom.
        length: Number of distances kept per element pair.
        include_substrate_shell: Also include sorted pairwise distances among
            substrate atoms within ``shell_cut`` (defaults to ``r_cut``) of
            any adsorbate atom so local surface reconstruction separates
            basins even when adsorbate-substrate contacts look similar.
        shell_cut: Optional radius in Angstrom selecting the local substrate
            shell around the adsorbate (defaults to ``r_cut``).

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

    s_cut = float(r_cut) if shell_cut is None else float(shell_cut)
    if include_substrate_shell and (not np.isfinite(s_cut) or s_cut <= 0.0):
        raise ValueError(f"shell_cut must be positive, got {shell_cut!r}.")
    query_cut = (
        max(float(r_cut), s_cut) if include_substrate_shell else float(r_cut)
    )
    tree = _substrate_tree(sub_pos, cell, pbc, query_cut)
    raw_owner, raw_ads_idx, raw_distance = tree.query_raw(ads_pos)
    if len(raw_distance):
        within = raw_distance < float(r_cut)
        owner = raw_owner[within]
        ads_idx = raw_ads_idx[within]
        distance = raw_distance[within]
    else:
        owner = raw_owner
        ads_idx = raw_ads_idx
        distance = raw_distance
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

    if include_substrate_shell:
        if len(raw_owner):
            in_shell = raw_distance < s_cut
            sh_owners = raw_owner[in_shell]
            sh_dists = raw_distance[in_shell]
            if len(sh_owners):
                shell_ids, inv = np.unique(sh_owners, return_inverse=True)
                min_d_ads = np.full(len(shell_ids), np.inf, dtype=float)
                np.minimum.at(min_d_ads, inv, sh_dists)
            else:
                shell_ids = np.empty(0, dtype=int)
                min_d_ads = np.empty(0, dtype=float)
        else:
            shell_ids = np.empty(0, dtype=int)
            min_d_ads = np.empty(0, dtype=float)
        if len(shell_ids) > 1:
            sh_pos = sub_pos[shell_ids]
            sh_num = sub_numbers[shell_ids]
            s_rows, s_cols = np.triu_indices(len(shell_ids), k=1)
            s_delta = sh_pos[s_cols] - sh_pos[s_rows]
            if is_periodic(cell, pbc):
                s_delta = displacements_mic(s_delta, cell, pbc)
            s_raw = np.minimum(np.linalg.norm(s_delta, axis=1), float(r_cut))
            # Continuous taper into r_cut over [0.75 * s_cut, s_cut] prevents
            # abrupt discontinuities when a substrate atom crosses shell_cut.
            taper = np.clip(
                (min_d_ads - 0.75 * s_cut) / max(0.25 * s_cut, 1e-12),
                0.0,
                1.0,
            )
            pair_taper = np.maximum(taper[s_rows], taper[s_cols])
            s_vals = (1.0 - pair_taper) * s_raw + pair_taper * float(r_cut)
            for position, left in enumerate(sub_elements):
                for right in sub_elements[position:]:
                    mask = (
                        (sh_num[s_rows] == left) & (sh_num[s_cols] == right)
                    ) | (
                        (sh_num[s_rows] == right) & (sh_num[s_cols] == left)
                    )
                    blocks.append(_padded(s_vals[mask], length, r_cut))
        else:
            empty_vals = np.empty(0, dtype=float)
            for position, _ in enumerate(sub_elements):
                for _ in sub_elements[position:]:
                    blocks.append(_padded(empty_vals, length, r_cut))
    return np.concatenate(blocks)


def cluster_minima(
    fingerprints: Sequence[np.ndarray] | np.ndarray,
    energies: Sequence[float] | np.ndarray,
    *,
    tau_f: float = 0.2,
    tau_e: float = 0.05,
    linkage: Literal["medoid", "complete", "single"] = "medoid",
) -> np.ndarray:
    """Group structures into minima.

    Supports three linkage modes:

    * ``"medoid"`` (default): energy-sorted greedy medoid clustering. Each
      structure joins the lowest-energy existing cluster whose medoid
      (lowest-energy representative) agrees within ``tau_f`` in the maximum
      norm and ``tau_e`` in energy; otherwise it starts a new cluster.
      Eliminates single-linkage chaining on flat potential-energy surfaces.
    * ``"complete"``: energy-sorted complete-linkage clustering. A structure
      joins the lowest-energy cluster only when every member of that cluster
      agrees within ``tau_f`` and ``tau_e``.
    * ``"single"``: connected components of the ``(tau_f, tau_e)`` adjacency
      graph (legacy behavior).

    Args:
        fingerprints: One fingerprint per structure, equal lengths.
        energies: One energy per structure, in eV.
        tau_f: Fingerprint tolerance in Angstrom.
        tau_e: Energy tolerance in eV.
        linkage: Clustering rule (``"medoid"``, ``"complete"``, or
            ``"single"``).

    Returns:
        np.ndarray: The minimum of every structure, numbered from zero in
        order of increasing lowest energy.

    Raises:
        ValueError: If the inputs are inconsistent, a tolerance is negative,
            or ``linkage`` is unknown.
    """
    matrix = np.asarray(fingerprints, dtype=float)
    energy = np.asarray(energies, dtype=float)
    if matrix.ndim != 2 or len(matrix) != len(energy):
        raise ValueError("fingerprints and energies must have equal lengths.")
    if not np.all(np.isfinite(energy)):
        raise ValueError("energies must be finite.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("fingerprints must be finite.")
    if tau_f < 0.0 or tau_e < 0.0:
        raise ValueError("tau_f and tau_e must not be negative.")
    if linkage not in ("medoid", "complete", "single"):
        raise ValueError(
            "linkage must be 'medoid', 'complete', or 'single', "
            f"got {linkage!r}."
        )
    count = len(energy)
    if count == 0:
        return np.empty(0, dtype=int)
    order = np.argsort(energy, kind="stable")

    if linkage == "medoid":
        labels = np.empty(count, dtype=int)
        n_dim = int(matrix.shape[1])
        medoid_fps = np.empty((count, n_dim), dtype=float)
        medoid_e = np.empty(count, dtype=float)
        n_clusters = 0
        lo = 0
        for idx in order.tolist():
            fp_i = matrix[idx]
            e_i = float(energy[idx])
            while lo < n_clusters and abs(e_i - float(medoid_e[lo])) > tau_e:
                lo += 1
            assigned = -1
            if lo < n_clusters:
                active = medoid_fps[lo:n_clusters]
                hits = np.max(np.abs(active - fp_i), axis=1) <= tau_f
                if bool(np.any(hits)):
                    assigned = lo + int(np.argmax(hits))
            if assigned < 0:
                assigned = n_clusters
                medoid_fps[assigned] = fp_i
                medoid_e[assigned] = e_i
                n_clusters += 1
            labels[idx] = assigned
        return labels

    if linkage == "complete":
        labels = np.empty(count, dtype=int)
        n_dim = int(matrix.shape[1])
        # For L-inf complete linkage, max_{m in C} ||x - fp_m||_inf equals
        # max_d max(|x_d - min_m fp_{m,d}|, |max_m fp_{m,d} - x_d|).
        c_min_fp = np.empty((count, n_dim), dtype=float)
        c_max_fp = np.empty((count, n_dim), dtype=float)
        c_min_e = np.empty(count, dtype=float)
        n_clusters = 0
        lo = 0
        for idx in order.tolist():
            fp_i = matrix[idx]
            e_i = float(energy[idx])
            while lo < n_clusters and abs(e_i - float(c_min_e[lo])) > tau_e:
                lo += 1
            assigned = -1
            if lo < n_clusters:
                d_lo = np.abs(fp_i - c_min_fp[lo:n_clusters])
                d_hi = np.abs(c_max_fp[lo:n_clusters] - fp_i)
                hits = np.max(np.maximum(d_lo, d_hi), axis=1) <= tau_f
                if bool(np.any(hits)):
                    assigned = lo + int(np.argmax(hits))
            if assigned < 0:
                assigned = n_clusters
                c_min_fp[assigned] = fp_i
                c_max_fp[assigned] = fp_i
                c_min_e[assigned] = e_i
                n_clusters += 1
            else:
                np.minimum(c_min_fp[assigned], fp_i, out=c_min_fp[assigned])
                np.maximum(c_max_fp[assigned], fp_i, out=c_max_fp[assigned])
            labels[idx] = assigned
        return labels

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
    distinguish_inter_adsorbate_hbond: bool = False,
    detect_reconstruction: bool = False,
    substrate_bonds: Literal["reference", "actual"] = "reference",
    bliss_method: Literal["bliss", "nauty", "wl"] = "bliss",
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    tau_f: float = 0.08,
    tau_e: float = 0.01,
    r_cut: float = 6.0,
    length: int = 32,
    include_substrate_shell: bool = False,
    linkage: Literal["medoid", "complete", "single"] = "medoid",
    bonds: Mapping[str, Any] | None = None,
    workers: int = 1,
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
        distinguish_inter_adsorbate_hbond: Distinguish inter-adsorbate from
            adsorbate-substrate hydrogen bonds in motif keys.
        detect_reconstruction: Detect substrate reconstruction against
            ``reference_substrate``.
        substrate_bonds: ``"reference"`` or ``"actual"`` substrate topology.
        bliss_method: ``"bliss"`` (default), ``"nauty"``, or ``"wl"``.
        pair_overrides: Optional element-pair covalent cutoff overrides.
        tau_f: Intra-motif fingerprint tolerance in Angstrom.
        tau_e: Intra-motif energy tolerance in eV.
        r_cut: Clamping cutoff in Angstrom for :func:`fingerprint`.
        length: Distances kept per element pair in :func:`fingerprint`.
        include_substrate_shell: Include local substrate-shell distances in
            :func:`fingerprint`.
        linkage: Linkage mode passed to :func:`cluster_minima`.
        bonds: Optional bond-perception config mapping.
        workers: Optional parallel worker threads for Level 2 fingerprints.

    Returns:
        tuple[list[str], np.ndarray, np.ndarray]: ``(motif_keys, motif_ids,
        basin_ids)``, where both ``motif_ids`` and ``basin_ids`` are numbered
        from zero in order of increasing lowest energy.

    Raises:
        ValueError: If ``structures`` and ``energies`` have different lengths
            or tolerances are negative.
    """
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from adsorption._bliss import (  # noqa: PLC0415
        BondRule,
        call_local_adsorption_keys,
    )
    from adsorption.dedup import _cached_reference  # noqa: PLC0415

    energy = np.asarray(energies, dtype=float)
    if len(structures) != len(energy):
        raise ValueError("structures and energies must have equal lengths.")
    if not np.all(np.isfinite(energy)):
        raise ValueError("energies must be finite.")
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
    motif_keys = call_local_adsorption_keys(
        structures,
        is_adsorbate=int(n_substrate),
        reference=ref,
        substrate_color=substrate_color,
        include_hbonds=include_hbonds,
        hbond_min_angle=hbond_min_angle,
        distinguish_inter_adsorbate_hbond=(
            distinguish_inter_adsorbate_hbond
        ),
        detect_reconstruction=detect_reconstruction,
        substrate_bonds=substrate_bonds,
        pair_overrides=pair_overrides,
        method=bliss_method,
        parse_bonds=rule.to_parse_bonds(),
    )

    def _one_fp(atoms: Atoms) -> np.ndarray:
        return fingerprint(
            atoms,
            int(n_substrate),
            r_cut=float(r_cut),
            length=int(length),
            include_substrate_shell=bool(include_substrate_shell),
        )

    n_workers = max(1, int(workers))
    if n_workers > 1 and count >= 8:
        with ThreadPoolExecutor(max_workers=min(n_workers, count)) as pool:
            fp_list = list(pool.map(_one_fp, structures))
    else:
        fp_list = [_one_fp(atoms) for atoms in structures]
    fps = np.vstack(fp_list)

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
            fps[members],
            energy[members],
            tau_f=tau_f,
            tau_e=tau_e,
            linkage=linkage,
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
