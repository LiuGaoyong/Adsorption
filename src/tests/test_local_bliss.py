# ruff: noqa: D103
"""Tests for local_bliss_key, BasinDeduplicator('local_bliss'), and basins."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.cluster import Octahedron

from adsorption import (
    BasinDeduplicator,
    GraphAtomsSites,
    Trial,
    bliss_key,
    classify_motifs_and_basins,
    local_bliss_key,
)


def _cao_slab() -> Atoms:
    unit = bulk("CaO", "rocksalt", a=4.84, cubic=True)
    slab = unit.repeat((2, 2, 1))
    slab.cell[2, 2] = 20.0
    slab.pbc = (True, True, False)
    slab.positions[:, 2] += 5.0
    return slab


def test_local_bliss_key_ignores_slab_bond_cutoff_jitter() -> None:
    slab = _cao_slab()
    n_sub = len(slab)
    ca_idx = int(np.flatnonzero(slab.numbers == 20)[0])
    o_nbrs = [
        idx
        for idx in range(n_sub)
        if slab.numbers[idx] == 8
        and slab.get_distance(ca_idx, idx, mic=True) < 2.6
    ]
    o_idx = o_nbrs[0]
    vec = slab.get_distance(ca_idx, o_idx, mic=True, vector=True)
    unit_vec = vec / np.linalg.norm(vec)

    top_ca = int(
        np.flatnonzero(slab.numbers == 20)[
            np.argmax(slab.positions[slab.numbers == 20, 2])
        ]
    )
    co = Atoms(
        "CO",
        positions=[
            slab.positions[top_ca] + np.array([0.0, 0.0, 2.35]),
            slab.positions[top_ca] + np.array([0.0, 0.0, 3.50]),
        ],
    )

    s1 = slab.copy()
    s1.positions[o_idx] = s1.positions[ca_idx] + 2.718 * unit_vec
    s1 += co

    s2 = slab.copy()
    s2.positions[o_idx] = s2.positions[ca_idx] + 2.723 * unit_vec
    s2 += co

    assert bliss_key(s1, resolution=0.1) != bliss_key(s2, resolution=0.1)
    assert local_bliss_key(
        s1, n_substrate=n_sub, reference_substrate=slab
    ) == local_bliss_key(s2, n_substrate=n_sub, reference_substrate=slab)


def test_two_level_basin_deduplicator_and_classify() -> None:
    slab = _cao_slab()
    n_sub = len(slab)
    top_ca = int(
        np.flatnonzero(slab.numbers == 20)[
            np.argmax(slab.positions[slab.numbers == 20, 2])
        ]
    )
    anchor = slab.positions[top_ca]

    def _make_rotamer(tilt_deg: float, jitter: float = 0.0) -> Atoms:
        rad = np.deg2rad(tilt_deg)
        c_pos = anchor + np.array([0.0, 0.0, 2.35 + jitter])
        o_pos = c_pos + 1.15 * np.array([np.sin(rad), 0.0, np.cos(rad)])
        comp = slab.copy() + Atoms("CO", positions=[c_pos, o_pos])
        comp.info["n_substrate"] = n_sub
        return comp

    # Two copies of upright CO (0.01 Angstrom apart) + tilted CO sharing 1 motif
    rot_a1 = _make_rotamer(0.0, jitter=0.0)
    rot_a2 = _make_rotamer(0.5, jitter=0.01)
    rot_b = _make_rotamer(35.0, jitter=0.0)

    energies = [-1.200, -1.198, -1.140]
    keys, motif_ids, basin_ids = classify_motifs_and_basins(
        [rot_a1, rot_a2, rot_b],
        energies,
        n_sub,
        reference_substrate=slab,
        tau_f=0.08,
        tau_e=0.10,
    )
    assert keys[0] == keys[1] == keys[2]
    assert motif_ids.tolist() == [0, 0, 0]
    assert basin_ids.tolist() == [0, 0, 1]

    dedup = BasinDeduplicator(
        e_tol=0.10,
        method="local_bliss",
        reference_substrate=slab,
        tau_f=0.08,
    )
    verdicts = []
    for idx, (atoms, energy) in enumerate(
        zip([rot_a1, rot_a2, rot_b], energies, strict=True), start=1
    ):
        trial = Trial(
            atoms=atoms,
            index=idx,
            n_total=3,
            meta={
                "n_substrate": n_sub,
                "relaxed": {"positions": atoms.positions, "energy": energy},
            },
        )
        verdicts.append(dedup.evaluate(trial).accepted)
    assert verdicts == [True, False, True]
    assert dedup.n_seen == 2


def test_graphatoms_sites_bliss_reduce_method() -> None:
    cu231 = Octahedron("Cu", length=7)
    default_src = GraphAtomsSites(max_ncore=3)
    assert default_src.reduce_method == "bliss"
    wl_sites = GraphAtomsSites(max_ncore=3, reduce_method="wl").resolve(cu231)
    bliss_sites = default_src.resolve(cu231)
    all_sites = GraphAtomsSites(max_ncore=3, unique=False).resolve(cu231)
    assert len(bliss_sites.specs) == 28
    assert len(wl_sites.specs) <= len(bliss_sites.specs)
    assert bliss_sites.policy["reduce_method"] == "bliss"
    assert sum(spec.multiplicity for spec in bliss_sites.specs) == len(
        all_sites.specs
    )


def test_local_bliss_deduplicator_pickles_substrate_reference() -> None:
    import pickle

    slab = _cao_slab()
    dedup = BasinDeduplicator(
        e_tol=0.10,
        method="local_bliss",
        reference_substrate=slab,
        tau_f=0.08,
    )
    restored = pickle.loads(pickle.dumps(dedup))
    assert restored.reference_substrate is not None
    assert len(restored.reference_substrate.numbers) == len(slab)
