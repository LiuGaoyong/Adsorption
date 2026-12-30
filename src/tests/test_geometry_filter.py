# ruff: noqa: D103
"""Regression cases of the geometric distance floor.

``GeometryFilter`` only judges the substrate-adsorbate cross pairs: the
substrate is rigid and the adsorbate is placed as a rigid body, so their
internal distances cannot change from one candidate to the next.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, molecule

from adsorption.base import Trial
from adsorption.filters import GeometryFilter


def _trial(distance: float) -> Trial:
    atoms = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [distance, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    return Trial(atoms, index=1, n_total=1, meta={"n_substrate": 1})


def test_far_cross_pair_is_accepted() -> None:
    verdict = GeometryFilter().evaluate(_trial(2.5))
    assert verdict.accepted
    assert verdict.value is not None
    assert verdict.value > 0.0


def test_overlapping_cross_pair_is_rejected() -> None:
    verdict = GeometryFilter().evaluate(_trial(1.0))
    assert not verdict.accepted
    assert verdict.reason == "floor"
    assert verdict.detail is not None
    assert verdict.detail["pair"] == (0, 1)


def test_substrate_substrate_pairs_are_not_checked() -> None:
    atoms = Atoms(
        "Cu3",
        positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [5.0, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    trial = Trial(atoms, index=1, n_total=1, meta={"n_substrate": 2})
    assert GeometryFilter().evaluate(trial).accepted


def test_adsorbate_adsorbate_pairs_are_not_checked() -> None:
    atoms = Atoms(
        "CuH2",
        positions=[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.5, 0.0, 0.0]],
        cell=[20.0, 20.0, 20.0],
        pbc=False,
    )
    trial = Trial(atoms, index=1, n_total=1, meta={"n_substrate": 1})
    assert GeometryFilter().evaluate(trial).accepted


def test_vectorised_floors_match_the_scalar_table() -> None:
    filt = GeometryFilter(
        element_overrides={1: 0.9},
        pair_overrides={(29, 8): 1.7},
        floor_check="off",
    )
    left = np.array([29, 29, 8, 1, 6])
    right = np.array([8, 29, 29, 29, 1])
    expected = [filt._floor(a, b) for a, b in zip(left, right)]
    assert np.allclose(filt._pair_floors(left, right), expected)
    assert filt._pair_floors(np.array([29]), np.array([8]))[0] == 1.7


def test_unknown_element_raises_key_error() -> None:
    filt = GeometryFilter(sigma={29: 2.3, 8: 3.0})
    with pytest.raises(KeyError):
        filt._pair_floors(np.array([29]), np.array([1]))
    with pytest.raises(KeyError):
        filt._pair_floors(np.array([29]), np.array([200]))


def test_default_cutoff_is_narrowed_to_the_present_pairs() -> None:
    filt = GeometryFilter()
    full = filt.r_cut
    narrowed = filt._cross_cutoff(np.array([29, 29]), np.array([8, 1]))
    assert narrowed < full
    assert narrowed == pytest.approx(
        1.05 * max(filt._floor(29, 8), filt._floor(29, 1))
    )
    explicit = GeometryFilter(r_cut=6.0)
    assert explicit._cross_cutoff(np.array([29]), np.array([8])) == 6.0


def test_dense_cross_pairs_match_the_neighbor_list_backend() -> None:
    """The dense minimum-image path agrees with ``distance_pairs``.

    Above half the cell length the neighbour list reports several periodic
    images of one pair while the dense path keeps the closest only; the
    verdict depends on the minimum, so the comparison is per pair.
    """
    from arrayff.neighbors import distance_pairs

    from adsorption.filters import geometry as module

    slab = fcc111("Cu", (3, 4, 2), vacuum=6.0, orthogonal=True, periodic=True)
    adsorbate = molecule("CO")
    # Put the adsorbate across the cell boundary so periodic images matter.
    adsorbate.positions += slab.cell.lengths() * [1.0, 0.0, 0.0] + [
        0.1,
        0.2,
        slab.positions[:, 2].max() + 2.0,
    ]
    cell = slab.cell.array
    pbc = slab.pbc
    for cutoff in (2.5, 4.0, 6.0):
        left, right, dist = module._cross_pairs(
            slab.positions, adsorbate.positions, cell, pbc, cutoff
        )
        assert len(set(zip(left.tolist(), right.tolist()))) == len(left)
        first, second, expected = distance_pairs(
            p1=slab.positions,
            p2=adsorbate.positions,
            cell=cell,
            pbc=pbc,
            cutoff=cutoff,
            quantities="ijd",
        )
        closest: dict[tuple[int, int], float] = {}
        for i, j, d in zip(first.tolist(), second.tolist(), expected):
            closest[(i, j)] = min(closest.get((i, j), np.inf), float(d))
        dense = {
            (i, j): float(d)
            for i, j, d in zip(left.tolist(), right.tolist(), dist)
        }
        assert dense.keys() == closest.keys()
        for key, value in dense.items():
            assert np.isclose(value, closest[key])
    # Non-periodic structures use plain Euclidean distances.
    left, right, dist = module._cross_pairs(
        np.zeros((1, 3)),
        np.array([[0.0, 0.0, 1.5]]),
        np.zeros((3, 3)),
        np.zeros(3, dtype=bool),
        2.0,
    )
    assert left.tolist() == [0] and right.tolist() == [0]
    assert np.isclose(dist[0], 1.5)


def test_pairs_beyond_the_floor_do_not_change_the_verdict() -> None:
    wide = GeometryFilter(r_cut=10.0)
    narrow = GeometryFilter()
    for distance in (1.0, 2.2, 2.4):
        left = wide.evaluate(_trial(distance))
        right = narrow.evaluate(_trial(distance))
        assert left.accepted == right.accepted
        assert left.reason == right.reason
        assert left.value == pytest.approx(right.value)


def test_self_image_clash_single_and_batch_and_lru_cache() -> None:
    """Small-cell self-image clashes reject in single/batch; LRU shares tree."""
    import pickle

    from ase import Atoms
    from ase.build import fcc111

    small_slab = fcc111("Cu", size=(1, 1, 2), vacuum=10.0)
    small_slab.pbc = (True, True, False)
    z_top = float(small_slab.positions[:, 2].max()) + 3.0
    ads_clash = Atoms("CC", positions=[[0.0, 0.0, z_top], [1.5, 0.0, z_top]])
    gf = GeometryFilter(scale=1.0)
    t_clash = Trial(
        atoms=small_slab.copy() + ads_clash,
        index=1,
        n_total=1,
        meta={"n_substrate": len(small_slab)},
    )
    v_single = gf.evaluate(t_clash)
    v_batch = gf.evaluate_positions_batch(
        small_slab.positions,
        small_slab.numbers,
        small_slab.cell.array,
        small_slab.pbc,
        ads_clash.positions[None, :, :],
        ads_clash.numbers,
    )[0]
    assert not v_single.accepted and not v_batch.accepted
    assert v_single.detail is not None and v_single.detail.get("self_image")
    assert v_batch.detail is not None and v_batch.detail.get("self_image")
    assert v_single.value == pytest.approx(v_batch.value, abs=1e-12)

    # Blocked mask in evaluate_positions_batch matches single-trial blocked.
    v_blk = gf.evaluate_positions_batch(
        small_slab.positions,
        small_slab.numbers,
        small_slab.cell.array,
        small_slab.pbc,
        ads_clash.positions[None, :, :],
        ads_clash.numbers,
        blocked=np.array([True]),
    )[0]
    assert not v_blk.accepted and v_blk.reason == "blocked"

    norm_slab = fcc111("Cu", size=(3, 3, 2), vacuum=10.0)
    norm_slab.pbc = (True, True, False)
    z_n = float(norm_slab.positions[:, 2].max()) + 3.0
    a1 = norm_slab.cell.array[0]
    co_wrap = Atoms(
        "CO",
        positions=[
            np.array([0.1, 0.1, z_n]),
            np.array([0.1, 0.1, z_n]) + a1 - np.array([1.15, 0.0, 0.0]),
        ],
    )
    t_wrap = Trial(
        atoms=norm_slab.copy() + co_wrap,
        index=1,
        n_total=1,
        meta={"n_substrate": len(norm_slab)},
    )
    assert gf.evaluate(t_wrap).accepted is True

    gf2: GeometryFilter = pickle.loads(pickle.dumps(gf))
    img1 = gf._substrate_images(
        norm_slab.positions, norm_slab.cell.array, norm_slab.pbc, 4.0
    )
    img2 = gf2._substrate_images(
        norm_slab.positions, norm_slab.cell.array, norm_slab.pbc, 4.0
    )
    assert img1 is img2


def test_geometry_filter_4x4_matches_without_self_image_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a 4x4 Cu(111) slab self-image never fires; verdicts stay identical."""
    from ase.build import fcc111, molecule

    from adsorption import AdsorptionConfigurationGenerator

    slab = fcc111("Cu", size=(4, 4, 4), vacuum=8.0, orthogonal=True)
    slab.pbc = (True, True, False)
    gen = AdsorptionConfigurationGenerator(
        slab, [len(slab) - 1], molecule("CH3CH2OH"), n_oa=6, n_rot=4, n_d=3
    )
    trials = list(gen.generate())
    gf_new = GeometryFilter(scale=1.0)
    verdicts_new = [gf_new.evaluate(t) for t in trials]

    gf_old = GeometryFilter(scale=1.0)
    monkeypatch.setattr(gf_old, "_self_image_clash", lambda *a, **kw: None)
    verdicts_old = [gf_old.evaluate(t) for t in trials]

    for vn, vo in zip(verdicts_new, verdicts_old, strict=True):
        assert vn.accepted == vo.accepted
        assert vn.reason == vo.reason
        assert vn.value == pytest.approx(vo.value, abs=1e-12)
        assert not (vn.detail and vn.detail.get("self_image"))


def test_fix_rigid_body_periodic_wrap_and_legacy_no_cell() -> None:
    """FixRigidBody unwraps boundary-straddling dimers, even without cell."""
    from ase import Atoms

    from adsorption.filters.rigid import FixRigidBody
    from adsorption.geometry.mic import displacements_mic

    box = np.diag([10.0, 10.0, 15.0])
    dimer = Atoms(
        "CO",
        positions=[[0.2, 5.0, 7.5], [9.05, 5.0, 7.5]],
        cell=box,
        pbc=(True, True, False),
    )
    for pass_cell in (True, False):
        rb = (
            FixRigidBody([0, 1], dimer.positions, cell=box, pbc=dimer.pbc)
            if pass_cell
            else FixRigidBody([0, 1], dimer.positions)
        )
        proposed = dimer.positions.copy()
        proposed[0, 0] += 0.05
        proposed[1, 0] -= 0.05
        rb.adjust_positions(dimer, proposed)
        assert np.max(np.abs(proposed - dimer.positions)) < 0.2
        mic_d = float(
            np.linalg.norm(
                displacements_mic(proposed[1] - proposed[0], box, dimer.pbc)
            )
        )
        assert mic_d == pytest.approx(1.15, abs=1e-12)
        forces = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
        rb.adjust_forces(dimer, forces)
        np.testing.assert_allclose(
            forces, [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-12
        )


def test_strain_filter_monomer_cache_native_parity_and_mie_validation() -> None:
    """Strain filter caches monomers, matches native ArrayFF, validates Mie."""
    from ase.build import fcc111, molecule

    from adsorption import AdsorbateStrainFilter
    from adsorption.filters.strain import _fallback_adsorbate_strain_energy

    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    slab.pbc = (True, True, False)
    co = molecule("CO")
    n_sub = len(slab)
    a = slab.copy()
    m1 = co.copy()
    m1.translate(slab.positions[-1] + np.array([0.0, 0.0, 2.0]))
    m2 = co.copy()
    m2.rotate(45.0, "z")
    m2.translate(slab.positions[-2] + np.array([0.0, 0.0, 2.1]))
    a += m1
    a += m2
    groups = (
        tuple(range(n_sub, n_sub + 2)),
        tuple(range(n_sub + 2, n_sub + 4)),
    )
    trial = Trial(
        atoms=a,
        index=1,
        n_total=1,
        meta={
            "n_substrate": n_sub,
            "n_clean_substrate": n_sub,
            "adsorbate_groups": groups,
        },
    )
    flt = AdsorbateStrainFilter(max_strain=5.0, model="power_repulsion")
    v1 = flt.evaluate(trial)
    assert len(flt._monomer_cache) == 1
    mask = np.zeros(len(a), dtype=bool)
    mask[n_sub:] = True
    ref_e = _fallback_adsorbate_strain_energy(
        a, mask, flt.potential, adsorbate_groups=groups
    )
    assert v1.value == pytest.approx(ref_e, abs=1e-12)

    with pytest.raises(ValueError, match="exponent > m_exponent"):
        AdsorbateStrainFilter(model="mie", exponent=4.0, m_exponent=6.0)


def test_lj_exact_overlap_reports_plus_inf() -> None:
    """Exact r == 0 overlap yields +inf energy in RigidSubstrateLJ."""
    import math

    from ase import Atoms
    from ase.build import fcc111

    from adsorption.filters.lennardjones import RigidSubstrateLJ

    slab = fcc111("Cu", size=(3, 3, 3), vacuum=8.0)
    overlap = slab.copy() + Atoms("O", positions=[slab.positions[-1].copy()])
    e_ov, _ = RigidSubstrateLJ().energy_forces(overlap, len(slab))
    assert math.isinf(e_ov) and e_ov > 0.0
