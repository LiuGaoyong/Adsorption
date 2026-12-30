# ruff: noqa D103 E501
"""Tests of the multi-site candidate space."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, molecule

from adsorption.generate import (
    AdsorptionConfigurationGenerator,
    Sampling,
)
from adsorption.geometry import ExplicitSites, FixedRotation


@pytest.fixture(scope="module")
def slab() -> Atoms:
    return fcc111("Cu", (2, 2, 2), vacuum=8.0, orthogonal=True)


@pytest.fixture(scope="module")
def generator(slab: Atoms) -> AdsorptionConfigurationGenerator:
    return AdsorptionConfigurationGenerator(
        slab,
        ExplicitSites(
            [[0], [1]],
            samplings=[
                Sampling(
                    n_oa=4,
                    orientation=FixedRotation(),
                    distances=[2.0],
                ),
                Sampling(
                    n_oa=6,
                    orientation=FixedRotation(),
                    distances=[2.0, 2.5],
                ),
            ],
        ),
        molecule("CO"),
    )


def test_budget(generator: AdsorptionConfigurationGenerator) -> None:
    assert generator.n_candidates == 4 + 12
    assert len(generator) == 16
    assert generator.offsets == (0, 4)


def test_global_index_maps_to_site(
    generator: AdsorptionConfigurationGenerator,
) -> None:
    assert generator.trial(1).meta["site"] == 0
    assert generator.trial(4).meta["site"] == 0
    fifth = generator.trial(5)
    assert fifth.meta["site"] == 1
    assert fifth.meta["i"] == 1
    assert fifth.meta["k"] == 1
    last = generator.trial(16)
    assert last.meta["site"] == 1
    assert last.meta["i"] == 6
    assert last.meta["k"] == 2
    assert last.index == 16
    assert last.n_total == 16


def test_generate_across_the_boundary(
    generator: AdsorptionConfigurationGenerator,
) -> None:
    chunk = list(generator.generate(3, 6))
    assert [trial.index for trial in chunk] == [3, 4, 5, 6]
    assert [trial.meta["site"] for trial in chunk] == [0, 0, 1, 1]
    assert len(list(generator.generate())) == 16
    with pytest.raises(IndexError):
        list(generator.generate(0, 1))
    with pytest.raises(IndexError):
        list(generator.generate(1, 17))


def test_empty_components(slab: Atoms) -> None:
    with pytest.raises(ValueError):
        AdsorptionConfigurationGenerator(
            slab,
            ExplicitSites([]),
            molecule("CO"),
        )


def test_signature(generator: AdsorptionConfigurationGenerator) -> None:
    signature = generator.signature()
    assert signature["kind"] == "adsorption"
    assert signature["sites"]["n"] == 2
    assert signature["factors"]["n_components"] == 2


def test_trial_carries_the_resolved_site(
    generator: AdsorptionConfigurationGenerator,
    slab: Atoms,
) -> None:
    """Every trial records the core and the centre of its site."""
    first = generator.trial(1)
    assert first.meta["site_core"] == [0]
    assert first.meta["site_center"] == pytest.approx(list(slab.positions[0]))
    last = generator.trial(16)
    assert last.meta["site_core"] == [1]
    assert last.meta["site_center"] == pytest.approx(list(slab.positions[1]))


def test_autosites_cu111_2x2_and_3x3_separation_and_multiplicities() -> None:
    """AutoSites separates fcc/hcp hollows and reports exact multiplicities."""
    from adsorption.geometry.site_sources import AutoSites

    slab2 = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    slab2.pbc = (True, True, False)
    auto2 = AutoSites(max_ncore=3).resolve(slab2)
    assert auto2.policy["version"] == 2
    by_len2: dict[int, list[int]] = {}
    for spec in auto2.specs:
        by_len2.setdefault(len(spec.geometry.core_indices), []).append(
            spec.multiplicity
        )
    assert by_len2[1] == [4]
    assert by_len2[2] == [12]
    assert sorted(by_len2[3]) == [4, 4]

    slab3 = fcc111("Cu", size=(3, 3, 3), vacuum=8.0)
    slab3.pbc = (True, True, False)
    auto3 = AutoSites(max_ncore=3).resolve(slab3)
    by_len3: dict[int, list[int]] = {}
    for spec in auto3.specs:
        by_len3.setdefault(len(spec.geometry.core_indices), []).append(
            spec.multiplicity
        )
    assert by_len3[1] == [9]
    assert by_len3[2] == [27]
    assert sorted(by_len3[3]) == [9, 9]


def test_graphene_normal_supports_pbc_ttf_and_ttt() -> None:
    """Centrosymmetric graphene sheets resolve a unit z normal."""
    from ase.build import graphene

    from adsorption.geometry.site import build_site

    for pbc in ((True, True, False), (True, True, True)):
        sheet = graphene(formula="C2", size=(3, 3, 1), vacuum=6.0)
        sheet.pbc = pbc
        site = build_site(sheet, [0])
        assert abs(float(site.normal[2])) == pytest.approx(1.0, abs=1e-6)


def test_stepped_core_contact_distance_clears_raised_atom() -> None:
    """Stepped cores account for raised core atoms in contact_distance."""
    from adsorption.geometry.contact import contact_distance, pair_floor
    from adsorption.geometry.site import build_site

    step_slab = fcc111("Cu", size=(3, 3, 3), vacuum=8.0)
    step_slab.pbc = (True, True, False)
    top_z = float(np.max(step_slab.positions[:, 2]))
    hi_idx = int(np.argmax(step_slab.positions[:, 2]))
    step_slab.positions[hi_idx, 2] = top_z + 1.2
    nbr_top = [
        i
        for i in range(len(step_slab))
        if i != hi_idx and abs(step_slab.positions[i, 2] - top_z) < 0.1
    ]
    closest_nbr = min(
        nbr_top,
        key=lambda i: float(step_slab.get_distance(hi_idx, i, mic=True)),
    )
    step_site = build_site(step_slab, [hi_idx, closest_nbr])
    d_step = contact_distance(step_site, [8])
    probe = step_site.center + d_step * step_site.normal
    d_hi_probe = float(np.linalg.norm(probe - step_slab.positions[hi_idx]))
    assert d_hi_probe >= pair_floor(29, 8) - 1e-6


def test_all_cores_uses_public_site_api_and_matches_compact_centers() -> None:
    """Public get_site_core matches _collect_site_tuples; centers match 4x4."""
    from graphatoms import System

    from adsorption.geometry.mic import displacements_mic
    from adsorption.geometry.shell import compact_core_centers
    from adsorption.geometry.site_sources import (
        _all_cores,
        _is_valid_cycle_core,
    )

    slab = fcc111("Cu", size=(3, 3, 3), vacuum=8.0)
    slab.pbc = (True, True, False)
    sys = System.from_ase(slab, parse_atoms_is_outer_or_not=True)
    got = _all_cores(sys, 3)
    assert len(got) > 0
    for core in got:
        if len(core) >= 3:
            assert _is_valid_cycle_core(sys, core)

    # On 4x4 Cu(111), compact_core_centers matches classic ref-atom mean_mic.
    slab4 = fcc111("Cu", size=(4, 4, 3), vacuum=8.0)
    slab4.pbc = (True, True, False)
    core = [len(slab4) - 1, len(slab4) - 2, len(slab4) - 5]
    pos = slab4.positions[core]
    cell = slab4.cell.array
    pbc = slab4.pbc
    classic = pos[0] + displacements_mic(pos - pos[0], cell, pbc).mean(axis=0)
    compact = compact_core_centers(pos, cell, pbc)[0]
    np.testing.assert_allclose(compact, classic, atol=1e-12)


def test_pymatgen_sites_keeps_four_fold_and_2x2_hollows() -> None:
    """PymatgenSites preserves fcc(100) 4-fold and 2x2 fcc+hcp hollows."""
    pytest.importorskip("pymatgen")
    from ase.build import fcc100

    from adsorption.geometry.external_sites import (
        PymatgenSites,
        find_sites_pymatgen,
    )

    cu100 = fcc100("Cu", (2, 2, 3), vacuum=8.0)
    cu100.pbc = (True, True, False)
    pmg_100 = find_sites_pymatgen(cu100, symm_reduce=0.01)
    assert any(len(s.indices) == 4 for s in pmg_100)
    pmg_100_res = PymatgenSites(symm_reduce=0.01).resolve(cu100)
    assert any(s.geometry.core_size == 4 for s in pmg_100_res.specs)

    slab2 = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    slab2.pbc = (True, True, False)
    pmg_2x2 = PymatgenSites(symm_reduce=0.01).resolve(slab2)
    assert sum(s.geometry.core_size == 3 for s in pmg_2x2.specs) == 2


def test_acat_sites_preserves_2x2_fcc_and_hcp_hollows() -> None:
    """AcatSites keeps distinct periodic realizations of identical 2x2 cores."""
    pytest.importorskip("acat")
    from adsorption.geometry.external_sites import AcatSites

    slab2 = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    slab2.pbc = (True, True, False)
    acat_2x2 = AcatSites().resolve(slab2)
    assert sum(s.geometry.core_size == 3 for s in acat_2x2.specs) == 2
