# ruff: noqa D103 E501
"""Tests of the geometric-tolerance mixin on the GraphAtoms system classes."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, molecule
from graphatoms import system as ga

from adsorption.analysis.basins import fingerprint
from adsorption.analysis.labels import label_structure
from adsorption.base import Trial
from adsorption.filters import GeometryFilter
from adsorption.generate import AdsorptionConfigurationGenerator
from adsorption.geometry import build_site, contact_distance
from adsorption.system import (
    Cluster,
    Gas,
    GeometricTolerance,
    GeometricToleranceMixin,
    SysGraph,
    System,
)


@pytest.fixture(scope="module")
def slab() -> Atoms:
    return fcc111("Cu", (3, 4, 3), vacuum=8.0, orthogonal=True, periodic=True)


def _top(slab: Atoms) -> int:
    return int(np.argmax(slab.positions[:, 2]))


def _adsorbed(slab: Atoms, height: float, **kwargs) -> System:
    co = molecule("CO")
    co.translate(slab.positions[_top(slab)] + [0, 0, height] - co.positions[1])
    atoms = slab + co
    flags = np.arange(len(atoms)) >= len(slab)
    return System.from_ase(atoms, is_adsorbate=flags, **kwargs)


def test_classes_combine_the_mixin() -> None:
    for ours, theirs in (
        (SysGraph, ga.SysGraph),
        (System, ga.System),
        (Cluster, ga.Cluster),
        (Gas, ga.Gas),
    ):
        assert issubclass(ours, theirs)
        assert issubclass(ours, GeometricToleranceMixin)
        assert ours.__mro__[1] is GeometricToleranceMixin


def test_defaults_are_those_of_the_manuscript() -> None:
    tolerance = GeometricTolerance()
    assert tolerance.bond_delta == 0.3
    assert tolerance.floor_scale == 1.0
    assert (tolerance.bond_scale, tolerance.desorb_scale) == (1.25, 1.5)
    assert tolerance.max_substrate_shift == 1.0
    assert (tolerance.fingerprint_cut, tolerance.fingerprint_length) == (6.0, 32)
    assert (tolerance.tau_f, tolerance.tau_e) == (0.2, 0.05)
    assert (tolerance.d_floor, tolerance.d_pad) == (0.5, 3.0)
    tight = tolerance.tight()
    assert (tight.tau_f, tight.tau_e) == (0.1, 0.02)
    with pytest.raises(ValueError):
        GeometricTolerance(tau_f=-1.0)


def test_from_ase_returns_the_combined_class(slab: Atoms) -> None:
    system = _adsorbed(slab, 2.0)
    assert type(system) is System
    assert isinstance(system, ga.System)
    assert len(system.adsorbate_atoms()) == 2
    assert len(system.substrate_atoms()) == len(slab)


def test_screen_matches_the_geometry_filter(slab: Atoms) -> None:
    screen = GeometryFilter()
    for height in (0.8, 1.6, 2.5):
        system = _adsorbed(slab, height)
        atoms, n_substrate = system.split_atoms()
        verdict = screen.evaluate(
            Trial(atoms=atoms, index=1, n_total=1, meta={"n_substrate": n_substrate})
        )
        assert system.interface_slack() == pytest.approx(verdict.value)
        assert system.passes_screen() == verdict.accepted
    assert not _adsorbed(slab, 0.8).passes_screen()
    assert _adsorbed(slab, 2.5).passes_screen()


def test_contact_distance_and_radius(slab: Atoms) -> None:
    system = _adsorbed(slab, 2.0)
    core = [_top(slab)]
    expected = contact_distance(build_site(slab, core), [6, 8])
    assert system.contact_distance(core) == pytest.approx(expected)
    co = molecule("CO")
    radius = np.linalg.norm(co.positions - co.get_center_of_mass(), axis=1).max()
    assert system.adsorbate_radius() == pytest.approx(radius)
    with pytest.raises(ValueError):
        system.contact_distance([len(slab)])


def test_adaptive_bounds_match_the_generator(slab: Atoms) -> None:
    substrate = System.from_ase(slab)
    co = molecule("CO")
    generator = AdsorptionConfigurationGenerator(
        slab, [_top(slab)], co, n_oa=12, n_rot=6, n_d=2,
        hemisphere=True, d_mode="adaptive",
    )
    center = substrate.site_center([_top(slab)])
    np.testing.assert_allclose(center, generator.site.center)
    for j in range(1, generator.n_rot + 1):
        quaternion = generator.orientation.quaternion(j - 1)
        low, high, blocked = substrate.adaptive_bounds(
            center, generator.unit, co, quaternion
        )
        distances = substrate.adaptive_distances(
            center, generator.unit, 2, co, quaternion
        )
        for i in range(1, generator.n_oa + 1):
            meta = generator.trial(((i - 1) * generator.n_rot + (j - 1)) * 2 + 1).meta
            assert meta["d_lo"] == pytest.approx(low[i - 1], abs=1e-5)
            assert meta["d_hi"] == pytest.approx(high)
            assert meta["blocked"] == bool(blocked[i - 1])
            assert distances[i - 1, 0] == pytest.approx(low[i - 1])


def test_label_and_fingerprint_wrap_the_analysis(slab: Atoms) -> None:
    start = _adsorbed(slab, 2.0)
    same = _adsorbed(slab, 2.02)
    far = _adsorbed(slab, 7.0)
    atoms, n_substrate = start.split_atoms()
    assert start.geometric_label(start)["label"] == "intact"
    assert far.geometric_label(start)["label"] == "desorbed"
    expected = label_structure(atoms, far.split_atoms()[0], n_substrate)
    assert far.geometric_label(atoms) == expected
    np.testing.assert_allclose(
        start.fingerprint(), fingerprint(atoms, n_substrate)
    )
    assert start.is_same_minimum(same)
    assert not start.is_same_minimum(far)


def test_energy_enters_the_identification(slab: Atoms) -> None:
    low = _adsorbed(slab, 2.0, energy=-1.00)
    near = _adsorbed(slab, 2.0, energy=-0.97)
    high = _adsorbed(slab, 2.0, energy=-0.90)
    assert low.is_same_minimum(near)
    assert not low.is_same_minimum(near, tight=True)
    assert not low.is_same_minimum(high)


def test_interface_methods_need_the_adsorbate_flag(slab: Atoms) -> None:
    bare = System.from_ase(slab)
    with pytest.raises(ValueError):
        bare.interface_slack()
    with pytest.raises(ValueError):
        bare.fingerprint()
