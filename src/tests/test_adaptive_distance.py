# ruff: noqa D103 E501
"""Tests of the adaptive distance array: the closed-form d*, its end points,
and the product and random generators in the adaptive mode."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, molecule

from adsorption.filters import GeometryFilter
from adsorption.generate import (
    AdsorptionConfigurationGenerator,
    RandomConfigurationGenerator,
    Sampling,
)
from adsorption.geometry import (
    adaptive_bounds,
    adaptive_contact,
    adaptive_environment,
    adsorbate_radius,
    pair_floor,
)


@pytest.fixture(scope="module")
def slab() -> Atoms:
    return fcc111("Cu", (4, 4, 3), vacuum=8.0, orthogonal=True, periodic=True)


def _top(slab: Atoms) -> list[int]:
    return [int(np.argmax(slab.positions[:, 2]))]


def _hollow(slab: Atoms) -> list[int]:
    top = np.flatnonzero(slab.positions[:, 2] > slab.positions[:, 2].max() - 0.1)
    first = int(top[0])
    distance = slab.get_distances(first, top, mic=True)
    neighbors = top[np.argsort(distance)[1:3]]
    return [first, *map(int, neighbors)]


# -- closed form ------------------------------------------------------------


def test_on_axis_pair_gives_the_floor() -> None:
    floor = pair_floor(29, 8)
    d_star = adaptive_contact(
        np.zeros((1, 3)), [29], [[0.0, 0.0, 1.0]], np.zeros((1, 3)), [8]
    )
    assert d_star[0] == pytest.approx(floor)


def test_off_axis_pair_gives_the_upper_root() -> None:
    floor = pair_floor(29, 8)
    lateral = 0.5 * floor
    d_star = adaptive_contact(
        np.zeros((1, 3)),
        [29],
        [[0.0, 0.0, 1.0]],
        np.array([[lateral, 0.0, -0.3]]),
        [8],
    )
    expected = 0.3 + np.sqrt(floor**2 - lateral**2)
    assert d_star[0] == pytest.approx(expected)
    far = adaptive_contact(
        np.zeros((1, 3)),
        [29],
        [[0.0, 0.0, 1.0]],
        np.array([[2.0 * floor, 0.0, 0.0]]),
        [8],
    )
    assert far[0] == -np.inf


def test_bounds_clip_at_the_floor_and_flag_blocked() -> None:
    low, high, blocked = adaptive_bounds(
        np.array([-1.0, 0.2, 2.0, 9.0]), 1.5, d_floor=0.5, d_pad=3.0
    )
    np.testing.assert_allclose(low, [0.5, 0.5, 2.0, 9.0])
    assert high == pytest.approx(4.5)
    np.testing.assert_array_equal(blocked, [False, False, False, True])


def test_periodic_images_match_an_explicit_supercell() -> None:
    small = fcc111("Cu", (2, 2, 3), vacuum=8.0, orthogonal=True, periodic=True)
    big = small.repeat((5, 5, 1))
    big.pbc = [False, False, False]
    cell = small.cell.array
    center = small.positions[_top(small)[0]] + 2 * cell[0] + 2 * cell[1]
    co = molecule("CO")
    body = co.positions - co.get_center_of_mass()
    rng = np.random.default_rng(0)
    directions = rng.normal(size=(40, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    directions[:, 2] = np.abs(directions[:, 2])
    reach = 8.0
    periodic = adaptive_contact(
        *adaptive_environment(
            small.positions, small.numbers, center, reach,
            cell=small.cell.array, pbc=small.pbc,
        ),
        directions, body, co.numbers,
    )
    explicit = adaptive_contact(
        *adaptive_environment(big.positions, big.numbers, center, reach),
        directions, body, co.numbers,
    )
    np.testing.assert_allclose(periodic, explicit)


# -- product generator ------------------------------------------------------


@pytest.mark.parametrize("name", ["CO", "HCOOH", "C6H6"])
@pytest.mark.parametrize("site", ["top", "hollow"])
def test_every_unblocked_placement_passes_the_screen(
    slab: Atoms, name: str, site: str
) -> None:
    core = _top(slab) if site == "top" else _hollow(slab)
    adsorbate = molecule(name)
    generator = AdsorptionConfigurationGenerator(
        slab, core, adsorbate, n_oa=16, n_rot=12, n_d=3,
        hemisphere=True, d_mode="adaptive",
    )
    screen = GeometryFilter()
    high = adsorbate_radius(adsorbate) + 3.0
    first_layer = []
    for trial in generator.generate():
        meta = trial.meta
        assert meta["d_mode"] == "adaptive"
        assert meta["d_lo"] >= 0.5
        assert meta["d_hi"] == pytest.approx(high)
        if meta["blocked"]:
            continue
        verdict = screen.evaluate(trial)
        assert verdict.accepted
        if meta["k"] == 1:
            assert meta["distance"] == pytest.approx(meta["d_lo"])
            if meta["d_lo"] > 0.5 + 1e-5:
                first_layer.append(verdict.value)
        if meta["k"] == 3:
            assert meta["distance"] == pytest.approx(meta["d_hi"])
    assert first_layer
    assert min(first_layer) == pytest.approx(0.0, abs=1e-4)


def test_blocked_placements_keep_their_label(slab: Atoms) -> None:
    generator = AdsorptionConfigurationGenerator(
        slab, _top(slab), molecule("C6H6"), n_oa=12, n_rot=8, n_d=3,
        d_mode="adaptive", d_pad=0.0,
    )
    trials = list(generator.generate())
    assert len(trials) == generator.n_candidates
    blocked = [trial for trial in trials if trial.meta["blocked"]]
    assert blocked
    for trial in blocked:
        assert trial.meta["distance"] == pytest.approx(trial.meta["d_lo"])
        assert trial.meta["d_lo"] > trial.meta["d_hi"]


def test_serial_number_and_partition_are_unchanged(slab: Atoms) -> None:
    kwargs = dict(n_oa=8, n_rot=6, n_d=2, d_mode="adaptive")
    whole = AdsorptionConfigurationGenerator(
        slab, _top(slab), molecule("CO"), **kwargs
    )
    parts = AdsorptionConfigurationGenerator(
        slab, _top(slab), molecule("CO"), **kwargs
    )
    reference = [trial.atoms.positions for trial in whole.generate()]
    assert len(reference) == 8 * 6 * 2
    pieces = []
    for start, stop in [(1, 7), (8, 50), (51, 96)]:
        pieces.extend(trial.atoms.positions for trial in parts.generate(start, stop))
    for left, right in zip(reference, pieces, strict=True):
        np.testing.assert_allclose(left, right)
    single = AdsorptionConfigurationGenerator(
        slab, _top(slab), molecule("CO"), **kwargs
    )
    for kappa in (1, 17, 96):
        np.testing.assert_allclose(
            single.trial(kappa).atoms.positions, reference[kappa - 1]
        )


def test_single_atom(slab: Atoms) -> None:
    generator = AdsorptionConfigurationGenerator(
        slab, _hollow(slab), Atoms("O", positions=[[0, 0, 0]]),
        n_oa=10, n_rot=5, n_d=2, hemisphere=True, d_mode="adaptive",
    )
    assert generator.n_rot == 1
    screen = GeometryFilter()
    for trial in generator.generate():
        assert trial.meta["d_hi"] == pytest.approx(3.0)
        if not trial.meta["blocked"]:
            assert screen.evaluate(trial).accepted


def test_array_mode_is_unchanged(slab: Atoms) -> None:
    generator = AdsorptionConfigurationGenerator(
        slab, _top(slab), molecule("CO"), n_oa=4, n_rot=2, n_d=3
    )
    trial = generator.trial(1)
    assert "d_mode" not in trial.meta
    assert generator.sampling.signature()["d_mode"] == "array"


# -- random generator -------------------------------------------------------


def test_random_draws_lie_between_the_adaptive_ends(slab: Atoms) -> None:
    generator = RandomConfigurationGenerator(
        slab, _hollow(slab), molecule("HCOOH"), n_oa=10, n_rot=10, n_d=2,
        hemisphere=True, d_mode="adaptive", seed=3,
    )
    screen = GeometryFilter()
    for trial in generator.generate():
        meta = trial.meta
        if meta["blocked"]:
            assert meta["distance"] == pytest.approx(meta["d_lo"])
            continue
        assert meta["d_lo"] <= meta["distance"] <= meta["d_hi"]
        assert screen.evaluate(trial).accepted
    again = RandomConfigurationGenerator(
        slab, _hollow(slab), molecule("HCOOH"), n_oa=10, n_rot=10, n_d=2,
        hemisphere=True, d_mode="adaptive", seed=3,
    )
    np.testing.assert_allclose(
        again.trial(77).atoms.positions, generator.trial(77).atoms.positions
    )
    assert "adaptive" in generator.signature()["placement"]["distance"]


# -- protocol ---------------------------------------------------------------


def test_sampling_validation() -> None:
    with pytest.raises(ValueError):
        Sampling(d_mode="adaptive", distances=[1.0, 2.0])
    with pytest.raises(ValueError):
        Sampling(d_mode="nearest")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Sampling(d_mode="adaptive", d_floor=-0.1)
    signature = Sampling(d_mode="adaptive").signature()
    assert signature["d_mode"] == "adaptive"
    assert signature["d_floor"] == 0.5
    assert signature["d_pad"] == 3.0
