# ruff: noqa D103 E501
"""Tests of the orientation-manifold selection."""

import pytest
from ase import Atoms
from ase.build import molecule

from adsorption.generate import build_orientation, detect_shape
from adsorption.geometry import SuperFibonacciSO3, ShortestArcSet


def test_detect_shape() -> None:
    assert detect_shape(Atoms("He")) == "fixed"
    assert detect_shape(molecule("CO")) == "s2"
    assert detect_shape(molecule("H2O")) == "so3"
    assert detect_shape(molecule("CH4")) == "so3"
    assert detect_shape(molecule("C6H6")) == "so3"


def test_explicit_kind() -> None:
    adsorbate = molecule("CO")
    kind, orientation = build_orientation("fixed", adsorbate, n=8)
    assert kind == "fixed"
    assert orientation.count() == 1
    kind, orientation = build_orientation("s2", adsorbate, n=8)
    assert kind == "s2"
    assert isinstance(orientation, ShortestArcSet)
    kind, orientation = build_orientation("so3", adsorbate, n=8)
    assert kind == "so3"
    assert isinstance(orientation, SuperFibonacciSO3)


def test_auto() -> None:
    kind, orientation = build_orientation("auto", molecule("H2O"), n=8)
    assert kind == "so3"
    assert orientation.count() == 8


def test_unknown_kind() -> None:
    with pytest.raises(ValueError):
        build_orientation("maybe", molecule("CO"), n=8)  # type: ignore[arg-type]


def test_s2_linear_axis_is_canonical_and_sign_invariant() -> None:
    """Linear molecules select their principal axis with deterministic sign."""
    import numpy as np
    from ase import Atoms

    co_x = Atoms("CO", positions=[[0.0, 0.0, 0.0], [1.15, 0.0, 0.0]])
    co_neg_x = Atoms("CO", positions=[[0.0, 0.0, 0.0], [-1.15, 0.0, 0.0]])
    co_z = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, -1.15]])

    k_x, r_x = build_orientation("auto", co_x, n=8)
    _, r_neg_x = build_orientation("auto", co_neg_x, n=8)
    k_z, r_z = build_orientation("auto", co_z, n=8)

    assert k_x == "s2" and k_z == "s2"
    np.testing.assert_allclose(r_x.axis, [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(r_neg_x.axis, [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(r_z.axis, [0.0, 0.0, 1.0], atol=1e-6)


def test_s2_oblate_symmetric_top_uses_unique_out_of_plane_axis() -> None:
    """Explicit kind='s2' on planar benzene picks its z symmetry axis."""
    import numpy as np

    benz = molecule("C6H6")
    kind, rot_set = build_orientation("s2", benz, n=8)
    assert kind == "s2"
    # Benzene from ase.build.molecule lies in the xy plane; symmetry axis is z.
    np.testing.assert_allclose(
        np.abs(rot_set.axis), [0.0, 0.0, 1.0], atol=1e-4
    )
