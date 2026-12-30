"""Tests for upstream ArrayFF and GraphAtoms API compatibility fallbacks."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111

from adsorption._bliss import (
    call_local_adsorption_key,
    call_local_adsorption_keys,
)
from adsorption.filters.strain import (
    AdsorbateStrainFilter,
    _build_strain_potential,
    _compute_strain_energy,
)
from adsorption.geometry.mic import PeriodicImageTree
from adsorption.geometry.site_sources import _unique_cores


def _cu_co_pair() -> tuple[Atoms, int, tuple[tuple[int, ...], ...]]:
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=10.0)
    n_sub = len(slab)
    z_top = float(np.max(slab.positions[:, 2])) + 2.0
    atoms = (
        slab.copy()
        + Atoms("CO", positions=[[0.0, 0.0, z_top], [0.0, 0.0, z_top + 1.15]])
        + Atoms("CO", positions=[[1.4, 0.0, z_top], [1.4, 0.0, z_top + 1.15]])
    )
    groups = ((n_sub, n_sub + 1), (n_sub + 2, n_sub + 3))
    return atoms, n_sub, groups


def test_periodic_image_tree_fallback_matches_native() -> None:
    """Fallback has_any_within and query_nearest match native MICKDTree."""
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=10.0)
    tree = PeriodicImageTree(slab.positions, slab.cell.array, slab.pbc, 5.0)
    queries = np.array(
        [
            slab.positions[0] + np.array([0.0, 0.0, 1.8]),
            slab.positions[-1] + np.array([0.5, 0.5, 4.2]),
        ]
    )

    for radius in (1.5, 2.0, np.array([1.9, 1.0]), np.array([1.0, 4.9])):
        assert tree.has_any_within(queries, radius) == (
            tree._fallback_has_any_within(queries, radius)
        )

    for k in (1, 3):
        d_nat, i_nat = tree.query_nearest(queries, k=k)
        d_fb, i_fb = tree._fallback_query_nearest(queries, k=k)
        np.testing.assert_allclose(d_fb, d_nat, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(i_fb, i_nat)


def test_strain_potential_fallback_matches_native() -> None:
    """Fallback PowerRepulsion and Mie strain energies match native ArrayFF."""
    atoms, n_sub, groups = _cu_co_pair()
    mask = np.zeros(len(atoms), dtype=bool)
    mask[n_sub:] = True

    for model in ("power_repulsion", "mie"):
        pot_nat = _build_strain_potential(
            model,
            exponent=3.0 if model == "power_repulsion" else 12.0,
            m_exponent=6.0,
            strength=0.1,
            cutoff=6.0,
            force_fallback=False,
        )
        pot_fb = _build_strain_potential(
            model,
            exponent=3.0 if model == "power_repulsion" else 12.0,
            m_exponent=6.0,
            strength=0.1,
            cutoff=6.0,
            force_fallback=True,
        )
        e_nat = _compute_strain_energy(
            atoms,
            mask,
            potential=pot_nat,
            adsorbate_groups=groups,
            force_fallback=False,
        )
        e_fb = _compute_strain_energy(
            atoms,
            mask,
            potential=pot_fb,
            adsorbate_groups=groups,
            force_fallback=True,
        )
        assert e_fb == pytest.approx(e_nat, rel=1e-12, abs=1e-12)

        flt = AdsorbateStrainFilter(max_strain=0.5, model=model)
        assert flt.potential is not None


def test_local_key_compat_omits_default_extended_kwargs() -> None:
    """Legacy local_adsorption_key(s) signatures omit default optional flags."""
    atoms, n_sub, _ = _cu_co_pair()
    seen: list[dict[str, object]] = []

    def legacy_key(
        _atoms: Atoms,
        *,
        is_adsorbate: int,
        reference: object = None,
        substrate_color: str = "wl",
        include_hbonds: bool = True,
        hbond_min_angle: float | None = None,
        parse_bonds: object = None,
        pair_overrides: object = None,
        method: str = "bliss",
    ) -> str:
        seen.append({"is_adsorbate": is_adsorbate, "method": method})
        return "legacy_key_ok"

    def legacy_keys(
        structures: list[Atoms],
        *,
        is_adsorbate: int,
        reference: object = None,
        substrate_color: str = "wl",
        include_hbonds: bool = True,
        hbond_min_angle: float | None = None,
        parse_bonds: object = None,
        pair_overrides: object = None,
        method: str = "bliss",
    ) -> list[str]:
        return ["legacy_key_ok"] * len(structures)

    out_one = call_local_adsorption_key(
        atoms,
        is_adsorbate=n_sub,
        parse_bonds={"method": "raw"},
        _fn=legacy_key,
    )
    assert out_one == "legacy_key_ok"
    assert len(seen) == 1

    out_many = call_local_adsorption_keys(
        [atoms],
        is_adsorbate=n_sub,
        parse_bonds={"method": "raw"},
        _fn=legacy_keys,
    )
    assert out_many == ["legacy_key_ok"]

    with pytest.raises(NotImplementedError, match="graphatoms>=4.2.1"):
        call_local_adsorption_key(
            atoms,
            is_adsorbate=n_sub,
            distinguish_inter_adsorbate_hbond=True,
            parse_bonds={"method": "raw"},
            _fn=legacy_key,
        )

    with pytest.raises(NotImplementedError, match="graphatoms>=4.2.1"):
        call_local_adsorption_keys(
            [atoms],
            is_adsorbate=n_sub,
            substrate_bonds="actual",
            parse_bonds={"method": "raw"},
            _fn=legacy_keys,
        )

    with pytest.raises(NotImplementedError, match="graphatoms>=4.2.0"):
        call_local_adsorption_key(
            atoms,
            is_adsorbate=n_sub,
            substrate_topology="binding",
            parse_bonds={"method": "raw"},
            _fn=legacy_key,
        )


def test_unique_cores_omits_respect_tags_on_legacy_system() -> None:
    """Legacy System.get_site_core_idx without respect_tags stays compatible."""

    class _LegacySystem:
        def get_site_core_idx(
            self,
            max_ncore: int = 3,
            exclude_adsorbate_atoms: bool = False,
            *,
            active: np.ndarray | None = None,
            reduce_method: str = "bliss",
            return_orbits: bool = False,
        ) -> tuple[np.ndarray, np.ndarray, list[list[tuple[int, ...]]]]:
            del max_ncore, active, reduce_method, return_orbits
            assert exclude_adsorbate_atoms is True
            return (
                np.array([[0, -1], [0, 1]], dtype=int),
                np.array([4, 8], dtype=int),
                [[(0,)], [(0, 1)]],
            )

    cores, mults = _unique_cores(
        _LegacySystem(),  # type: ignore[arg-type]
        max_ncore=2,
        exclude_adsorbate_atoms=True,
        respect_tags=True,
    )
    assert cores == [(0,), (0, 1)]
    assert mults == [4, 8]
