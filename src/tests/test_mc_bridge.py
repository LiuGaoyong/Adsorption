"""Tests for :class:`adsorption.mc_bridge.AdsorptionPoseProposal`."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111

from adsorption import AdsorptionPoseProposal, GraphAtomsSites
from adsorption.geometry.site_sources import ExplicitSites


def _cu111(
    size: tuple[int, int, int] = (2, 2, 3), vacuum: float = 8.0
) -> Atoms:
    slab = fcc111("Cu", size=size, vacuum=vacuum)
    slab.pbc = (True, True, False)
    return slab


def test_mc_bridge_rejects_unique_site_source_and_zero_cell() -> None:
    """Reject symmetry-reduced site sources and degenerate cells."""
    slab = _cu111()
    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])

    with pytest.raises(ValueError, match="unique=False"):
        AdsorptionPoseProposal(
            co,
            n_clean_substrate=len(slab),
            site_source=GraphAtomsSites(max_ncore=1, unique=True),
        )

    zero_cell = slab.copy()
    zero_cell.set_cell(np.zeros((3, 3)))
    prop = AdsorptionPoseProposal(
        co,
        n_clean_substrate=len(slab),
        site_source=ExplicitSites([[len(slab) - 1]]),
    )
    with pytest.raises(ValueError, match="non-zero cell volume"):
        prop.propose(zero_cell, np.random.default_rng(0))


def test_mc_bridge_warns_on_deprecated_parameters() -> None:
    """Emit DeprecationWarning when ignored legacy arguments are supplied."""
    slab = _cu111()
    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])
    with pytest.warns(DeprecationWarning, match="n_azimuth"):
        AdsorptionPoseProposal(
            co, n_clean_substrate=len(slab), n_azimuth=6
        )
    with pytest.warns(DeprecationWarning, match="max_poses_per_site"):
        AdsorptionPoseProposal(
            co, n_clean_substrate=len(slab), max_poses_per_site=4
        )


def test_mc_bridge_exact_forward_reverse_log_q_and_wrap() -> None:
    """Verify exact detailed-balance density parity under z_bounds and PBC."""
    slab = _cu111()
    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])
    z_top = float(np.max(slab.positions[:, 2]))
    z_bounds = (z_top + 1.0, z_top + 5.5)
    prop = AdsorptionPoseProposal(
        co,
        n_clean_substrate=len(slab),
        site_source=GraphAtomsSites(max_ncore=2, unique=False),
        sigma_pos=0.25,
        z_bounds=z_bounds,
        uniform_weight=0.05,
    )
    rng = np.random.default_rng(123)
    mol0, log_q0 = prop.propose(slab, rng)
    assert z_bounds[0] <= mol0.get_center_of_mass()[2] <= z_bounds[1]
    assert abs(log_q0 - prop.reverse_log_q(slab, mol0)) < 1e-11

    wrapped_mol = mol0.copy()
    wrapped_mol.positions[1] += slab.cell.array[0]
    assert abs(log_q0 - prop.reverse_log_q(slab, wrapped_mol)) < 1e-11

    for _ in range(40):
        m_i, lq_i = prop.propose(slab, rng)
        rev_i = prop.reverse_log_q(slab, m_i)
        assert abs(lq_i - rev_i) < 1e-11


def test_mc_bridge_uniform_fallback_when_all_sites_blocked() -> None:
    """Fall back cleanly to the uniform exchange box when sites are full."""
    slab = _cu111()
    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])
    prop = AdsorptionPoseProposal(
        co,
        n_clean_substrate=len(slab),
        site_source=ExplicitSites([[len(slab) - 1]]),
    )
    site_center = prop._clean_site_centers(slab)[0]
    crowded = slab.copy() + Atoms("O", positions=[site_center])
    rng = np.random.default_rng(11)
    mol_fb, lq_fb = prop.propose(crowded, rng)
    assert len(mol_fb) == 2
    assert abs(lq_fb - prop.reverse_log_q(crowded, mol_fb)) < 1e-11


def test_mc_bridge_far_upper_tail_truncated_normal_parity() -> None:
    """Upper-tail z_bounds > 5 sigma above site center stay exact."""
    slab = _cu111()
    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])
    z_top = float(np.max(slab.positions[:, 2]))
    # Place z_lo well above the default site center (~z_top + 1.8) with small
    # sigma so a = (z_lo - c_z) / sigma > 5 triggers the upper-tail branch.
    prop = AdsorptionPoseProposal(
        co,
        n_clean_substrate=len(slab),
        site_source=ExplicitSites([[len(slab) - 1]]),
        sigma_pos=0.15,
        z_bounds=(z_top + 2.75, z_top + 4.0),
        uniform_weight=0.05,
    )
    rng = np.random.default_rng(29)
    for _ in range(20):
        mol, log_q = prop.propose(slab, rng)
        z_com = float(mol.get_center_of_mass()[2])
        assert z_top + 2.75 <= z_com <= z_top + 4.0
        rev = prop.reverse_log_q(slab, mol)
        assert np.isfinite(log_q) and abs(log_q - rev) < 1e-11


def test_mc_bridge_2d_zero_c_vector_with_z_bounds() -> None:
    """2D slabs with zero c-vector and z_bounds match padded-slab log_q."""
    slab = _cu111()
    co = Atoms("CO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]])
    z_top = float(np.max(slab.positions[:, 2]))
    z_bounds = (z_top + 1.0, z_top + 5.0)
    prop = AdsorptionPoseProposal(
        co,
        n_clean_substrate=len(slab),
        site_source=ExplicitSites([[len(slab) - 1]]),
        sigma_pos=0.25,
        z_bounds=z_bounds,
        uniform_weight=0.05,
    )
    for pbc in ((True, True, False), (True, True, True)):
        padded = slab.copy()
        padded.pbc = pbc
        flat = padded.copy()
        cell = flat.cell.array.copy()
        cell[2] = [0.0, 0.0, 0.0]
        flat.set_cell(cell, scale_atoms=False)
        mol, log_q = prop.propose(flat, np.random.default_rng(7))
        rev_flat = prop.reverse_log_q(flat, mol)
        rev_pad = prop.reverse_log_q(padded, mol)
        assert np.isfinite(log_q)
        assert abs(log_q - rev_flat) < 1e-11
        assert abs(rev_flat - rev_pad) < 1e-11
