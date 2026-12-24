"""Tests for consolidated external sites, fast poses, and ArrayFF delegation."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import fcc111, molecule
from ase.calculators.emt import EMT
from graphatoms.system import Gas, System

from adsorption.filters.relaxation import call_optimization
from adsorption.generate import (
    SiteFrame,
    compute_site_frame,
    generate_adsorption_poses,
)
from adsorption.geometry import (
    PymatgenSites,
    find_sites_pymatgen,
)
from adsorption.geometry.mic import PeriodicImageTree


def test_site_frame_and_generate_adsorption_poses():
    """Verify SiteFrame and generate_adsorption_poses on Cu(111)+CO."""
    slab = fcc111("Cu", size=(3, 3, 3), vacuum=8.0)
    sys = System.from_ase(slab, parse_atoms_is_outer_or_not=True)
    gas = Gas.from_ase(molecule("CO"))
    top = int(np.argmax(slab.positions[:, 2]))

    frame = compute_site_frame(sys, [top])
    assert isinstance(frame, SiteFrame)
    assert frame.normal[2] > 0.9

    poses = generate_adsorption_poses(sys, [top], gas, max_poses=4, rng=42)
    assert poses.ndim == 3
    assert poses.shape[1:] == (gas.natoms, 3)
    assert len(poses) >= 1


def test_pymatgen_sites_source():
    """Verify PymatgenSites resolves periodic slab sites."""
    pytest.importorskip("pymatgen")
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    raw = find_sites_pymatgen(slab, symm_reduce=0.01)
    assert len(raw) > 0
    resolved = PymatgenSites(symm_reduce=0.01).resolve(slab)
    assert len(resolved.specs) > 0


def test_periodic_image_tree_delegates_to_arrayff():
    """Verify PeriodicImageTree delegates cleanly to arrayff.neighbors."""
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    tree = PeriodicImageTree(slab.positions, slab.cell.array, slab.pbc, 4.0)
    top_z = float(slab.positions[:, 2].max())
    query = np.array([[0.0, 0.0, top_z + 2.0]])
    owner, ads, dist, delta = tree.query_raw(query, return_vectors=True)
    assert len(owner) > 0
    np.testing.assert_allclose(np.linalg.norm(delta, axis=1), dist, atol=1e-12)
    assert np.all(delta[:, 2] >= -1e-6)


def test_call_optimization_delegates_to_arrayff():
    """Verify call_optimization delegates cleanly to arrayff.optimize."""
    co = molecule("CO")
    co.positions[1, 2] += 0.2
    res = call_optimization(co, EMT(), max_steps=30, fmax=0.05)
    assert res.converged
    assert res.latest.calc is not None
