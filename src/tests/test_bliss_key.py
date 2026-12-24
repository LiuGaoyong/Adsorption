# ruff: noqa: D103
"""The array bliss key must equal the graphatoms ``System`` bliss key."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc111, fcc211, hcp0001, molecule
from graphatoms.system import System

from adsorption._bliss import fast_bliss_key

_NN = "pymatgen.analysis.local_env."


def _reference(atoms: Atoms, digits: int | None) -> str:
    system = System.from_ase(atoms)
    if digits is None or system.pair is None or len(system.pair) == 0:
        return system.get_canonical_key("bliss")
    lengths = system.get_bond_distance_from_positions()
    system = type(system).from_dict({**system.to_dict(), "distance": lengths})
    return system.get_canonical_key("bliss", distance_digits=digits)


def _structures() -> list[Atoms]:
    rng = np.random.default_rng(3)
    out: list[Atoms] = [molecule("CH3CH2OH"), molecule("C6H6"), Atoms("H")]
    slabs = [
        fcc111("Cu", (3, 3, 3), vacuum=8.0),
        fcc111("Pt", (2, 2, 3), vacuum=8.0, orthogonal=True),
        hcp0001("Ru", (3, 3, 2), vacuum=6.0),
        fcc211("Pd", (6, 3, 3), vacuum=7.0),
    ]
    for slab in slabs:
        for name in ("CO", "CH3OH", "C2H4"):
            work = slab.copy()
            ads = molecule(name)
            ads.rotate(rng.uniform(0, 360), rng.normal(size=3), center="COM")
            top = work.positions[np.argmax(work.positions[:, 2]), :2]
            add_adsorbate(work, ads, rng.uniform(1.3, 2.4), tuple(top))
            work.positions += rng.normal(scale=0.03, size=work.positions.shape)
            out.append(work)
    cluster = fcc111("Cu", (3, 3, 2), vacuum=6.0)
    cluster.pbc = False
    out.append(cluster)
    return out


@pytest.mark.parametrize("digits", [None, 1, 2])
def test_fast_bliss_key_matches_graphatoms(digits: int | None) -> None:
    for atoms in _structures():
        assert fast_bliss_key(atoms, digits) == _reference(atoms, digits)


@pytest.mark.parametrize("digits", [None, 1])
def test_substrate_cache_keeps_the_key(digits: int | None) -> None:
    rng = np.random.default_rng(7)
    slab = fcc111("Cu", (3, 3, 3), vacuum=8.0)
    n = len(slab)
    for k in range(6):
        work = slab.copy()
        ads = molecule("CH3OH")
        ads.rotate(rng.uniform(0, 360), rng.normal(size=3), center="COM")
        add_adsorbate(work, ads, 1.8, tuple(work.positions[-1, :2]))
        # Displace one adsorbate atom by whole lattice vectors.
        work.positions[n + 1] += (k - 3) * work.cell[0] + k * work.cell[1]
        want = _reference(work, digits)
        # Twice: the first call registers the substrate, the second hits it.
        assert fast_bliss_key(work, digits, n_substrate=n) == want
        assert fast_bliss_key(work, digits, n_substrate=n) == want


def _reference_with(atoms: Atoms, digits: int | None, bonds: dict) -> str:
    from omegaconf import DictConfig

    parse = {"method": bonds["method"], "cfg": DictConfig(bonds["cfg"])}
    system = System.from_ase(atoms, parse_bonds=parse)
    if digits is None or system.pair is None or len(system.pair) == 0:
        return system.get_canonical_key("bliss")
    lengths = system.get_bond_distance_from_positions()
    system = type(system).from_dict({**system.to_dict(), "distance": lengths})
    return system.get_canonical_key("bliss", distance_digits=digits)


_RULES = [
    {"method": "raw", "cfg": {"plus_factor": 0.1, "multiply_factor": 1.2}},
    {"method": "raw", "cfg": {"plus_factor": 0.5}},
    {"method": "pymatgen", "cfg": {"_target_": _NN + "JmolNN"}},
    {"method": "pymatgen", "cfg": {"_target_": _NN + "EconNN"}},
    {"method": "pymatgen", "cfg": {"_target_": _NN + "MinimumDistanceNN"}},
]


@pytest.mark.parametrize("bonds", _RULES, ids=lambda b: str(b["cfg"]))
@pytest.mark.parametrize("digits", [None, 1])
def test_bond_rules_match_graphatoms(bonds: dict, digits: int | None) -> None:
    if bonds["method"] == "pymatgen":
        pytest.importorskip("pymatgen")
    structures = _structures()
    for atoms in structures[:3] + structures[3::4]:
        want = _reference_with(atoms, digits, bonds)
        assert fast_bliss_key(atoms, digits, bonds=bonds) == want
        n = len(atoms) - 2 if len(atoms) > 4 else None
        got = fast_bliss_key(atoms, digits, bonds=bonds, n_substrate=n)
        assert got == want


def test_pymatgen_strategy_instance_and_periodicity_checks() -> None:
    pytest.importorskip("pymatgen")
    from pymatgen.analysis.local_env import CrystalNN, JmolNN

    gas = molecule("CH3CH2OH")
    rule = {"method": "pymatgen", "cfg": JmolNN()}
    by_config = {"method": "pymatgen", "cfg": {"_target_": _NN + "JmolNN"}}
    assert fast_bliss_key(gas, 1, bonds=rule) == fast_bliss_key(
        gas, 1, bonds=by_config
    )
    # A pre-built strategy keeps its arguments in the description.
    from adsorption._bliss import BondRule

    loose = BondRule.from_config({"method": "pymatgen", "cfg": JmolNN(tol=0.6)})
    assert loose.config["cfg"]["tol"] == 0.6
    with pytest.raises(RuntimeError, match="nonperiodic"):
        fast_bliss_key(gas, bonds={"method": "pymatgen", "cfg": CrystalNN()})
    with pytest.raises(ValueError, match="not supported"):
        fast_bliss_key(gas, bonds={"method": "voronoi"})
    with pytest.raises(ValueError, match="Unknown raw"):
        fast_bliss_key(gas, bonds={"method": "raw", "cfg": {"plus": 0.1}})


def test_fast_bliss_key_rejects_self_images_like_graphatoms() -> None:
    from ase.build import bulk

    with pytest.raises(RuntimeError, match="self-loop"):
        fast_bliss_key(bulk("Cu"), 1)
    with pytest.raises(RuntimeError, match="self-loop"):
        _reference(bulk("Cu"), 1)
