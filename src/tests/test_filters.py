"""Contract tests of the energetic filters and their constraints."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, molecule
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from adsorption.base import Trial
from adsorption.filters.rigid import FixRigidBody
from adsorption.filters import (
    EnergyFilter,
    LennardJonesEnergyFilter,
    OptimizedEnergyFilter,
)


def make_trial() -> Trial:
    """Return a trial of a Cu(111) slab with a CO adsorbate above it."""
    slab = fcc111("Cu", (2, 2, 2), vacuum=8.0, orthogonal=True)
    adsorbate = molecule("CO")
    adsorbate.positions += slab.positions.max(axis=0) + 2.0
    atoms = slab.copy()
    atoms.extend(adsorbate)
    return Trial(
        atoms,
        index=1,
        n_total=1,
        meta={"n_substrate": len(slab)},
    )


@pytest.mark.parametrize(
    ("fix_substrate", "fix_bonds", "substrate", "bonds"),
    [
        (True, True, True, True),
        (True, False, True, False),
        (False, False, False, False),
        (False, True, True, True),
    ],
)
def test_fix_flags_are_normalised(
    fix_substrate: bool,
    fix_bonds: bool,
    substrate: bool,
    bonds: bool,
) -> None:
    """Fixing the adsorbate bonds implies fixing the substrate."""
    filt = OptimizedEnergyFilter(
        e_cut=0.0,
        calculator=EMT(),
        fix_substrate=fix_substrate,
        fix_adsorbate_bonds=fix_bonds,
    )
    assert filt.fix_substrate is substrate
    assert filt.fix_adsorbate_bonds is bonds


@pytest.mark.parametrize("e_cut", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_ceiling_is_rejected(e_cut: float) -> None:
    """A non-finite energy ceiling is a construction error."""
    with pytest.raises(ValueError):
        OptimizedEnergyFilter(e_cut=e_cut, calculator=EMT())


def test_none_ceiling_uses_isolated_fragment_energies() -> None:
    """``e_cut=None`` compares against the isolated fragment sum."""
    trial = make_trial()
    n_substrate = trial.natoms_substrate
    substrate = Atoms(
        numbers=trial.atoms.numbers[:n_substrate],
        positions=trial.atoms.positions[:n_substrate],
        cell=trial.atoms.cell,
        pbc=trial.atoms.pbc,
    )
    adsorbate = Atoms(
        numbers=trial.atoms.numbers[n_substrate:],
        positions=trial.atoms.positions[n_substrate:],
    )
    substrate.calc = EMT()
    e_substrate = substrate.get_potential_energy()
    adsorbate.calc = EMT()
    e_adsorbate = adsorbate.get_potential_energy()
    cutoff = e_substrate + e_adsorbate

    filt = OptimizedEnergyFilter(
        e_cut=None,
        calculator=EMT(),
        fmax=0.5,
        max_steps=3,
        reject_on_unconverged=False,
    )
    filt.prepare(trial)
    assert len(filt._adsorbate_cache) == 1
    assert filt._ceiling(trial) == pytest.approx(cutoff)
    verdict = filt.evaluate(trial)
    assert filt.e_cut is None
    assert filt.signature()["e_cut"] is None
    assert verdict.value is not None
    if verdict.reason == "e_cut":
        assert verdict.value > cutoff
    else:
        assert verdict.value <= cutoff


def test_adsorbate_reference_follows_the_structure() -> None:
    """A reused filter must not return the reference of another adsorbate."""
    slab = fcc111("Cu", (2, 2, 2), vacuum=8.0, orthogonal=True)

    def trial_of(name: str, turn: float = 0.0) -> Trial:
        adsorbate = molecule(name)
        adsorbate.rotate(turn, "x")
        adsorbate.positions += slab.positions.max(axis=0) + 3.0
        atoms = slab.copy()
        atoms.extend(adsorbate)
        return Trial(atoms, index=1, n_total=1, meta={"n_substrate": len(slab)})

    def fresh(trial: Trial) -> float:
        return EnergyFilter(None, EMT())._adsorbate_energy(trial)

    reused = EnergyFilter(None, EMT())
    first = reused._adsorbate_energy(trial_of("CO"))
    second = reused._adsorbate_energy(trial_of("H2O"))
    assert first == pytest.approx(fresh(trial_of("CO")))
    assert second == pytest.approx(fresh(trial_of("H2O")))
    assert first != pytest.approx(second)
    # A rigid motion of the same conformer reuses its cache entry.
    assert reused._adsorbate_energy(trial_of("CO", 37.0)) == first
    assert len(reused._adsorbate_cache) == 2


def test_evaluate_accepts_below_the_ceiling() -> None:
    """A relaxed trial under the ceiling is accepted and not mutated."""
    filt = OptimizedEnergyFilter(
        e_cut=1e6,
        calculator=EMT(),
        fmax=0.5,
        max_steps=3,
    )
    trial = make_trial()
    before = trial.atoms.positions.copy()
    verdict = filt.evaluate(trial)
    assert verdict.accepted is True
    assert verdict.reason == "ok"
    assert verdict.value is not None and np.isfinite(verdict.value)
    assert verdict.value <= filt.e_cut
    assert hasattr(verdict.detail, "converged")
    assert np.allclose(trial.atoms.positions, before)


def test_evaluate_rejects_above_the_ceiling() -> None:
    """A relaxed energy above the ceiling is rejected with its value."""
    filt = OptimizedEnergyFilter(
        e_cut=-1e9,
        calculator=EMT(),
        fmax=0.5,
        max_steps=3,
    )
    verdict = filt.evaluate(make_trial())
    assert verdict.accepted is False
    assert verdict.reason == "e_cut"
    assert verdict.value is not None
    assert verdict.value > filt.e_cut


@pytest.mark.parametrize(
    ("reject", "accepted", "reason"),
    [(True, False, "unconverged"), (False, True, "ok")],
)
def test_unconverged_policy(
    reject: bool,
    accepted: bool,
    reason: str,
) -> None:
    """The convergence policy decides the verdict at ``fmax = 0``."""
    filt = OptimizedEnergyFilter(
        e_cut=1e6,
        calculator=EMT(),
        fmax=0.0,
        max_steps=2,
        reject_on_unconverged=reject,
    )
    verdict = filt.evaluate(make_trial())
    assert verdict.accepted is accepted
    assert verdict.reason == reason


def test_adsorbate_bonds_use_the_adsorbate_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Constraints cover the substrate and the adsorbate, nothing else."""
    trial = make_trial()
    captured: dict[str, object] = {}

    def fake_call_optimization(
        atoms: object,
        calc: object,
        *,
        method: str = "LBFGS",
        max_steps: int = 100,
        fmax: float = 0.01,
    ) -> SimpleNamespace:
        captured["atoms"] = atoms
        latest = atoms.copy()  # type: ignore[attr-defined]
        latest.calc = calc
        return SimpleNamespace(latest=latest, converged=True)

    monkeypatch.setattr(
        "adsorption.filters.relaxation.call_optimization",
        fake_call_optimization,
    )
    filt = OptimizedEnergyFilter(e_cut=1e6, calculator=EMT())
    verdict = filt.evaluate(trial)
    assert verdict.accepted is True

    atoms = captured["atoms"]
    fixed = [
        item
        for item in atoms.constraints  # type: ignore[attr-defined]
        if isinstance(item, FixAtoms)
    ]
    rigid = [
        item
        for item in atoms.constraints  # type: ignore[attr-defined]
        if isinstance(item, FixRigidBody)
    ]
    assert len(fixed) == 1
    assert len(rigid) == 1
    assert list(fixed[0].index) == list(range(trial.natoms_substrate))
    # The rigid body is the whole adsorbate, with the shape it was placed in.
    assert list(rigid[0].index) == list(
        range(trial.natoms_substrate, len(trial.atoms))
    )
    placed = trial.atoms.positions[trial.natoms_substrate :]
    assert np.allclose(rigid[0].reference, placed - placed.mean(axis=0))


def test_single_atom_adsorbate_has_no_bonds() -> None:
    """A single-atom adsorbate carries an empty intramolecular bond set."""
    slab = fcc111("Cu", (2, 2, 2), vacuum=8.0, orthogonal=True)
    oxygen = Atoms("O", positions=[slab.positions.max(axis=0) + 2.0])
    atoms = slab.copy()
    atoms.extend(oxygen)
    trial = Trial(
        atoms,
        index=1,
        n_total=1,
        meta={"n_substrate": len(slab)},
    )
    assert trial.natoms_adsorbate == 1
    filt = OptimizedEnergyFilter(
        e_cut=1e6,
        calculator=EMT(),
        fmax=0.5,
        max_steps=2,
        reject_on_unconverged=False,
    )
    verdict = filt.evaluate(trial)
    assert verdict.accepted is True
    assert verdict.value is not None and np.isfinite(verdict.value)


def test_signature_records_the_parameters() -> None:
    """The signature is a JSON-serialisable description of the filter."""
    filt = OptimizedEnergyFilter(
        e_cut=1.25,
        calculator=EMT(),
        fmax=0.2,
        max_steps=7,
        method="FIRE",
        fix_substrate=True,
        fix_adsorbate_bonds=False,
        reject_on_unconverged=False,
    )
    signature = filt.signature()
    assert signature["kind"] == "optimized_energy"
    assert signature["e_cut"] == 1.25
    assert signature["fmax"] == 0.2
    assert signature["max_steps"] == 7
    assert signature["method"] == "FIRE"
    assert signature["fix_substrate"] is True
    assert signature["fix_adsorbate_bonds"] is False
    assert signature["reject_on_unconverged"] is False
    assert isinstance(signature["calculator"], dict)


def test_lennard_jones_filter_instantiates_and_signs() -> None:
    """The Lennard-Jones tier constructs (no ``AttributeError``) and signs."""
    filt = LennardJonesEnergyFilter(e_cut=10.0)
    assert isinstance(filt, OptimizedEnergyFilter)
    assert filt.e_cut == 10.0
    assert filt.fix_substrate is True
    assert filt.fix_adsorbate_bonds is True
    signature = filt.signature()
    assert signature["kind"] == "optimized_energy"
    assert signature["e_cut"] == 10.0
    assert signature["reject_on_unconverged"] is True
    assert signature["calculator"] == (
        "Lennard-Jones Potential by OpenKIM Parameters"
    )


def test_energy_filter_does_not_move_the_trial() -> None:
    """The single-point tier only evaluates the energy, never relaxes."""
    filt = EnergyFilter(e_cut=1e6, calculator=EMT())
    trial = make_trial()
    before = trial.atoms.positions.copy()
    verdict = filt.evaluate(trial)
    assert verdict.accepted is True
    assert verdict.reason == "ok"
    assert verdict.value is not None and np.isfinite(verdict.value)
    assert verdict.value <= 1e6
    assert getattr(verdict.detail, "converged") is True
    assert np.allclose(trial.atoms.positions, before)
    assert filt.signature()["kind"] == "energy"


def test_energy_filter_rejects_above_the_ceiling() -> None:
    """The single-point tier keeps the rejection contract."""
    filt = EnergyFilter(e_cut=-1e9, calculator=EMT())
    verdict = filt.evaluate(make_trial())
    assert verdict.accepted is False
    assert verdict.reason == "e_cut"
    assert verdict.value is not None and verdict.value > filt.e_cut


def test_optimized_energy_filter_inherits_the_energy_filter() -> None:
    """The relaxation tier is the single-point tier plus an optimizer."""
    assert issubclass(OptimizedEnergyFilter, EnergyFilter)
    assert not issubclass(EnergyFilter, OptimizedEnergyFilter)
    relaxed = OptimizedEnergyFilter(e_cut=1e6, calculator=EMT(), max_steps=2)
    assert relaxed.signature()["kind"] == "optimized_energy"
    assert relaxed.signature()["max_steps"] == 2
    plain = EnergyFilter(e_cut=1e6, calculator=EMT())
    assert plain.signature()["kind"] == "energy"


def test_binding_cut_offsets_the_isolated_reference() -> None:
    """``e_bind_cut`` shifts the ``e_cut=None`` ceiling by a fixed energy."""
    trial = make_trial()
    loose = EnergyFilter(e_cut=None, calculator=EMT(), e_bind_cut=1e6)
    tight = EnergyFilter(e_cut=None, calculator=EMT(), e_bind_cut=-1e6)
    assert loose.evaluate(trial).accepted is True
    verdict = tight.evaluate(trial)
    assert verdict.accepted is False
    assert verdict.reason == "e_cut"
    assert tight.signature()["e_bind_cut"] == -1e6


def test_prepare_applies_the_binding_cut_to_the_cached_ceiling() -> None:
    """The prepared ceiling is the isolated reference plus the offset."""
    trial = make_trial()
    filt = EnergyFilter(e_cut=None, calculator=EMT(), e_bind_cut=-0.25)
    filt.prepare(trial)
    reference = filt._reference_cutoff(trial)
    assert filt._ceiling(trial) == pytest.approx(reference - 0.25)


def test_record_key_writes_the_key_of_an_accepted_trial() -> None:
    """The filter stores the canonical key and its cutoff in the metadata."""
    filt = EnergyFilter(
        e_cut=1e6, calculator=EMT(), record_key=True, key_cutoff=4.0
    )
    trial = make_trial()
    assert filt.evaluate(trial).accepted is True
    assert trial.meta["canonical_key"] == trial.get_canonical_key(cutoff=4.0)
    assert trial.meta["canonical_key_cutoff"] == 4.0


def test_record_key_is_off_by_default() -> None:
    """Without the flag the metadata is left untouched."""
    filt = EnergyFilter(e_cut=1e6, calculator=EMT())
    trial = make_trial()
    filt.evaluate(trial)
    assert "canonical_key" not in trial.meta


def test_record_key_skips_a_rejected_trial() -> None:
    """A rejected trial never pays for the key."""
    filt = EnergyFilter(e_cut=-1e9, calculator=EMT(), record_key=True)
    trial = make_trial()
    assert filt.evaluate(trial).accepted is False
    assert "canonical_key" not in trial.meta


def test_record_key_rejects_an_invalid_cutoff() -> None:
    """A non-positive key cutoff is a construction error."""
    with pytest.raises(ValueError):
        EnergyFilter(e_cut=1e6, calculator=EMT(), key_cutoff=0.0)


def test_rigid_substrate_lj_matches_arrayff() -> None:
    """The fast rigid-substrate LJ matches ArrayFF energies and forces."""
    from arrayff.interfaces.ase import ArrayFFCalculator
    from ase.build import fcc111, molecule

    from adsorption.filters.lennardjones import RigidSubstrateLJ

    slab = fcc111("Cu", (3, 4, 2), vacuum=6.0, orthogonal=True)
    ads = molecule("CO")
    ads.rotate(35, [1, 2, 3])
    ads.translate(slab.positions[-1] + [0.0, 0.0, 2.3] - ads.positions[0])
    full = slab.copy()
    full.extend(ads)
    evaluator = RigidSubstrateLJ()
    energy, forces = evaluator.energy_forces(
        full, len(slab), need_forces=True
    )
    assert forces is not None
    reference = full.copy()
    reference.calc = ArrayFFCalculator("lj")
    assert energy == pytest.approx(
        float(reference.get_potential_energy()), abs=1e-8
    )
    reference_forces = reference.get_forces()
    np.testing.assert_allclose(
        forces[len(slab) :], reference_forces[len(slab) :], atol=1e-8
    )


def test_rigid_substrate_lj_empty_substrate() -> None:
    """RigidSubstrateLJ handles n_substrate == 0 without failing."""
    from arrayff.interfaces.ase import ArrayFFCalculator
    from ase.build import molecule

    from adsorption.filters.lennardjones import RigidSubstrateLJ

    ads = molecule("CH3CH2OH")
    ads.pbc = False
    ref_atoms = ads.copy()
    ref_atoms.calc = ArrayFFCalculator("lj")
    ref_energy = float(ref_atoms.get_potential_energy())
    ref_forces = ref_atoms.get_forces()

    evaluator = RigidSubstrateLJ()
    energy, forces = evaluator.energy_forces(ads, 0, need_forces=True)
    assert forces is not None
    assert np.isclose(energy, ref_energy, atol=1e-10)
    assert np.allclose(forces, ref_forces, atol=1e-8)


def test_adsorbate_only_lj_prerelax_matches_full_slab() -> None:
    """Adsorbate-only BFGS matches full-slab FixAtoms BFGS trajectory."""
    from ase.build import add_adsorbate, fcc111, molecule
    from ase.constraints import FixAtoms
    from ase.optimize import BFGS

    from adsorption.filters.lennardjones import (
        RigidSubstrateLJ,
        RigidSubstrateLJCalculator,
    )
    from adsorption.filters.rigid import FixRigidBody
    from adsorption.relax.relax import RelaxSettings, lj_prerelax

    slab = fcc111("Cu", (3, 3, 2), vacuum=8.0)
    ads = molecule("H2O")
    add_adsorbate(slab, ads, 2.2, "ontop")
    n_sub = len(slab) - len(ads)

    full = slab.copy()
    full.constraints = [
        FixAtoms(indices=np.arange(n_sub)),
        FixRigidBody(np.arange(n_sub, len(full)), full.positions[n_sub:]),
    ]
    full.calc = RigidSubstrateLJCalculator(RigidSubstrateLJ(), n_sub)
    opt = BFGS(full, logfile=None)
    opt.run(fmax=0.05, steps=40)
    ref_energy = float(full.get_potential_energy())

    fast = slab.copy()
    rec = lj_prerelax(
        fast, n_sub, RelaxSettings(lj_fmax=0.05, lj_max_steps=40)
    )
    assert rec["lj_steps"] == opt.nsteps
    assert np.isclose(rec["lj_energy"], ref_energy, atol=1e-6)
    assert np.allclose(fast.positions, full.positions, atol=1e-5)

