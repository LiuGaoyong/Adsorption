"""Process B, steric tiers: a Lennard-Jones screen and its relaxation.

:class:`LennardJonesScreenFilter` evaluates the single-point Lennard-Jones
energy of the placed trial and keeps it only when the energy stays below the
registered ceiling: no optimizer runs, so it is the cheap steric screen.
:class:`LennardJonesEnergyFilter` is the same tier with the relaxation of
:class:`~adsorption.filters.relaxation.OptimizedEnergyFilter`. With
``e_cut=None`` the ceiling is the sum of the isolated substrate and adsorbate
Lennard-Jones energies. Both only remove: neither ranks candidates.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from arrayff.interfaces.ase import ArrayFFCalculator
from arrayff.models.pairwise.lj_kim import KIM_LJ_PARAMETERS
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

from adsorption.filters.relaxation import (
    EnergyFilter,
    OptimizedEnergyFilter,
    SinglePointResult,
    call_optimization,
)
from adsorption.filters.rigid import FixRigidBody
from adsorption.geometry.mic import PeriodicImageTree, lattice_shifts

__all__ = [
    "LennardJonesEnergyFilter",
    "LennardJonesScreenFilter",
    "RigidSubstrateLJ",
    "RigidSubstrateLJCalculator",
]

_SIGMA_TO_R0 = 2.0 ** (1.0 / 6.0)
_MAX_Z = max(KIM_LJ_PARAMETERS) + 1
_R0_TABLE = np.zeros(_MAX_Z, dtype=float)
_DEPTH_TABLE = np.zeros(_MAX_Z, dtype=float)
_CUT_TABLE = np.zeros(_MAX_Z, dtype=float)
for _z, (_cut, _eps, _sig) in KIM_LJ_PARAMETERS.items():
    _R0_TABLE[_z] = _SIGMA_TO_R0 * _sig
    _DEPTH_TABLE[_z] = _eps
    _CUT_TABLE[_z] = _cut

_LJ_BLOCK_LIMIT = 8


def _pair_parameters(
    z_i: np.ndarray, z_j: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return mixed ``(r0, depth, cutoff)`` for element arrays."""
    for table in (z_i, z_j):
        if table.size:
            maximum = int(table.max())
            if maximum >= _MAX_Z or int(table.min()) < 0:
                bad = maximum if maximum >= _MAX_Z else int(table.min())
                raise KeyError(f"No KIM Lennard-Jones parameters for Z={bad}")
            if np.any(_CUT_TABLE[table] <= 0.0):
                bad_z = int(table[_CUT_TABLE[table] <= 0.0][0])
                raise KeyError(
                    f"No KIM Lennard-Jones parameters for Z={bad_z}"
                )
    r0 = 0.5 * (_R0_TABLE[z_i] + _R0_TABLE[z_j])
    depth = np.sqrt(_DEPTH_TABLE[z_i] * _DEPTH_TABLE[z_j])
    cutoff = 0.5 * (_CUT_TABLE[z_i] + _CUT_TABLE[z_j])
    return r0, depth, cutoff


def _lj_pairs(
    r: np.ndarray,
    r0: np.ndarray,
    depth: np.ndarray,
    cutoff: np.ndarray,
    *,
    need_forces: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Return shifted OpenKIM LJ pair energies and optional ``dV/dr/r``."""
    inside = (r > 0.0) & (r < cutoff)
    r_safe = np.where(inside, r, cutoff)
    x = r0 / r_safe
    x2 = x * x
    x6 = x2 * x2 * x2
    x12 = x6 * x6
    xc = r0 / cutoff
    xc2 = xc * xc
    xc6 = xc2 * xc2 * xc2
    xc12 = xc6 * xc6
    values = depth * ((x12 - 2.0 * x6) - (xc12 - 2.0 * xc6))
    energy = np.where(inside, values, 0.0)
    if not need_forces:
        return energy, None, inside
    # dV/dr = 12 * depth * (x^6 - x^12) / r_safe; coefficient = dV/dr / r.
    coeff = np.where(
        inside,
        12.0 * depth * (x6 - x12) / (r_safe * r_safe),
        0.0,
    )
    return energy, coeff, inside


def _arrayff_lj_energy(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> float:
    """Return the exact OpenKIM LJ energy of a fragment via ArrayFF."""
    atoms = Atoms(
        numbers=np.asarray(numbers, dtype=int),
        positions=np.asarray(positions, dtype=float),
        cell=np.asarray(cell, dtype=float),
        pbc=np.asarray(pbc, dtype=bool),
    )
    atoms.calc = ArrayFFCalculator("lj")
    return float(atoms.get_potential_energy())


class _SubstrateLJBlock:
    """Cached substrate self-energy and image trees of one rigid substrate."""

    def __init__(
        self,
        numbers: np.ndarray,
        positions: np.ndarray,
        cell: np.ndarray,
        pbc: np.ndarray,
    ) -> None:
        self.numbers = np.asarray(numbers, dtype=np.int64)
        self.positions = np.asarray(positions, dtype=float)
        self.cell = np.asarray(cell, dtype=float)
        self.pbc = np.asarray(pbc, dtype=bool)
        self.ess = _arrayff_lj_energy(
            self.numbers, self.positions, self.cell, self.pbc
        )
        self.trees: dict[float, PeriodicImageTree] = {}
        self.shift_cache: dict[tuple[float, float], np.ndarray] = {}

    def tree(self, cutoff: float) -> PeriodicImageTree:
        """Return (and cache) an image tree over the substrate images."""
        tree = self.trees.get(cutoff)
        if tree is None:
            if len(self.trees) >= 4:
                self.trees.clear()
            tree = PeriodicImageTree(
                self.positions, self.cell, self.pbc, cutoff
            )
            self.trees[cutoff] = tree
        return tree

    def ads_shifts(self, max_cutoff: float, radius: float) -> np.ndarray:
        """Return (and cache) lattice shifts covering adsorbate pairs."""
        key = (float(max_cutoff), round(float(radius), 6))
        cached = self.shift_cache.get(key)
        if cached is None:
            if len(self.shift_cache) >= 8:
                self.shift_cache.clear()
            reach = max_cutoff + 2.0 * (key[1] + 1e-3)
            cached = lattice_shifts(self.cell, self.pbc, reach)
            self.shift_cache[key] = cached
        return cached


class RigidSubstrateLJ:
    """Fast OpenKIM Lennard-Jones evaluator for a rigid substrate.

    Splits the total energy into the cached substrate self-energy, the
    adsorbate self-energy (including periodic images) and the
    substrate-adsorbate cross energy, using one periodic image tree per
    substrate instead of rebuilding a full-system neighbour list on every
    step. Energies and adsorbate forces match :class:`ArrayFFCalculator`
    (``"lj"``); substrate forces are zero because the substrate is rigid.
    """

    def __init__(self) -> None:
        """Create an empty substrate cache."""
        self._blocks: dict[tuple[bytes, ...], _SubstrateLJBlock] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Drop cached trees before pickling."""
        return {}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore an empty cache after unpickling."""
        self._blocks = {}

    def _block(
        self,
        positions: np.ndarray,
        numbers: np.ndarray,
        cell: np.ndarray,
        pbc: np.ndarray,
        n_substrate: int,
    ) -> _SubstrateLJBlock:
        sub_pos = np.ascontiguousarray(
            positions[:n_substrate], dtype=np.float64
        )
        sub_num = np.ascontiguousarray(numbers[:n_substrate], dtype=np.int64)
        cell_arr = np.ascontiguousarray(cell, dtype=np.float64)
        pbc_arr = np.ascontiguousarray(pbc, dtype=bool)
        key = (
            sub_pos.tobytes(),
            sub_num.tobytes(),
            cell_arr.tobytes(),
            pbc_arr.tobytes(),
        )
        block = self._blocks.get(key)
        if block is None:
            if len(self._blocks) >= _LJ_BLOCK_LIMIT:
                self._blocks.clear()
            block = _SubstrateLJBlock(sub_num, sub_pos, cell_arr, pbc_arr)
            self._blocks[key] = block
        return block

    def energy_forces(
        self,
        atoms: Atoms,
        n_substrate: int,
        *,
        need_forces: bool = False,
    ) -> tuple[float, np.ndarray | None]:
        """Return total energy and optionally forces with zeros on substrate.

        Args:
            atoms: Full structure, substrate atoms first.
            n_substrate: Number of leading substrate atoms.
            need_forces: Whether to compute forces on the adsorbate atoms.

        Returns:
            tuple[float, np.ndarray | None]: Energy in eV and, if requested,
            forces of shape ``(len(atoms), 3)`` in eV/Angstrom.
        """
        n_substrate = int(n_substrate)
        positions = np.asarray(atoms.positions, dtype=float)
        numbers = np.asarray(atoms.numbers, dtype=np.int64)
        cell = np.asarray(atoms.cell.array, dtype=float)
        pbc = np.asarray(atoms.pbc, dtype=bool)
        block = self._block(positions, numbers, cell, pbc, n_substrate)
        ads_pos = positions[n_substrate:]
        ads_num = numbers[n_substrate:]
        m = len(ads_pos)
        if m == 0:
            forces = np.zeros_like(positions) if need_forces else None
            return float(block.ess), forces

        z_sub_u = np.unique(block.numbers)
        z_ads_u = np.unique(ads_num)
        # Validate parameter presence even for empty substrates.
        _pair_parameters(z_sub_u, z_ads_u)
        cross_cutoff = 0.5 * (
            float(_CUT_TABLE[z_sub_u].max())
            + float(_CUT_TABLE[z_ads_u].max())
        )
        tree = block.tree(cross_cutoff)
        if need_forces:
            owner, ads_idx, distance, delta = tree.query_raw(
                ads_pos, return_vectors=True
            )
        else:
            owner, ads_idx, distance = tree.query_raw(ads_pos)
            delta = None
        forces = np.zeros_like(positions) if need_forces else None
        energy_cross = 0.0
        if len(owner):
            z_sub_hit = block.numbers[owner]
            z_ads_hit = ads_num[ads_idx]
            r0, depth, cutoff = _pair_parameters(z_sub_hit, z_ads_hit)
            e_cross, coeff, _ = _lj_pairs(
                distance, r0, depth, cutoff, need_forces=need_forces
            )
            energy_cross = float(e_cross.sum())
            if need_forces and forces is not None:
                assert coeff is not None and delta is not None
                # Force on adsorbate j = -coeff * (x_j - y_sub).
                contrib = -coeff[:, None] * delta
                np.add.at(forces[n_substrate:], ads_idx, contrib)

        wrapped_ads = tree.wrap(ads_pos)
        center = wrapped_ads.mean(axis=0)
        radius = float(np.linalg.norm(wrapped_ads - center, axis=1).max())
        max_ads_cut = float(_CUT_TABLE[z_ads_u].max())
        max_shift = max_ads_cut + 2.0 * radius + 1e-9
        all_shifts = block.ads_shifts(max_ads_cut, radius)
        shifts = all_shifts[
            np.linalg.norm(all_shifts, axis=1) <= max_shift
        ]
        delta_aa = (
            wrapped_ads[None, None, :, :]
            - wrapped_ads[None, :, None, :]
            + shifts[:, None, None, :]
        )
        r_aa = np.linalg.norm(delta_aa, axis=-1)
        zi = ads_num[None, :, None]
        zj = ads_num[None, None, :]
        r0_aa, depth_aa, cutoff_aa = _pair_parameters(zi, zj)
        e_aa_arr, coeff_aa, _ = _lj_pairs(
            r_aa, r0_aa, depth_aa, cutoff_aa, need_forces=need_forces
        )
        energy_aa = 0.5 * float(e_aa_arr.sum())
        if need_forces and forces is not None:
            assert coeff_aa is not None
            forces[n_substrate:] += np.einsum(
                "sij,sijk->ik", coeff_aa, delta_aa
            )
        total_energy = float(block.ess) + energy_aa + energy_cross
        return total_energy, forces


class RigidSubstrateLJCalculator(Calculator):
    """ASE calculator backed by :class:`RigidSubstrateLJ`."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        evaluator: RigidSubstrateLJ,
        n_substrate: int,
    ) -> None:
        """Store the shared evaluator and the substrate size."""
        super().__init__()
        self._evaluator = evaluator
        self._n_substrate = int(n_substrate)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: tuple[str, ...] = ("energy",),
        system_changes: list[str] | None = None,
    ) -> None:
        """Evaluate energy and/or forces for the current structure."""
        if atoms is not None:
            self.atoms = atoms
        super().calculate(atoms, properties, system_changes)
        need_forces = "forces" in properties
        energy, forces = self._evaluator.energy_forces(
            self.atoms, self._n_substrate, need_forces=need_forces
        )
        self.results = {"energy": float(energy)}
        if need_forces and forces is not None:
            self.results["forces"] = forces


class LennardJonesScreenFilter(EnergyFilter):
    """Reject configurations with a single-point Lennard-Jones energy.

    The filter is the energetic screen of
    :mod:`~adsorption.filters.relaxation` with a Lennard-Jones calculator and
    no optimizer: it evaluates the placed trial as it is, which makes it a
    cheap stage before a relaxation tier. With ``e_cut=None`` the ceiling is
    the sum of the isolated substrate and adsorbate single-point energies.
    """

    def __init__(
        self,
        e_cut: float | None = None,
        *,
        reject_on_unconverged: bool = True,
        e_bind_cut: float = 0.0,
        **kwargs,
    ) -> None:
        """Store the evaluator and the acceptance policy.

        Args:
            e_cut: Energy ceiling in eV, or ``None`` to use the sum of the
                isolated substrate and adsorbate single-point energies.
            reject_on_unconverged: Whether to reject trials whose evaluation
                reports ``converged=False``.
            e_bind_cut: Binding-energy offset of the ``e_cut=None`` ceiling.
            **kwargs: unused arguments.
        """
        super().__init__(
            e_cut,
            ArrayFFCalculator("lj"),
            reject_on_unconverged=reject_on_unconverged,
            e_bind_cut=e_bind_cut,
            **kwargs,
        )
        self._lj = RigidSubstrateLJ()

    def _evaluate_atoms(self, trial: Any) -> Any:
        """Return the single-point LJ energy using the rigid substrate."""
        atoms = trial.atoms.copy()
        atoms.calc = None
        energy = self._lj.energy_forces(
            atoms, trial.natoms_substrate, need_forces=False
        )[0]
        atoms.calc = SinglePointCalculator(atoms, energy=float(energy))
        return SinglePointResult(atoms=atoms)

    def signature(self) -> Mapping[str, Any]:
        """Return the parameters that identify this filter.

        Returns:
            Mapping[str, Any]: A JSON-serialisable description.
        """
        res = dict(super().signature())
        res["kind"] = "lennard_jones_screen"
        res["calculator"] = "Lennard-Jones Potential by OpenKIM Parameters"
        return res


class LennardJonesEnergyFilter(OptimizedEnergyFilter):
    """Reject adsorption configurations with a relaxed Lennard-Jones energy.

    The filter is the energetic tier of :mod:`~adsorption.filters.relaxation`
    with a Lennard-Jones calculator and the same fixed-budget relaxation
    protocol; the ceiling applies to the relaxed energy.
    """

    def __init__(
        self,
        e_cut: float | None,
        *,
        fmax: float = 0.01,
        max_steps: int = 100,
        method: str = "LBFGS",
        fix_substrate: bool = True,
        fix_adsorbate_bonds: bool = True,
        reject_on_unconverged: bool = True,
        **kwargs,
    ) -> None:
        """Store the evaluator and the acceptance policy.

        Args:
            e_cut: Energy ceiling in eV, or ``None`` to use the sum of the
                isolated substrate and adsorbate single-point energies.
            fmax: Force tolerance in eV/A.
            max_steps: Maximum number of steps.
            method: Optimization method.
            fix_substrate: Whether to fix the substrate atoms.
                Only effective if ``fix_adsorbate_bonds`` is ``False``.
            fix_adsorbate_bonds: Whether to fix the adsorbate bonds.
            reject_on_unconverged: Whether to reject trials on unconverged
                optimizations.
            **kwargs: unused arguments.
        """
        super().__init__(
            e_cut=e_cut,
            calculator=ArrayFFCalculator("lj"),
            fmax=fmax,
            max_steps=max_steps,
            method=method,
            fix_substrate=fix_substrate,
            fix_adsorbate_bonds=fix_adsorbate_bonds,
            reject_on_unconverged=reject_on_unconverged,
            **kwargs,
        )
        self._lj = RigidSubstrateLJ()

    def _evaluate_atoms(self, trial: Any) -> Any:
        """Relax with the fast rigid-substrate LJ calculator."""
        if not self.fix_substrate or trial.natoms_substrate <= 0:
            return super()._evaluate_atoms(trial)
        atoms = self._starting_structure(trial)
        n_substrate = trial.natoms_substrate
        atoms.constraints = [
            FixAtoms(indices=list(range(n_substrate)))
        ]
        if self.fix_adsorbate_bonds and trial.natoms_adsorbate > 1:
            body = np.arange(n_substrate, len(atoms))
            atoms.constraints = [
                *atoms.constraints,
                FixRigidBody(body, atoms.positions[n_substrate:]),
            ]
        calculator = RigidSubstrateLJCalculator(self._lj, n_substrate)
        return call_optimization(
            atoms=atoms,
            calc=calculator,
            fmax=self.fmax,
            max_steps=self.max_steps,
            method=self.method,
        )

    def signature(self) -> Mapping[str, Any]:
        """Return the parameters that identify this filter.

        Returns:
            Mapping[str, Any]: A JSON-serialisable description.
        """
        res = dict({k: v for k, v in super().signature().items()})
        res["calculator"] = "Lennard-Jones Potential by OpenKIM Parameters"
        return res
