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

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from arrayff.interfaces.ase import ArrayFFCalculator
from arrayff.models.pairwise.lj import KIM_LJ_PARAMETERS
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms

from adsorption.filters.relaxation import (
    EnergyFilter,
    OptimizedEnergyFilter,
    SinglePointResult,
    call_optimization,
)
from adsorption.filters.rigid import FixRigidBody
from adsorption.geometry.mic import (
    PeriodicImageTree,
    is_periodic,
    lattice_shifts,
    unwrap_mst,
    wrap_positions_periodic,
)

__all__ = [
    "LennardJonesEnergyFilter",
    "LennardJonesScreenFilter",
    "RigidSubstrateAdsorbateCalculator",
    "RigidSubstrateLJ",
    "RigidSubstrateLJCalculator",
]

_SIGMA_TO_R0 = 2.0 ** (1.0 / 6.0)
_MAX_Z = max(KIM_LJ_PARAMETERS) + 1
_R0_TABLE = np.zeros(_MAX_Z, dtype=float)
_DEPTH_TABLE = np.zeros(_MAX_Z, dtype=float)
_CUT_TABLE = np.zeros(_MAX_Z, dtype=float)
_VALID_Z = np.zeros(_MAX_Z, dtype=bool)
for _z, (_cut, _eps, _sig) in KIM_LJ_PARAMETERS.items():
    _R0_TABLE[_z] = _SIGMA_TO_R0 * _sig
    _DEPTH_TABLE[_z] = _eps
    _CUT_TABLE[_z] = _cut
    _VALID_Z[_z] = _cut > 0.0

_R0_MAT = 0.5 * (_R0_TABLE[:, None] + _R0_TABLE[None, :])
_DEPTH_MAT = np.sqrt(_DEPTH_TABLE[:, None] * _DEPTH_TABLE[None, :])
_CUT_MAT = 0.5 * (_CUT_TABLE[:, None] + _CUT_TABLE[None, :])
_VALID_MAT = _VALID_Z[:, None] & _VALID_Z[None, :]
_SHIFT_MAT = np.zeros((_MAX_Z, _MAX_Z), dtype=float)
with np.errstate(divide="ignore", invalid="ignore"):
    _xc = np.where(_VALID_MAT, _R0_MAT / _CUT_MAT, 0.0)
    _xc2 = _xc * _xc
    _xc6 = _xc2 * _xc2 * _xc2
    _SHIFT_MAT = np.where(_VALID_MAT, _xc6 * _xc6 - 2.0 * _xc6, 0.0)

_LJ_BLOCK_LIMIT = 8
_ESS_CACHE_LIMIT = 32


def _validate_numbers(numbers: np.ndarray) -> None:
    """Raise ``KeyError`` if any atomic number lacks KIM LJ parameters."""
    if numbers.size == 0:
        return
    maximum = int(numbers.max())
    minimum = int(numbers.min())
    if maximum >= _MAX_Z or minimum < 0:
        bad = maximum if maximum >= _MAX_Z else minimum
        raise KeyError(f"No KIM Lennard-Jones parameters for Z={bad}")
    if not bool(_VALID_Z[numbers].all()):
        bad_z = int(numbers[~_VALID_Z[numbers]][0])
        raise KeyError(f"No KIM Lennard-Jones parameters for Z={bad_z}")


def _lj_inside(
    r: np.ndarray,
    z_i: np.ndarray,
    z_j: np.ndarray,
    *,
    need_forces: bool,
) -> tuple[float, np.ndarray | None, np.ndarray]:
    """Evaluate shifted OpenKIM LJ energy and ``dV/dr/r`` on ``r < cutoff``."""
    cutoff = _CUT_MAT[z_i, z_j]
    if np.any(r <= 1e-12):
        empty = np.zeros(r.shape, dtype=bool)
        empty_f = np.empty(0, dtype=float) if need_forces else None
        return float("inf"), empty_f, empty
    inside = r < cutoff
    if not np.any(inside):
        return 0.0, None, inside
    r_in = r[inside]
    r0_in = _R0_MAT[z_i[inside], z_j[inside]]
    depth_in = _DEPTH_MAT[z_i[inside], z_j[inside]]
    shift_in = _SHIFT_MAT[z_i[inside], z_j[inside]]
    x = r0_in / r_in
    x2 = x * x
    x6 = x2 * x2 * x2
    x12 = x6 * x6
    energy = float(np.sum(depth_in * ((x12 - 2.0 * x6) - shift_in)))
    if not need_forces:
        return energy, None, inside
    coeff = 12.0 * depth_in * (x6 - x12) / (r_in * r_in)
    return energy, coeff, inside


def _arrayff_lj_energy(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> float:
    """Return the exact OpenKIM LJ energy of a fragment via ArrayFF."""
    if len(numbers) == 0:
        return 0.0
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
        *,
        ess: float | None = None,
    ) -> None:
        self.numbers = np.asarray(numbers, dtype=np.int64)
        self.positions = np.asarray(positions, dtype=float)
        self.cell = np.asarray(cell, dtype=float)
        self.pbc = np.asarray(pbc, dtype=bool)
        _validate_numbers(self.numbers)
        self.n = int(len(self.numbers))
        self.max_cut = (
            float(_CUT_TABLE[self.numbers].max()) if self.n > 0 else 0.0
        )
        self.periodic = is_periodic(self.cell, self.pbc)
        if self.periodic:
            self.inverse: np.ndarray | None = np.linalg.inv(self.cell)
            self.axes = self.pbc & self.cell.any(1)
        else:
            self.inverse = None
            self.axes = np.zeros(3, dtype=bool)
        self.ess = (
            float(ess)
            if ess is not None
            else _arrayff_lj_energy(
                self.numbers, self.positions, self.cell, self.pbc
            )
        )
        self.trees: dict[float, PeriodicImageTree] = {}
        self.shift_cache: dict[tuple[float, float], np.ndarray] = {}

    def wrap(self, positions: np.ndarray) -> np.ndarray:
        """Wrap positions into the cell along the periodic axes."""
        points = np.asarray(positions, dtype=float)
        if not self.periodic:
            return points
        assert self.inverse is not None
        return wrap_positions_periodic(
            points, self.cell, self.inverse, self.axes
        )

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
            cached = lattice_shifts(
                self.cell, self.pbc, reach, inverse=self.inverse
            )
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
        """Create empty substrate block and self-energy caches."""
        self._blocks: dict[tuple[bytes, ...], _SubstrateLJBlock] = {}
        self._ess_cache: dict[tuple[bytes, ...], float] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Drop KD-trees before pickling while keeping tiny scalar ``ess``."""
        return {"_ess_cache": dict(self._ess_cache)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the scalar ``ess`` cache and reset trees after unpickling."""
        self._blocks = {}
        self._ess_cache = dict(state.get("_ess_cache", {}))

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
            ess = self._ess_cache.get(key)
            block = _SubstrateLJBlock(
                sub_num, sub_pos, cell_arr, pbc_arr, ess=ess
            )
            if ess is None:
                if len(self._ess_cache) >= _ESS_CACHE_LIMIT:
                    self._ess_cache.clear()
                self._ess_cache[key] = block.ess
            self._blocks[key] = block
        return block

    def block_for(self, atoms: Atoms, n_substrate: int) -> _SubstrateLJBlock:
        """Resolve and cache the rigid substrate block of ``atoms``."""
        return self._block(
            np.asarray(atoms.positions, dtype=float),
            np.asarray(atoms.numbers, dtype=np.int64),
            np.asarray(atoms.cell.array, dtype=float),
            np.asarray(atoms.pbc, dtype=bool),
            int(n_substrate),
        )

    def energy_forces_adsorbate(
        self,
        block: _SubstrateLJBlock,
        ads_pos: np.ndarray,
        ads_num: np.ndarray,
        *,
        need_forces: bool = False,
    ) -> tuple[float, np.ndarray | None]:
        """Evaluate total LJ energy and adsorbate-only forces against ``block``.

        Args:
            block: Pre-resolved rigid substrate block.
            ads_pos: Adsorbate Cartesian positions, shape ``(m, 3)``.
            ads_num: Adsorbate atomic numbers, shape ``(m,)``.
            need_forces: Whether to return forces of shape ``(m, 3)``.

        Returns:
            tuple[float, np.ndarray | None]: Total energy in eV and optional
            adsorbate forces in eV/Angstrom.
        """
        ads_pos = np.asarray(ads_pos, dtype=float)
        ads_num = np.asarray(ads_num, dtype=np.int64)
        m = len(ads_pos)
        if m == 0:
            forces = np.zeros((0, 3), dtype=float) if need_forces else None
            return float(block.ess), forces

        _validate_numbers(ads_num)
        max_ads_cut = float(_CUT_TABLE[ads_num].max())
        wrapped_ads = block.wrap(ads_pos)
        forces_ads = np.zeros((m, 3), dtype=float) if need_forces else None

        energy_cross = 0.0
        if block.n > 0:
            cross_cutoff = 0.5 * (block.max_cut + max_ads_cut)
            tree = block.tree(cross_cutoff)
            if need_forces:
                owner, ads_idx, distance, delta = tree.query_raw(
                    wrapped_ads, return_vectors=True, wrapped=True
                )
            else:
                owner, ads_idx, distance = tree.query_raw(
                    wrapped_ads, wrapped=True
                )
                delta = None
            if len(owner):
                z_sub_hit = block.numbers[owner]
                z_ads_hit = ads_num[ads_idx]
                energy_cross, coeff_in, inside = _lj_inside(
                    distance, z_sub_hit, z_ads_hit, need_forces=need_forces
                )
                if (
                    need_forces
                    and forces_ads is not None
                    and coeff_in is not None
                ):
                    assert delta is not None
                    contrib = -coeff_in[:, None] * delta[inside]
                    np.add.at(forces_ads, ads_idx[inside], contrib)

        energy_aa = 0.0
        if m > 1 or block.periodic:
            center = wrapped_ads.mean(axis=0)
            radius = float(
                np.linalg.norm(wrapped_ads - center, axis=1).max()
            )
            max_shift = max_ads_cut + 2.0 * radius + 1e-9
            all_shifts = block.ads_shifts(max_ads_cut, radius)
            shifts = all_shifts[
                np.linalg.norm(all_shifts, axis=1) <= max_shift
            ]
            if len(shifts) == 1 and np.all(shifts[0] == 0.0):
                if m > 1:
                    iu, ju = np.triu_indices(m, k=1)
                    delta_u = wrapped_ads[ju] - wrapped_ads[iu]
                    r_u = np.linalg.norm(delta_u, axis=1)
                    energy_aa, coeff_in, inside = _lj_inside(
                        r_u,
                        ads_num[iu],
                        ads_num[ju],
                        need_forces=need_forces,
                    )
                    if (
                        need_forces
                        and forces_ads is not None
                        and coeff_in is not None
                    ):
                        f_ij = coeff_in[:, None] * delta_u[inside]
                        np.add.at(forces_ads, iu[inside], f_ij)
                        np.add.at(forces_ads, ju[inside], -f_ij)
            elif len(shifts) > 0:
                delta_aa = (
                    wrapped_ads[None, None, :, :]
                    - wrapped_ads[None, :, None, :]
                    + shifts[:, None, None, :]
                )
                r_aa = np.linalg.norm(delta_aa, axis=-1)
                # Exclude trivial self-pairs (zero lattice shift, i == j) so
                # r <= 0.0 strictly indicates a physical atomic overlap.
                zero_shift = np.all(shifts == 0.0, axis=1)
                if np.any(zero_shift):
                    diag = np.arange(m)
                    r_aa[zero_shift, diag[:, None], diag[:, None]] = np.inf
                zi = np.broadcast_to(ads_num[None, :, None], r_aa.shape)
                zj = np.broadcast_to(ads_num[None, None, :], r_aa.shape)
                e_sum, coeff_in, inside = _lj_inside(
                    r_aa, zi, zj, need_forces=need_forces
                )
                energy_aa = 0.5 * e_sum
                if (
                    need_forces
                    and forces_ads is not None
                    and coeff_in is not None
                ):
                    coeff_full = np.zeros_like(r_aa)
                    coeff_full[inside] = coeff_in
                    forces_ads += np.einsum(
                        "sij,sijk->ik", coeff_full, delta_aa
                    )
        return float(block.ess) + energy_aa + energy_cross, forces_ads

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
        energy, forces_ads = self.energy_forces_adsorbate(
            block,
            positions[n_substrate:],
            numbers[n_substrate:],
            need_forces=need_forces,
        )
        if not need_forces:
            return energy, None
        forces = np.zeros_like(positions)
        assert forces_ads is not None
        forces[n_substrate:] = forces_ads
        return energy, forces


class RigidSubstrateAdsorbateCalculator(Calculator):
    """ASE calculator over adsorbate atoms alone against a fixed substrate.

    Optimising an ``N_ads``-atom ``Atoms`` object instead of the full
    ``(N_sub + N_ads)`` slab shrinks BFGS Hessian diagonalisation from
    ``O((3 N_total)^3)`` to ``O((3 N_ads)^3)`` and avoids hashing substrate
    coordinates on every step, while producing the same trajectory as
    ``FixAtoms`` on the substrate.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        evaluator: RigidSubstrateLJ,
        block: _SubstrateLJBlock,
    ) -> None:
        """Bind the evaluator and pre-resolved rigid substrate block."""
        super().__init__()
        self._evaluator = evaluator
        self._block = block

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        """Evaluate total LJ energy and adsorbate forces."""
        props = ("energy",) if properties is None else properties
        if atoms is not None:
            self.atoms = atoms
        super().calculate(atoms, props, system_changes)
        need_forces = "forces" in props
        energy, forces = self._evaluator.energy_forces_adsorbate(
            self._block,
            self.atoms.positions,
            self.atoms.numbers,
            need_forces=need_forces,
        )
        self.results: dict[str, Any] = {"energy": float(energy)}
        if need_forces and forces is not None:
            self.results["forces"] = forces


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
        properties: Sequence[str] | None = None,
        system_changes: list[str] | None = None,
    ) -> None:
        """Evaluate energy and/or forces for the current structure."""
        props = ("energy",) if properties is None else properties
        if atoms is not None:
            self.atoms = atoms
        super().calculate(atoms, props, system_changes)
        need_forces = "forces" in props
        energy, forces = self._evaluator.energy_forces(
            self.atoms, self._n_substrate, need_forces=need_forces
        )
        self.results: dict[str, Any] = {"energy": float(energy)}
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
        **kwargs: Any,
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
        energy = self._lj.energy_forces(
            trial.atoms, trial.natoms_substrate, need_forces=False
        )[0]
        return SinglePointResult(atoms=trial.atoms, energy=float(energy))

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
        **kwargs: Any,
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
        """Relax the adsorbate subspace against the cached rigid substrate."""
        if not self.fix_substrate or trial.natoms_substrate <= 0:
            return super()._evaluate_atoms(trial)
        atoms = self._starting_structure(trial)
        n_substrate = trial.natoms_substrate
        block = self._lj.block_for(atoms, n_substrate)
        raw_ads_pos = np.asarray(
            atoms.positions[n_substrate:], dtype=float
        ).copy()
        if len(raw_ads_pos) > 1:
            raw_ads_pos = unwrap_mst(
                raw_ads_pos,
                np.asarray(atoms.cell.array, dtype=float),
                np.asarray(atoms.pbc, dtype=bool),
            )
        ads = Atoms(
            numbers=atoms.numbers[n_substrate:],
            positions=raw_ads_pos,
        )
        if self.fix_adsorbate_bonds and trial.natoms_adsorbate > 1:
            body = np.arange(len(ads))
            ads.constraints = [FixRigidBody(body, ads.positions)]
        calculator = RigidSubstrateAdsorbateCalculator(self._lj, block)
        result = call_optimization(
            atoms=ads,
            calc=calculator,
            fmax=self.fmax,
            max_steps=self.max_steps,
            method=self.method,
        )
        atoms.positions[n_substrate:] = result.latest.positions
        atoms.constraints = [FixAtoms(indices=list(range(n_substrate)))]
        energy = float(result.latest.get_potential_energy())
        return SinglePointResult(
            atoms=atoms, converged=result.converged, energy=energy
        )

    def signature(self) -> Mapping[str, Any]:
        """Return the parameters that identify this filter.

        Returns:
            Mapping[str, Any]: A JSON-serialisable description.
        """
        res = dict(super().signature())
        res["calculator"] = "Lennard-Jones Potential by OpenKIM Parameters"
        return res
