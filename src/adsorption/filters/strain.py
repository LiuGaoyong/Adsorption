"""Lateral adsorbate strain screening filter backed by ``ArrayFF``.

Quantifies gas-phase intermolecular lateral strain among co-adsorbed molecules
(and their periodic images) using
:func:`arrayff.models.pairwise.adsorbate_strain_energy`
with a configurable :class:`~arrayff.models.pairwise.PowerRepulsion` or
:class:`~arrayff.models.pairwise.Mie` pair potential, rejecting high-strain
overcrowded configurations before expensive MLIP/DFT relaxations.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any, ClassVar, Literal

import arrayff.models.pairwise as _aff_pairwise
import numpy as np
from arrayff.models.pairwise import (
    PairParameters,
    PairwisePotential,
)
from arrayff.models.pairwise.forms import PairForm
from arrayff.models.pairwise.lj import KIM_LJ_PARAMETERS
from ase import Atoms
from ase.data import covalent_radii

from adsorption.base import (
    AdsorptionConfigurationFilterABC,
    Trial,
    Verdict,
)
from adsorption.geometry.mic import is_periodic, unwrap_mst

__all__ = ["AdsorbateStrainFilter"]

_MONOMER_CACHE_LIMIT = 1024
"""Maximum isolated monomer reference energies retained per filter instance."""


class _FallbackPowerRepulsionForm(PairForm):
    """Pure repulsive inverse-power form matching ``ArrayFF 0.4.2``."""

    param_names = ("r0", "strength")
    default_mixing: ClassVar[dict[str, str]] = {
        "r0": "arithmetic",
        "strength": "geometric",
    }

    def __init__(self, n: float = 3.0) -> None:
        """Initialize the repulsive power exponent ``n``."""
        n_f = float(n)
        if not n_f > 0.0:
            raise ValueError(f"PowerRepulsion requires n > 0, got {n}.")
        self.n: int | float = int(n_f) if n_f.is_integer() else n_f
        self.name = f"power_repulsion_{self.n}"

    def _power(self, x: Any) -> Any:
        if self.n == 3:
            return x * x * x
        if self.n == 6:
            x2 = x * x
            return x2 * x2 * x2
        if self.n == 12:
            x2 = x * x
            x6 = x2 * x2 * x2
            return x6 * x6
        return x**self.n

    def energy(self, r: Any, params: dict[str, Any]) -> Any:
        """Return pair energy ``strength * (r0 / r) ** n``."""
        return params["strength"] * self._power(params["r0"] / r)

    def d_energy_dr(self, r: Any, params: dict[str, Any]) -> Any:
        """Return radial derivative of the pair energy."""
        val = self.energy(r, params)
        return (-self.n) * val / r

    def energy_and_derivative(
        self, r: Any, params: dict[str, Any]
    ) -> tuple[Any, Any]:
        """Return pair energy and its radial derivative."""
        val = self.energy(r, params)
        return val, (-self.n) * val / r


class _FallbackPowerRepulsion(PairwisePotential):
    """Compatibility ``PowerRepulsion`` built on ``arrayff 0.4.1``."""

    name = "power_repulsion"

    def __init__(
        self,
        *,
        strength: float = 0.1,
        cutoff: float = 6.0,
        n: float = 3.0,
        backend: str = "numpy",
    ) -> None:
        """Initialize shifted inverse-power repulsion potential."""
        self.form = _FallbackPowerRepulsionForm(n=n)
        self.n = self.form.n
        super().__init__(float(cutoff), shift=True, backend=backend)
        self.strength = float(strength)
        self.mixing = {"r0": "arithmetic", "strength": "geometric"}

    def element_parameters(self, elements: np.ndarray) -> PairParameters:
        """Return per-element ``(r0, strength)`` parameters."""
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        mapped = self._map_elements(elements)
        r0_arr = np.array(
            [max(0.5, 2.0 * float(covalent_radii[int(z)])) for z in mapped],
            dtype=float,
        )
        str_arr = np.full(len(mapped), self.strength, dtype=float)
        params = PairParameters(
            elements=np.asarray(elements, dtype=np.int64),
            values={
                "r0": self._to_backend(r0_arr),
                "strength": self._to_backend(str_arr),
            },
            mixing=self.mixing,
            cutoff=None,
        )
        self._param_cache[key] = params
        return params


class _FallbackGeneralizedLJ(PairForm):
    """Generalized LJ ``(m, n)`` form accepting float exponents."""

    param_names = ("r0", "depth")
    default_mixing: ClassVar[dict[str, str]] = {
        "r0": "arithmetic",
        "depth": "geometric",
    }

    def __init__(self, m: float = 12.0, n: float = 6.0) -> None:
        """Initialize generalized LJ exponents ``0 < n < m``."""
        m_f = float(m)
        n_f = float(n)
        if not 0.0 < n_f < m_f:
            raise ValueError("GeneralizedLJ requires 0 < n < m")
        self.m: int | float = int(m_f) if m_f.is_integer() else m_f
        self.n: int | float = int(n_f) if n_f.is_integer() else n_f
        self.name = f"lj{self.m}-{self.n}"

    def _powers(self, x: Any) -> tuple[Any, Any]:
        if self.m == 12 and self.n == 6:
            x2 = x * x
            x6 = x2 * x2 * x2
            return x6 * x6, x6
        if self.m == 9 and self.n == 3:
            x3 = x * x * x
            return x3 * x3 * x3, x3
        return x**self.m, x**self.n

    def energy(self, r: Any, params: dict[str, Any]) -> Any:
        """Return pair energy."""
        xm, xn = self._powers(params["r0"] / r)
        inv_diff = 1.0 / (self.m - self.n)
        return params["depth"] * (
            (self.n * inv_diff) * xm - (self.m * inv_diff) * xn
        )

    def d_energy_dr(self, r: Any, params: dict[str, Any]) -> Any:
        """Return radial derivative of the pair energy."""
        xm, xn = self._powers(params["r0"] / r)
        factor = self.m * self.n / (self.m - self.n)
        return -params["depth"] * factor * (xm - xn) / r

    def energy_and_derivative(
        self, r: Any, params: dict[str, Any]
    ) -> tuple[Any, Any]:
        """Return pair energy and its radial derivative."""
        xm, xn = self._powers(params["r0"] / r)
        depth = params["depth"]
        inv_diff = 1.0 / (self.m - self.n)
        val = depth * ((self.n * inv_diff) * xm - (self.m * inv_diff) * xn)
        deriv = -depth * (self.m * self.n * inv_diff) * (xm - xn) / r
        return val, deriv


class _FallbackMie(PairwisePotential):
    """Compatibility OpenKIM ``Mie`` potential built on ``arrayff 0.4.1``."""

    name = "mie"

    def __init__(
        self,
        *,
        m: float = 12.0,
        n: float = 6.0,
        backend: str = "numpy",
    ) -> None:
        """Initialize generalized Mie ``(m, n)`` potential with KIM radii."""
        self.form = _FallbackGeneralizedLJ(m=m, n=n)
        self.m = self.form.m
        self.n = self.form.n
        self._sigma_to_r0 = float(
            (self.m / self.n) ** (1.0 / (self.m - self.n))
        )
        max_cutoff = max(c for c, _, _ in KIM_LJ_PARAMETERS.values())
        super().__init__(max_cutoff, shift=True, backend=backend)
        self.mixing = {
            "r0": "arithmetic",
            "depth": "geometric",
            "cutoff": "arithmetic",
        }

    def _cutoff_for(self, atoms: Any) -> float:
        numbers = self._map_elements(
            np.unique(np.asarray(atoms.numbers, dtype=np.int64))
        )
        try:
            return max(KIM_LJ_PARAMETERS[int(z)][0] for z in numbers)
        except (KeyError, ValueError):
            return self.cutoff

    def element_parameters(self, elements: np.ndarray) -> PairParameters:
        """Return OpenKIM per-element ``(r0, depth, cutoff)`` parameters."""
        key = tuple(int(z) for z in elements)
        cached = self._param_cache.get(key)
        if cached is not None:
            return cached
        mapped = self._map_elements(elements)
        try:
            rows = [KIM_LJ_PARAMETERS[int(z)] for z in mapped]
        except KeyError as exc:
            raise KeyError(
                f"No KIM parameters for Z={exc.args[0]}"
            ) from None
        cutoff_arr = np.array([row[0] for row in rows], dtype=float)
        depth_arr = np.array([row[1] for row in rows], dtype=float)
        r0_arr = self._sigma_to_r0 * np.array(
            [row[2] for row in rows], dtype=float
        )
        params = PairParameters(
            elements=np.asarray(elements, dtype=np.int64),
            values={
                "r0": self._to_backend(r0_arr),
                "depth": self._to_backend(depth_arr),
            },
            mixing=self.mixing,
            cutoff=self._to_backend(cutoff_arr),
        )
        self._param_cache[key] = params
        return params


def _monomer_key(
    numbers: np.ndarray, unwrapped: np.ndarray
) -> tuple[bytes, bytes]:
    """Return a rigid-motion-invariant cache key for one unwrapped monomer."""
    num_bytes = np.ascontiguousarray(numbers, dtype=np.int64).tobytes()
    m = len(unwrapped)
    if m <= 1:
        return (num_bytes, b"")
    if m == 2:
        d = float(np.linalg.norm(unwrapped[1] - unwrapped[0]))
        q = np.array([int(round(d * 1e9))], dtype=np.int64)
        return (num_bytes, q.tobytes())
    iu, ju = np.triu_indices(m, k=1)
    dists = np.linalg.norm(unwrapped[ju] - unwrapped[iu], axis=-1)
    q = np.rint(dists * 1e9).astype(np.int64)
    return (num_bytes, q.tobytes())


def _fallback_adsorbate_strain_energy(
    atoms: Atoms,
    is_adsorbate: Sequence[bool] | np.ndarray,
    potential: Any,
    *,
    adsorbate_groups: Sequence[Sequence[int]] | None = None,
) -> float:
    """Compute lateral adsorbate strain energy on ``arrayff 0.4.1``."""
    mask = np.asarray(is_adsorbate, dtype=bool).reshape(-1)
    if len(mask) != len(atoms):
        raise ValueError(
            f"is_adsorbate length {len(mask)} does not match "
            f"len(atoms)={len(atoms)}."
        )
    ads_idx = np.flatnonzero(mask)
    if ads_idx.size == 0:
        return 0.0
    ads_sub = atoms[ads_idx]
    ads_sub.calc = None
    total_e = float(potential.energy(ads_sub))
    if adsorbate_groups is None:
        return total_e
    cell = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    self_e = 0.0
    for grp in adsorbate_groups:
        idx = np.asarray(grp, dtype=int).reshape(-1)
        if idx.size == 0:
            continue
        mol = atoms[idx]
        mol.calc = None
        if len(mol) > 1 and is_periodic(cell, pbc):
            mol.set_positions(unwrap_mst(mol.positions, cell, pbc))
        mol.set_pbc(False)
        self_e += float(potential.energy(mol))
    return total_e - self_e


def _build_strain_potential(
    model: Literal["power_repulsion", "mie"],
    *,
    exponent: float,
    m_exponent: float,
    strength: float,
    cutoff: float,
    force_fallback: bool = False,
) -> Any:
    """Build native ``ArrayFF`` strain potential or ``0.4.1`` fallback."""
    if model == "mie":
        rep_val = float(exponent)
        att_val = float(m_exponent)
        if not (
            np.isfinite(rep_val)
            and np.isfinite(att_val)
            and rep_val > att_val > 0.0
        ):
            raise ValueError(
                "model='mie' requires finite exponent > m_exponent > 0, "
                f"got exponent={exponent!r}, m_exponent={m_exponent!r}."
            )
        mie_cls: Any = (
            None if force_fallback else getattr(_aff_pairwise, "Mie", None)
        )
        if mie_cls is not None:
            return mie_cls(m=rep_val, n=att_val, backend="numpy")
        return _FallbackMie(m=rep_val, n=att_val, backend="numpy")
    exp_val = float(exponent)
    if not np.isfinite(exp_val) or exp_val <= 0.0:
        raise ValueError(
            f"power_repulsion requires finite exponent > 0, got {exponent!r}."
        )
    rep_cls = (
        None
        if force_fallback
        else getattr(_aff_pairwise, "PowerRepulsion", None)
    )
    if rep_cls is not None:
        return rep_cls(
            strength=float(strength),
            cutoff=float(cutoff),
            n=exp_val,
            backend="numpy",
        )
    return _FallbackPowerRepulsion(
        strength=float(strength),
        cutoff=float(cutoff),
        n=exp_val,
        backend="numpy",
    )


def _compute_strain_energy(
    atoms: Atoms,
    ads_mask: np.ndarray,
    *,
    potential: Any,
    adsorbate_groups: Sequence[Sequence[int]] | None,
    force_fallback: bool = False,
) -> float:
    """Delegate to native ``adsorbate_strain_energy`` when available."""
    native_fn: Any = (
        None
        if force_fallback
        else getattr(_aff_pairwise, "adsorbate_strain_energy", None)
    )
    if native_fn is not None:
        return float(
            native_fn(
                atoms,
                ads_mask,
                potential=potential,
                adsorbate_groups=adsorbate_groups,
            )
        )
    return _fallback_adsorbate_strain_energy(
        atoms,
        ads_mask,
        potential,
        adsorbate_groups=adsorbate_groups,
    )


class AdsorbateStrainFilter(AdsorptionConfigurationFilterABC):
    """Reject trials whose lateral adsorbate strain exceeds ``max_strain``.

    For a single-adsorbate configuration, measures the periodic self-image
    lateral interaction energy of the adsorbate layer. For multi-adsorbate
    configurations (carrying ``n_clean_substrate`` and ``adsorbate_groups`` in
    ``trial.meta``), evaluates the total lateral interaction energy among all
    adsorbate atoms minus isolated gas-phase monomer energies.

    Attributes:
        max_strain: Maximum accepted lateral strain energy in eV.
        model: ``"power_repulsion"`` (default) or ``"mie"``.
        exponent: Repulsive exponent ``n`` for ``PowerRepulsion`` or ``Mie``.
        cutoff: Pair cutoff in Angstrom.
        strength: Repulsive prefactor (eV) for ``PowerRepulsion``.
        potential: Underlying ``ArrayFF`` pairwise potential instance.
    """

    def __init__(
        self,
        max_strain: float = 0.5,
        *,
        model: Literal["power_repulsion", "mie"] = "power_repulsion",
        exponent: float | None = None,
        m_exponent: float = 6.0,
        strength: float = 0.1,
        cutoff: float = 6.0,
        potential: Any | None = None,
        record_key: bool = False,
        key_cutoff: float = 5.0,
    ) -> None:
        """Initialize the lateral adsorbate strain filter.

        Args:
            max_strain: Upper threshold on lateral strain energy in eV.
            model: Pairwise potential family (``"power_repulsion"`` or
                ``"mie"``) when ``potential`` is ``None``.
            exponent: Repulsive exponent ``n`` (defaults to ``3.0`` for
                ``power_repulsion`` and ``12.0`` for ``mie``).
            m_exponent: Attractive exponent ``m`` when ``model="mie"``.
            strength: Repulsive prefactor in eV for ``PowerRepulsion``.
            cutoff: Pairwise interaction cutoff in Angstrom.
            potential: Optional prebuilt ``ArrayFF`` potential instance.
            record_key: Whether to store canonical keys of accepted trials.
            key_cutoff: Cutoff of the recorded canonical key.

        Raises:
            ValueError: If parameters are non-finite or out of range.
        """
        super().__init__(record_key=record_key, key_cutoff=key_cutoff)
        if not np.isfinite(max_strain):
            raise ValueError(
                f"max_strain must be finite, got {max_strain!r}."
            )
        if not np.isfinite(cutoff) or float(cutoff) <= 0.0:
            raise ValueError(f"cutoff must be positive, got {cutoff!r}.")
        if model not in ("power_repulsion", "mie"):
            raise ValueError(
                "model must be 'power_repulsion' or 'mie', "
                f"got {model!r}."
            )
        self.max_strain = float(max_strain)
        self.model: Literal["power_repulsion", "mie"] = model
        resolved_exp = (
            (12.0 if model == "mie" else 3.0)
            if exponent is None
            else float(exponent)
        )
        self.exponent = resolved_exp
        self.m_exponent = float(m_exponent)
        self.strength = float(strength)
        self.cutoff = float(cutoff)
        if potential is not None:
            self.potential = potential
        else:
            self.potential = _build_strain_potential(
                model,
                exponent=self.exponent,
                m_exponent=self.m_exponent,
                strength=self.strength,
                cutoff=self.cutoff,
            )
        self._monomer_cache: OrderedDict[tuple[bytes, bytes], float] = (
            OrderedDict()
        )

    def __getstate__(self) -> dict[str, Any]:
        """Drop monomer reference-energy cache before pickling."""
        state = dict(self.__dict__)
        state.pop("_monomer_cache", None)
        return state

    def _monomer_energy(
        self,
        numbers: np.ndarray,
        positions: np.ndarray,
        cell: np.ndarray,
        pbc: np.ndarray,
    ) -> float:
        """Return cached isolated monomer energy after MIC unwrapping."""
        cache = getattr(self, "_monomer_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._monomer_cache = cache
        unwrapped = unwrap_mst(positions, cell, pbc)
        key = _monomer_key(numbers, unwrapped)
        cached = cache.get(key)
        if cached is not None:
            cache.move_to_end(key)
            return cached
        mol = Atoms(numbers=numbers, positions=unwrapped, pbc=False)
        val = float(self.potential.energy(mol))
        cache[key] = val
        if len(cache) > _MONOMER_CACHE_LIMIT:
            cache.popitem(last=False)
        return val

    def _evaluate(self, trial: Trial) -> Verdict:
        """Compute lateral adsorbate strain energy and compare to ceiling."""
        atoms = trial.atoms
        n_clean = trial.n_clean_substrate
        n_total = len(atoms)
        if n_clean >= n_total:
            e_strain = 0.0
        else:
            groups = trial.adsorbate_groups
            positions = np.asarray(atoms.positions, dtype=float)
            numbers = np.asarray(atoms.numbers, dtype=int)
            cell = np.asarray(atoms.cell.array, dtype=float)
            pbc = np.asarray(atoms.pbc, dtype=bool)
            ads_sub = Atoms(
                numbers=numbers[n_clean:],
                positions=positions[n_clean:],
                cell=cell,
                pbc=pbc,
            )
            total_e = float(self.potential.energy(ads_sub))
            self_e = 0.0
            for grp in groups:
                idx = np.asarray(grp, dtype=int).reshape(-1)
                if idx.size == 0:
                    continue
                self_e += self._monomer_energy(
                    numbers[idx], positions[idx], cell, pbc
                )
            e_strain = total_e - self_e
        if not np.isfinite(e_strain):
            return Verdict(False, e_strain, "nan", None)
        accepted = e_strain <= self.max_strain
        if accepted and isinstance(trial.meta, MutableMapping):
            trial.meta["adsorbate_strain"] = e_strain
        return Verdict(
            accepted=accepted,
            value=e_strain,
            reason="ok" if accepted else "strain",
            detail={"e_strain": e_strain, "max_strain": self.max_strain},
        )

    def signature(self) -> Mapping[str, Any]:
        """Return a JSON-serialisable description of the filter."""
        return {
            "kind": "adsorbate_strain",
            "max_strain": self.max_strain,
            "model": self.model,
            "exponent": self.exponent,
            "m_exponent": self.m_exponent,
            "strength": self.strength,
            "cutoff": self.cutoff,
        }
