"""Boltzmann conformational-ensemble thermodynamics over adsorption basins.

Computes both degeneracy-removed (``g_i = 1``) and orbit/multiplicity-weighted
Boltzmann partition statistics: effective conformational free energy
``F_conf(T)``, ensemble-averaged energy ``<E>(T)``, conformational entropy
``S_conf(T)``, and effective number of populated states ``n_eff(T)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.units import kB

from adsorption.analysis.basins import classify_motifs_and_basins

__all__ = [
    "BoltzmannEnsembleResult",
    "boltzmann_ensemble",
    "classify_motifs_and_basins",
    "ensemble_from_structures",
]


@dataclass(frozen=True)
class BoltzmannEnsembleResult:
    """Thermodynamic summary of a discrete set of adsorption minima.

    Attributes:
        temperature: Temperature in Kelvin.
        basin_energies: Lowest energy of each unique basin in eV.
        multiplicities: Degeneracy/orbit weight ``g_i`` per basin.
        e_min: Global minimum energy in eV.
        weights: Multiplicity-weighted Boltzmann probabilities ``p_i``.
        f_conf: Multiplicity-weighted conformational free energy
            ``E_0 - k_B T ln(sum_i g_i exp(-(E_i - E_0)/(k_B T)))`` in eV.
        free_energy_shift: ``f_conf - e_min`` in eV (``<= 0``).
        e_avg: Ensemble-averaged energy ``sum_i p_i E_i`` in eV.
        s_conf: Conformational entropy ``(e_avg - f_conf) / T`` in eV/K.
        n_eff: Effective number of populated microstates
            ``exp(S_conf / k_B)`` including basin orbit multiplicities
            ``g_i`` (see ``n_eff_basins`` for the basin-level Shannon count).
        weights_unique: Degeneracy-removed (``g_i = 1``) Boltzmann weights.
        f_conf_unique: Degeneracy-removed lower-bound conformational free
            energy in eV.
        s_conf_unique: Degeneracy-removed conformational entropy in eV/K.
        n_eff_unique: Degeneracy-removed effective number of populated basins.
    """

    temperature: float
    basin_energies: np.ndarray
    multiplicities: np.ndarray
    e_min: float
    weights: np.ndarray
    f_conf: float
    free_energy_shift: float
    e_avg: float
    s_conf: float
    n_eff: float
    weights_unique: np.ndarray
    f_conf_unique: float
    s_conf_unique: float
    n_eff_unique: float

    @property
    def n_eff_basins(self) -> float:
        """Return effective number of distinct basins ``exp(-sum p ln p)``."""
        pos = self.weights > 0.0
        shannon = -float(np.sum(self.weights[pos] * np.log(self.weights[pos])))
        return float(np.exp(shannon))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary mapping."""
        return {
            "temperature": float(self.temperature),
            "n_basins": int(len(self.basin_energies)),
            "e_min": float(self.e_min),
            "f_conf": float(self.f_conf),
            "free_energy_shift": float(self.free_energy_shift),
            "e_avg": float(self.e_avg),
            "s_conf": float(self.s_conf),
            "n_eff": float(self.n_eff),
            "n_eff_basins": float(self.n_eff_basins),
            "f_conf_unique": float(self.f_conf_unique),
            "s_conf_unique": float(self.s_conf_unique),
            "n_eff_unique": float(self.n_eff_unique),
            "basin_energies": self.basin_energies.tolist(),
            "multiplicities": self.multiplicities.tolist(),
            "weights": self.weights.tolist(),
            "weights_unique": self.weights_unique.tolist(),
        }


def _boltzmann_stats(
    energies: np.ndarray,
    weights_g: np.ndarray,
    temperature: float,
) -> tuple[np.ndarray, float, float, float, float]:
    """Return ``(probs, f_conf, e_avg, s_conf, n_eff)`` with ``exp(S/kB)``."""
    e0 = float(np.min(energies))
    d_e = energies - e0
    kbt = float(kB) * float(temperature)
    shifted = -d_e / kbt
    log_terms = np.log(weights_g) + shifted
    max_lt = float(np.max(log_terms))
    exp_terms = np.exp(log_terms - max_lt)
    z_scaled = float(np.sum(exp_terms))
    log_z = max_lt + float(np.log(z_scaled))
    probs = exp_terms / z_scaled
    f_conf_rel = -kbt * log_z
    e_avg_rel = float(np.sum(probs * d_e))
    f_conf = e0 + f_conf_rel
    e_avg = e0 + e_avg_rel
    s_conf = max(0.0, (e_avg_rel - f_conf_rel) / float(temperature))
    n_eff = float(np.exp(s_conf / float(kB)))
    return probs, f_conf, e_avg, s_conf, n_eff


def boltzmann_ensemble(
    energies: Sequence[float] | np.ndarray,
    *,
    temperature: float = 300.0,
    multiplicities: Sequence[float] | np.ndarray | None = None,
    basin_ids: Sequence[int] | np.ndarray | None = None,
) -> BoltzmannEnsembleResult:
    """Compute Boltzmann ensemble thermodynamics over adsorption basins.

    When ``basin_ids`` is provided, structures are first collapsed to one
    lowest-energy representative per unique basin; if ``multiplicities`` is
    also given, each basin inherits the multiplicity of its lowest-energy
    representative (or ``1.0`` when omitted).

    Args:
        energies: Basin (or per-structure) energies in eV.
        temperature: Temperature in Kelvin (strictly positive).
        multiplicities: Optional positive degeneracy/orbit weights ``g_i``.
        basin_ids: Optional integer basin assignment per input energy.

    Returns:
        BoltzmannEnsembleResult: Both multiplicity-weighted and
        degeneracy-removed Boltzmann statistics.

    Raises:
        ValueError: If inputs are empty, non-finite, or mismatched.
    """
    if not np.isfinite(temperature) or float(temperature) <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature!r}.")
    e_arr = np.asarray(energies, dtype=float).ravel()
    if e_arr.size == 0:
        raise ValueError("energies must not be empty.")
    if not np.all(np.isfinite(e_arr)):
        raise ValueError("energies must be finite.")

    if multiplicities is None:
        g_in = np.ones(len(e_arr), dtype=float)
    else:
        g_in = np.asarray(multiplicities, dtype=float).ravel()
        if len(g_in) != len(e_arr):
            raise ValueError("multiplicities must match length of energies.")
        if not np.all(np.isfinite(g_in)) or np.any(g_in <= 0.0):
            raise ValueError("multiplicities must be strictly positive.")

    if basin_ids is not None:
        b_arr = np.asarray(basin_ids, dtype=int).ravel()
        if len(b_arr) != len(e_arr):
            raise ValueError("basin_ids must match length of energies.")
        unique_ids = sorted(set(b_arr.tolist()))
        b_energies = np.empty(len(unique_ids), dtype=float)
        b_mults = np.empty(len(unique_ids), dtype=float)
        for pos, bid in enumerate(unique_ids):
            members = np.flatnonzero(b_arr == bid)
            best_loc = members[int(np.argmin(e_arr[members]))]
            b_energies[pos] = float(e_arr[best_loc])
            b_mults[pos] = float(g_in[best_loc])
    else:
        b_energies = e_arr.copy()
        b_mults = g_in.copy()

    order = np.argsort(b_energies, kind="stable")
    b_energies = b_energies[order]
    b_mults = b_mults[order]

    probs, f_conf, e_avg, s_conf, n_eff = _boltzmann_stats(
        b_energies, b_mults, float(temperature)
    )
    ones = np.ones_like(b_mults)
    probs_u, f_conf_u, _, s_conf_u, n_eff_u = _boltzmann_stats(
        b_energies, ones, float(temperature)
    )
    e_min = float(b_energies[0])
    return BoltzmannEnsembleResult(
        temperature=float(temperature),
        basin_energies=b_energies,
        multiplicities=b_mults,
        e_min=e_min,
        weights=probs,
        f_conf=f_conf,
        free_energy_shift=float(f_conf - e_min),
        e_avg=e_avg,
        s_conf=s_conf,
        n_eff=n_eff,
        weights_unique=probs_u,
        f_conf_unique=f_conf_u,
        s_conf_unique=s_conf_u,
        n_eff_unique=n_eff_u,
    )


def ensemble_from_structures(
    structures: Sequence[Atoms],
    energies: Sequence[float] | np.ndarray,
    n_substrate: int,
    *,
    temperature: float = 300.0,
    multiplicities: Sequence[float] | np.ndarray | None = None,
    reference_substrate: Any = None,
    distinguish_inter_adsorbate_hbond: bool = False,
    tau_f: float = 0.08,
    tau_e: float = 0.01,
    linkage: Literal["medoid", "complete", "single"] = "medoid",
    include_substrate_shell: bool = False,
    bonds: Mapping[str, Any] | None = None,
    workers: int = 1,
) -> tuple[list[str], np.ndarray, np.ndarray, BoltzmannEnsembleResult]:
    """Classify structures into motifs/basins and evaluate Boltzmann stats."""
    motif_keys, motif_ids, basin_ids = classify_motifs_and_basins(
        structures,
        energies,
        int(n_substrate),
        reference_substrate=reference_substrate,
        distinguish_inter_adsorbate_hbond=distinguish_inter_adsorbate_hbond,
        tau_f=tau_f,
        tau_e=tau_e,
        linkage=linkage,
        include_substrate_shell=include_substrate_shell,
        bonds=bonds,
        workers=workers,
    )
    ens = boltzmann_ensemble(
        energies,
        temperature=temperature,
        multiplicities=multiplicities,
        basin_ids=basin_ids,
    )
    return motif_keys, motif_ids, basin_ids, ens
