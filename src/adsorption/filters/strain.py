"""Lateral adsorbate strain screening filter backed by ``ArrayFF``.

Quantifies gas-phase intermolecular lateral strain among co-adsorbed molecules
(and their periodic images) using
:func:`arrayff.models.pairwise.adsorbate_strain_energy`
with a configurable :class:`~arrayff.models.pairwise.PowerRepulsion` or
:class:`~arrayff.models.pairwise.Mie` pair potential, rejecting high-strain
overcrowded configurations before expensive MLIP/DFT relaxations.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any, Literal

import numpy as np
from arrayff.models.pairwise import (
    Mie,
    PowerRepulsion,
    adsorbate_strain_energy,
)

from adsorption.base import (
    AdsorptionConfigurationFilterABC,
    Trial,
    Verdict,
)

__all__ = ["AdsorbateStrainFilter"]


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
        exponent: float = 3.0,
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
            exponent: Repulsive exponent ``n`` (default ``3.0`` for
                ``power_repulsion``, ``12.0`` typical for ``mie``).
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
        self.exponent = float(exponent)
        self.m_exponent = float(m_exponent)
        self.strength = float(strength)
        self.cutoff = float(cutoff)
        if potential is not None:
            self.potential = potential
        elif model == "mie":
            rep_val = (
                float(exponent)
                if float(exponent) > float(m_exponent)
                else 12.0
            )
            self.potential = Mie(
                m=rep_val,
                n=float(m_exponent),
                backend="numpy",
            )
        else:
            self.potential = PowerRepulsion(
                strength=float(strength),
                cutoff=float(cutoff),
                n=float(exponent),
                backend="numpy",
            )

    def _evaluate(self, trial: Trial) -> Verdict:
        """Compute lateral adsorbate strain energy and compare to ceiling."""
        atoms = trial.atoms
        n_clean = trial.n_clean_substrate
        ads_mask = np.zeros(len(atoms), dtype=bool)
        ads_mask[n_clean:] = True
        groups = trial.adsorbate_groups
        e_strain = float(
            adsorbate_strain_energy(
                atoms,
                ads_mask,
                potential=self.potential,
                adsorbate_groups=groups,
            )
        )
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
