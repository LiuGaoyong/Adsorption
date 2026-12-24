"""Sequential finite-coverage and co-adsorption configuration runner.

Builds multi-adsorbate coverages step by step on a clean substrate:

1. Enumerate symmetry-broken vacant sites on each parent configuration using
   :class:`~adsorption.geometry.GraphAtomsSites` with exact BLISS orbit
   reduction (``exclude_adsorbate_atoms=True, respect_tags=True``).
2. Place the next adsorbate species with the three-role
   :class:`~adsorption.generate.AdsorptionConfigurationGenerator`
   (preserving ``n_clean_substrate`` and ``adsorbate_groups``).
3. Screen candidates through the zero-Atoms batch
   :class:`~adsorption.filters.GeometryFilter`, optional
   :class:`~adsorption.filters.AdsorbateStrainFilter`, and exchange-symmetric
   deduplication (:class:`~adsorption.dedup.TrialDeduplicator` /
   :class:`~adsorption.dedup.BasinDeduplicator`).
4. Relax surviving placements with the configured calculator, classify them
   with two-level motif + basin clustering
   (``distinguish_inter_adsorbate_hbond=True``), prune to the top ``beam_width``
   parents within ``energy_window``, and compute Boltzmann thermodynamics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from ase import Atoms

from adsorption._bliss import supports_local_key_option
from adsorption.analysis.basins import classify_motifs_and_basins
from adsorption.analysis.ensemble import (
    BoltzmannEnsembleResult,
    boltzmann_ensemble,
)
from adsorption.base import FilterStage
from adsorption.base.pipeline import AdsorptionConfigurationPipeline
from adsorption.dedup import BasinDeduplicator, TrialDeduplicator
from adsorption.filters.geometry import GeometryFilter
from adsorption.filters.strain import AdsorbateStrainFilter
from adsorption.generate.adsorbate import AdsorbateSource, SingleAdsorbate
from adsorption.generate.generator import AdsorptionConfigurationGenerator
from adsorption.generate.sampling import Sampling
from adsorption.geometry.site_sources import (
    GraphAtomsSites,
    SiteSelection,
    WardSiteSelection,
)
from adsorption.relax.calculators import build_calculator
from adsorption.relax.relax import RelaxSettings, relax_structure

__all__ = [
    "CoadsorptionCandidate",
    "CoadsorptionResult",
    "CoadsorptionStageResult",
    "SequentialAdsorptionRunner",
]


@dataclass(frozen=True)
class CoadsorptionCandidate:
    """One relaxed configuration retained at a coverage stage."""

    atoms: Atoms
    energy: float
    motif_key: str
    basin_id: int
    label: str
    converged: bool
    n_clean_substrate: int
    adsorbate_groups: tuple[tuple[int, ...], ...]
    multiplicity: int = 1
    strain_energy: float | None = None


@dataclass(frozen=True)
class CoadsorptionStageResult:
    """Summary of one sequential addition stage ``k``."""

    stage: int
    n_parents: int
    n_candidates_generated: int
    n_candidates_screened: int
    n_relaxed: int
    n_unique_motifs: int
    n_unique_basins: int
    retained: tuple[CoadsorptionCandidate, ...]
    ensemble: BoltzmannEnsembleResult | None = None


@dataclass(frozen=True)
class CoadsorptionResult:
    """Full output of a multi-stage sequential co-adsorption campaign."""

    clean_substrate: Atoms
    stages: tuple[CoadsorptionStageResult, ...] = field(default_factory=tuple)

    @property
    def final_stage(self) -> CoadsorptionStageResult:
        """Return the last completed coverage stage."""
        return self.stages[-1]

    @property
    def final_structures(self) -> list[Atoms]:
        """Return the retained relaxed structures of the final stage."""
        return [cand.atoms for cand in self.stages[-1].retained]


class SequentialAdsorptionRunner:
    """Beam-pruned sequential multi-adsorbate placement and relaxation.

    Supports both homogeneous high-coverage buildup (e.g. ``[co, co, co]``)
    and heterogeneous co-adsorption (e.g. ``[hcooh, h2o]``) on periodic slabs
    or nanoparticles.
    """

    def __init__(
        self,
        clean_substrate: Atoms,
        *,
        sampling: Sampling | None = None,
        relax_settings: RelaxSettings | None = None,
        calculator: Any | None = None,
        max_ncore: int = 3,
        site_selection: SiteSelection | WardSiteSelection | None = None,
        geometry_scale: float = 1.0,
        max_strain: float | None = 1.0,
        strain_model: Literal["power_repulsion", "mie"] = "power_repulsion",
        dedup_cutoff: float = 5.0,
        beam_width: int = 8,
        energy_window: float = 0.5,
        max_relax_per_parent: int | None = 32,
        tau_f: float = 0.08,
        tau_e: float = 0.02,
        temperature: float = 300.0,
        drop_desorbed: bool = True,
        distinguish_inter_adsorbate_hbond: bool | None = None,
    ) -> None:
        """Configure the sequential co-adsorption campaign.

        Args:
            clean_substrate: Clean bare substrate structure.
            sampling: Placement sampling protocol applied at every stage.
            relax_settings: Relaxation settings (used if ``calculator`` is
                provided or built from ``relax_settings``).
            calculator: Optional prebuilt ASE calculator (overrides
                ``relax_settings.calculator``).
            max_ncore: Largest site core size for BLISS vacant-site discovery.
            site_selection: Optional cap or Ward clustering selector on sites.
            geometry_scale: Pairwise steric floor scale for
                :class:`GeometryFilter`.
            max_strain: Optional lateral adsorbate strain ceiling in eV
                (``None`` disables :class:`AdsorbateStrainFilter`).
            strain_model: ``"power_repulsion"`` or ``"mie"``.
            dedup_cutoff: Bond-list canonical key cutoff in Angstrom.
            beam_width: Maximum distinct relaxed basins kept per stage as
                parents for the next coverage stage.
            energy_window: Energy window above the stage minimum (eV) within
                which basins are eligible for beam retention.
            max_relax_per_parent: Optional cap on screened placements relaxed
                per parent (sorted by lowest strain / best slack).
            tau_f: Intra-motif basin fingerprint tolerance in Angstrom.
            tau_e: Intra-motif basin energy tolerance in eV.
            temperature: Temperature in K for Boltzmann ensemble reporting.
            drop_desorbed: Exclude desorbed structures from retained parents.
            distinguish_inter_adsorbate_hbond: Separate inter-adsorbate from
                adsorbate-substrate hydrogen bonds in motif classification.
                Defaults to ``True`` when supported by the installed
                ``graphatoms`` version and ``False`` otherwise.
        """
        if not isinstance(clean_substrate, Atoms) or len(clean_substrate) == 0:
            raise ValueError("clean_substrate must be a non-empty ase.Atoms.")
        if int(beam_width) < 1:
            raise ValueError(f"beam_width must be positive, got {beam_width}.")
        if not np.isfinite(energy_window) or float(energy_window) < 0.0:
            raise ValueError("energy_window must be non-negative.")

        self.clean_substrate = clean_substrate.copy()
        self.clean_substrate.calc = None
        self.n_clean_substrate = len(self.clean_substrate)
        self.sampling = (
            sampling
            if sampling is not None
            else Sampling(
                n_oa=12,
                n_rot=12,
                n_d=4,
                hemisphere=True,
                include_normal=True,
            )
        )
        self.relax_settings = (
            relax_settings
            if relax_settings is not None
            else RelaxSettings(
                calculator="emt",
                fmax=0.05,
                max_steps=100,
                fix_substrate=True,
            )
        )
        self._calculator = calculator
        self.max_ncore = int(max_ncore)
        self.site_selection = (
            site_selection if site_selection is not None else SiteSelection()
        )
        self.geometry_scale = float(geometry_scale)
        self.max_strain = None if max_strain is None else float(max_strain)
        self.strain_model: Literal["power_repulsion", "mie"] = strain_model
        self.dedup_cutoff = float(dedup_cutoff)
        self.beam_width = int(beam_width)
        self.energy_window = float(energy_window)
        self.max_relax_per_parent = (
            None if max_relax_per_parent is None else int(max_relax_per_parent)
        )
        self.tau_f = float(tau_f)
        self.tau_e = float(tau_e)
        self.temperature = float(temperature)
        self.drop_desorbed = bool(drop_desorbed)
        if distinguish_inter_adsorbate_hbond is None:
            self.distinguish_inter_adsorbate_hbond = supports_local_key_option(
                "distinguish_inter_adsorbate_hbond"
            )
        else:
            self.distinguish_inter_adsorbate_hbond = bool(
                distinguish_inter_adsorbate_hbond
            )

    def _get_calculator(self) -> Any:
        if self._calculator is not None:
            return self._calculator
        return build_calculator(
            self.relax_settings.calculator,
            self.relax_settings.calculator_options,
        )

    def _make_site_source(
        self,
        parent: Atoms,
        has_preadsorbate: bool,
    ) -> GraphAtomsSites:
        if has_preadsorbate:
            ads_flags = tuple(
                idx >= self.n_clean_substrate for idx in range(len(parent))
            )
        else:
            ads_flags = None
        return GraphAtomsSites(
            max_ncore=self.max_ncore,
            unique=True,
            selection=self.site_selection,
            reduce_method="bliss",
            exclude_adsorbate_atoms=has_preadsorbate,
            respect_tags=has_preadsorbate,
            is_adsorbate=ads_flags,
        )

    def run(
        self,
        adsorbates: Sequence[Atoms | AdsorbateSource],
    ) -> CoadsorptionResult:
        """Run sequential placement and relaxation for ``adsorbates``.

        Args:
            adsorbates: Ordered sequence of adsorbates (``ase.Atoms`` or
                :class:`AdsorbateSource`) to add one by one.

        Returns:
            CoadsorptionResult: Per-stage results and final retained structures.

        Raises:
            ValueError: If ``adsorbates`` is empty.
        """
        if not adsorbates:
            raise ValueError("adsorbates must be a non-empty sequence.")

        calc = self._get_calculator()
        # Initial parent is the clean bare slab with no adsorbate groups.
        parents: list[tuple[Atoms, tuple[tuple[int, ...], ...], int]] = [
            (self.clean_substrate.copy(), (), 1)
        ]
        stages: list[CoadsorptionStageResult] = []

        for stage_idx, raw_ads in enumerate(adsorbates, start=1):
            ads_source: AdsorbateSource = (
                raw_ads
                if isinstance(raw_ads, AdsorbateSource)
                else SingleAdsorbate(raw_ads)
            )
            has_pre = stage_idx > 1
            n_generated = 0
            n_screened = 0
            relaxed_frames: list[Atoms] = []
            relaxed_energies: list[float] = []
            relaxed_labels: list[str] = []
            relaxed_conv: list[bool] = []
            relaxed_groups: list[tuple[tuple[int, ...], ...]] = []
            relaxed_mults: list[int] = []
            relaxed_strains: list[float | None] = []

            # Global exchange-symmetry trial deduplicator across all parents
            # in this stage so equivalent permutations of identical adsorbates
            # are relaxed at most once.
            stage_dedup = TrialDeduplicator(cutoff=self.dedup_cutoff)

            for parent_atoms, parent_groups, parent_mult in parents:
                site_src = self._make_site_source(parent_atoms, has_pre)
                try:
                    gen = AdsorptionConfigurationGenerator(
                        parent_atoms,
                        site_src,
                        ads_source,
                        sampling=self.sampling,
                        n_clean_substrate=self.n_clean_substrate,
                        adsorbate_groups=parent_groups,
                    )
                except ValueError:
                    continue
                n_generated += gen.n_candidates
                site_mults = [
                    int(spec.multiplicity) for spec in gen.resolved.specs
                ]

                filters: list[FilterStage] = [
                    GeometryFilter(scale=self.geometry_scale)
                ]
                if self.max_strain is not None:
                    filters.append(
                        AdsorbateStrainFilter(
                            max_strain=self.max_strain,
                            model=self.strain_model,
                        )
                    )
                filters.append(stage_dedup)
                if has_pre:
                    filters.append(
                        BasinDeduplicator(
                            method="local_bliss",
                            reference_substrate=self.clean_substrate,
                            distinguish_inter_adsorbate_hbond=(
                                self.distinguish_inter_adsorbate_hbond
                            ),
                            tau_f=None,
                            e_tol=0.0,
                        )
                    )

                pipeline = AdsorptionConfigurationPipeline(gen, filters)
                survivors = list(pipeline.accepted())
                n_screened += len(survivors)

                if (
                    self.max_relax_per_parent is not None
                    and len(survivors) > self.max_relax_per_parent
                ):
                    survivors.sort(
                        key=lambda rec: (
                            float(
                                rec.trial.meta.get("adsorbate_strain", 0.0)
                            ),
                            -float(
                                rec.verdicts[0].value
                                if rec.verdicts
                                and rec.verdicts[0].value is not None
                                else 0.0
                            ),
                        )
                    )
                    survivors = survivors[: self.max_relax_per_parent]

                for rec in survivors:
                    trial = rec.trial
                    site_id = int(trial.meta.get("site", 0))
                    s_mult = (
                        site_mults[site_id]
                        if 0 <= site_id < len(site_mults)
                        else 1
                    )
                    relaxed, r_info = relax_structure(
                        trial.atoms,
                        self.n_clean_substrate,
                        calc,
                        self.relax_settings,
                    )
                    lbl = str(r_info.get("label", "unknown"))
                    if self.drop_desorbed and lbl == "desorbed":
                        continue
                    energy = float(r_info["energy"])
                    groups = trial.adsorbate_groups
                    relaxed.info["n_substrate"] = self.n_clean_substrate
                    relaxed.info["n_clean_substrate"] = self.n_clean_substrate
                    relaxed.info["adsorbate_groups"] = [
                        list(g) for g in groups
                    ]
                    relaxed.info["mlp_energy"] = energy
                    relaxed.info["label"] = lbl
                    relaxed.info["converged"] = bool(r_info["converged"])
                    relaxed_frames.append(relaxed)
                    relaxed_energies.append(energy)
                    relaxed_labels.append(lbl)
                    relaxed_conv.append(bool(r_info["converged"]))
                    relaxed_groups.append(groups)
                    relaxed_mults.append(parent_mult * s_mult)
                    strain_v = trial.meta.get("adsorbate_strain")
                    relaxed_strains.append(
                        None if strain_v is None else float(strain_v)
                    )

            if not relaxed_frames:
                stages.append(
                    CoadsorptionStageResult(
                        stage=stage_idx,
                        n_parents=len(parents),
                        n_candidates_generated=n_generated,
                        n_candidates_screened=n_screened,
                        n_relaxed=0,
                        n_unique_motifs=0,
                        n_unique_basins=0,
                        retained=(),
                        ensemble=None,
                    )
                )
                break

            motif_keys, motif_ids, basin_ids = classify_motifs_and_basins(
                relaxed_frames,
                relaxed_energies,
                self.n_clean_substrate,
                reference_substrate=self.clean_substrate,
                distinguish_inter_adsorbate_hbond=(
                    self.distinguish_inter_adsorbate_hbond
                ),
                tau_f=self.tau_f,
                tau_e=self.tau_e,
                linkage="medoid",
            )
            ens = boltzmann_ensemble(
                relaxed_energies,
                temperature=self.temperature,
                multiplicities=relaxed_mults,
                basin_ids=basin_ids,
            )

            # Pick lowest-energy representative per unique basin.
            e_arr = np.asarray(relaxed_energies, dtype=float)
            e_min = float(e_arr.min())
            n_basins = int(basin_ids.max()) + 1
            n_motifs = int(motif_ids.max()) + 1
            basin_reps: list[CoadsorptionCandidate] = []
            for bid in range(n_basins):
                members = np.flatnonzero(basin_ids == bid)
                best = int(members[int(np.argmin(e_arr[members]))])
                e_val = float(e_arr[best])
                if e_val - e_min > self.energy_window and len(basin_reps) >= 1:
                    continue
                basin_reps.append(
                    CoadsorptionCandidate(
                        atoms=relaxed_frames[best],
                        energy=e_val,
                        motif_key=motif_keys[best],
                        basin_id=bid,
                        label=relaxed_labels[best],
                        converged=relaxed_conv[best],
                        n_clean_substrate=self.n_clean_substrate,
                        adsorbate_groups=relaxed_groups[best],
                        multiplicity=relaxed_mults[best],
                        strain_energy=relaxed_strains[best],
                    )
                )
            basin_reps.sort(key=lambda c: c.energy)
            kept = tuple(basin_reps[: self.beam_width])
            stages.append(
                CoadsorptionStageResult(
                    stage=stage_idx,
                    n_parents=len(parents),
                    n_candidates_generated=n_generated,
                    n_candidates_screened=n_screened,
                    n_relaxed=len(relaxed_frames),
                    n_unique_motifs=n_motifs,
                    n_unique_basins=n_basins,
                    retained=kept,
                    ensemble=ens,
                )
            )
            parents = [
                (cand.atoms, cand.adsorbate_groups, cand.multiplicity)
                for cand in kept
            ]

        return CoadsorptionResult(
            clean_substrate=self.clean_substrate,
            stages=tuple(stages),
        )
