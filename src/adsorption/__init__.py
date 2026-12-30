"""Adsorption: geometric pre-screening of adsorption configurations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    __version__: str
    from adsorption.analysis.basins import classify_motifs_and_basins
    from adsorption.analysis.ensemble import (
        BoltzmannEnsembleResult,
        boltzmann_ensemble,
        ensemble_from_structures,
    )
    from adsorption.base import (
        AdsorptionConfigurationFilterABC,
        AdsorptionConfigurationGeneratorABC,
        FilterStage,
        Trial,
        Verdict,
    )
    from adsorption.base.pipeline import (
        AdsorptionConfigurationPipeline,
        Record,
    )
    from adsorption.coadsorption import (
        CoadsorptionCandidate,
        CoadsorptionResult,
        CoadsorptionStageResult,
        SequentialAdsorptionRunner,
    )
    from adsorption.dedup import (
        BasinDeduplicator,
        TrialDeduplicator,
        bliss_key,
        local_bliss_key,
    )
    from adsorption.filters import (
        AdsorbateStrainFilter,
        EnergyFilter,
        GeometryFilter,
        LennardJonesEnergyFilter,
        LennardJonesScreenFilter,
        OptimizedEnergyFilter,
    )
    from adsorption.generate import (
        LADDER_RUNGS,
        AdsorptionConfigurationGenerator,
        BoundAdsorbate,
        LadderRung,
        RandomConfigurationGenerator,
        Sampling,
        coverage_radius_to_grid,
        ladder_rung,
        sampling_from_ladder,
    )
    from adsorption.generate.adsorbate import (
        AdsorbateSource,
        ETKDGEnsemble,
        ExplicitEnsemble,
        RigidAdsorbate,
        RotamerEnsemble,
        SingleAdsorbate,
    )
    from adsorption.geometry import (
        AutoSites,
        ExplicitSites,
        GraphAtomsSites,
        ResolvedSites,
        SiteSelection,
        SiteSource,
        SiteSpec,
        TopLayerSites,
        WardSiteSelection,
    )
    from adsorption.mc_bridge import AdsorptionPoseProposal
    from adsorption.system import GeometricTolerance, GeometricToleranceMixin

__all__ = [
    "__version__",
    "AdsorbateSource",
    "AdsorbateStrainFilter",
    "AdsorptionConfigurationFilterABC",
    "AdsorptionConfigurationGenerator",
    "AdsorptionConfigurationGeneratorABC",
    "AdsorptionConfigurationPipeline",
    "AdsorptionPoseProposal",
    "AutoSites",
    "BasinDeduplicator",
    "BoltzmannEnsembleResult",
    "BoundAdsorbate",
    "CoadsorptionCandidate",
    "CoadsorptionResult",
    "CoadsorptionStageResult",
    "ETKDGEnsemble",
    "EnergyFilter",
    "ExplicitEnsemble",
    "ExplicitSites",
    "FilterStage",
    "GeometryFilter",
    "GraphAtomsSites",
    "LADDER_RUNGS",
    "LadderRung",
    "LennardJonesEnergyFilter",
    "LennardJonesScreenFilter",
    "OptimizedEnergyFilter",
    "RandomConfigurationGenerator",
    "Record",
    "ResolvedSites",
    "RigidAdsorbate",
    "RotamerEnsemble",
    "Sampling",
    "SequentialAdsorptionRunner",
    "SingleAdsorbate",
    "SiteSelection",
    "SiteSource",
    "SiteSpec",
    "TopLayerSites",
    "Trial",
    "TrialDeduplicator",
    "Verdict",
    "WardSiteSelection",
    "bliss_key",
    "boltzmann_ensemble",
    "classify_motifs_and_basins",
    "coverage_radius_to_grid",
    "ensemble_from_structures",
    "ladder_rung",
    "local_bliss_key",
    "sampling_from_ladder",
    "GeometricTolerance",
    "GeometricToleranceMixin",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "AdsorbateSource": ("adsorption.generate.adsorbate", "AdsorbateSource"),
    "AdsorbateStrainFilter": (
        "adsorption.filters.strain",
        "AdsorbateStrainFilter",
    ),
    "AdsorptionConfigurationFilterABC": (
        "adsorption.base",
        "AdsorptionConfigurationFilterABC",
    ),
    "AdsorptionConfigurationGenerator": (
        "adsorption.generate",
        "AdsorptionConfigurationGenerator",
    ),
    "AdsorptionConfigurationGeneratorABC": (
        "adsorption.base",
        "AdsorptionConfigurationGeneratorABC",
    ),
    "AdsorptionConfigurationPipeline": (
        "adsorption.base.pipeline",
        "AdsorptionConfigurationPipeline",
    ),
    "AdsorptionPoseProposal": (
        "adsorption.mc_bridge",
        "AdsorptionPoseProposal",
    ),
    "AutoSites": ("adsorption.geometry", "AutoSites"),
    "BasinDeduplicator": ("adsorption.dedup", "BasinDeduplicator"),
    "BoltzmannEnsembleResult": (
        "adsorption.analysis.ensemble",
        "BoltzmannEnsembleResult",
    ),
    "BoundAdsorbate": ("adsorption.generate", "BoundAdsorbate"),
    "CoadsorptionCandidate": (
        "adsorption.coadsorption",
        "CoadsorptionCandidate",
    ),
    "CoadsorptionResult": (
        "adsorption.coadsorption",
        "CoadsorptionResult",
    ),
    "CoadsorptionStageResult": (
        "adsorption.coadsorption",
        "CoadsorptionStageResult",
    ),
    "ETKDGEnsemble": ("adsorption.generate.adsorbate", "ETKDGEnsemble"),
    "EnergyFilter": ("adsorption.filters", "EnergyFilter"),
    "ExplicitEnsemble": ("adsorption.generate.adsorbate", "ExplicitEnsemble"),
    "ExplicitSites": ("adsorption.geometry", "ExplicitSites"),
    "FilterStage": ("adsorption.base", "FilterStage"),
    "GeometryFilter": ("adsorption.filters", "GeometryFilter"),
    "GraphAtomsSites": ("adsorption.geometry", "GraphAtomsSites"),
    "LADDER_RUNGS": ("adsorption.generate.ladder", "LADDER_RUNGS"),
    "LadderRung": ("adsorption.generate.ladder", "LadderRung"),
    "LennardJonesEnergyFilter": (
        "adsorption.filters",
        "LennardJonesEnergyFilter",
    ),
    "LennardJonesScreenFilter": (
        "adsorption.filters",
        "LennardJonesScreenFilter",
    ),
    "OptimizedEnergyFilter": ("adsorption.filters", "OptimizedEnergyFilter"),
    "RandomConfigurationGenerator": (
        "adsorption.generate",
        "RandomConfigurationGenerator",
    ),
    "Record": ("adsorption.base.pipeline", "Record"),
    "ResolvedSites": ("adsorption.geometry", "ResolvedSites"),
    "RigidAdsorbate": ("adsorption.generate.adsorbate", "RigidAdsorbate"),
    "RotamerEnsemble": ("adsorption.generate.adsorbate", "RotamerEnsemble"),
    "Sampling": ("adsorption.generate", "Sampling"),
    "SequentialAdsorptionRunner": (
        "adsorption.coadsorption",
        "SequentialAdsorptionRunner",
    ),
    "SingleAdsorbate": ("adsorption.generate.adsorbate", "SingleAdsorbate"),
    "SiteSelection": ("adsorption.geometry", "SiteSelection"),
    "SiteSource": ("adsorption.geometry", "SiteSource"),
    "SiteSpec": ("adsorption.geometry", "SiteSpec"),
    "TopLayerSites": ("adsorption.geometry", "TopLayerSites"),
    "Trial": ("adsorption.base", "Trial"),
    "TrialDeduplicator": ("adsorption.dedup", "TrialDeduplicator"),
    "Verdict": ("adsorption.base", "Verdict"),
    "WardSiteSelection": ("adsorption.geometry", "WardSiteSelection"),
    "bliss_key": ("adsorption.dedup", "bliss_key"),
    "boltzmann_ensemble": (
        "adsorption.analysis.ensemble",
        "boltzmann_ensemble",
    ),
    "classify_motifs_and_basins": (
        "adsorption.analysis.basins",
        "classify_motifs_and_basins",
    ),
    "coverage_radius_to_grid": (
        "adsorption.generate.ladder",
        "coverage_radius_to_grid",
    ),
    "ensemble_from_structures": (
        "adsorption.analysis.ensemble",
        "ensemble_from_structures",
    ),
    "ladder_rung": ("adsorption.generate.ladder", "ladder_rung"),
    "local_bliss_key": ("adsorption.dedup", "local_bliss_key"),
    "sampling_from_ladder": (
        "adsorption.generate.ladder",
        "sampling_from_ladder",
    ),
    "GeometricTolerance": ("adsorption.system", "GeometricTolerance"),
    "GeometricToleranceMixin": (
        "adsorption.system",
        "GeometricToleranceMixin",
    ),
}


def __getattr__(name: str) -> Any:
    """Import exported symbols lazily so workers avoid heavy imports."""
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError, version

        try:
            value = version("adsorption")
        except PackageNotFoundError:
            value = "0.0.0"
        globals()[name] = value
        return value
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'adsorption' has no attribute {name!r}")
    module_name, attribute = target
    module = __import__(module_name, fromlist=[attribute])
    value = getattr(module, attribute)
    globals()[name] = value
    return value

