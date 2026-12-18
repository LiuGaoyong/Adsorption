"""Adsorption: geometric pre-screening of adsorption configurations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from adsorption.analysis.basins import classify_motifs_and_basins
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
    from adsorption.dedup import (
        BasinDeduplicator,
        TrialDeduplicator,
        bliss_key,
        local_bliss_key,
    )
    from adsorption.filters import (
        EnergyFilter,
        GeometryFilter,
        LennardJonesEnergyFilter,
        LennardJonesScreenFilter,
        OptimizedEnergyFilter,
    )
    from adsorption.generate import (
        AdsorptionConfigurationGenerator,
        BoundAdsorbate,
        RandomConfigurationGenerator,
        Sampling,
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
    )
    from adsorption.system import GeometricTolerance, GeometricToleranceMixin

__all__ = [
    "AdsorbateSource",
    "AdsorptionConfigurationFilterABC",
    "AdsorptionConfigurationGenerator",
    "AdsorptionConfigurationGeneratorABC",
    "AdsorptionConfigurationPipeline",
    "AutoSites",
    "BasinDeduplicator",
    "BoundAdsorbate",
    "ETKDGEnsemble",
    "EnergyFilter",
    "ExplicitEnsemble",
    "ExplicitSites",
    "FilterStage",
    "GeometryFilter",
    "GraphAtomsSites",
    "LennardJonesEnergyFilter",
    "LennardJonesScreenFilter",
    "OptimizedEnergyFilter",
    "RandomConfigurationGenerator",
    "Record",
    "ResolvedSites",
    "RigidAdsorbate",
    "RotamerEnsemble",
    "Sampling",
    "SingleAdsorbate",
    "SiteSelection",
    "SiteSource",
    "SiteSpec",
    "TopLayerSites",
    "Trial",
    "TrialDeduplicator",
    "Verdict",
    "bliss_key",
    "classify_motifs_and_basins",
    "local_bliss_key",
    "GeometricTolerance",
    "GeometricToleranceMixin",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "AdsorbateSource": ("adsorption.generate.adsorbate", "AdsorbateSource"),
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
    "AutoSites": ("adsorption.geometry", "AutoSites"),
    "BasinDeduplicator": ("adsorption.dedup", "BasinDeduplicator"),
    "BoundAdsorbate": ("adsorption.generate", "BoundAdsorbate"),
    "ETKDGEnsemble": ("adsorption.generate.adsorbate", "ETKDGEnsemble"),
    "EnergyFilter": ("adsorption.filters", "EnergyFilter"),
    "ExplicitEnsemble": ("adsorption.generate.adsorbate", "ExplicitEnsemble"),
    "ExplicitSites": ("adsorption.geometry", "ExplicitSites"),
    "FilterStage": ("adsorption.base", "FilterStage"),
    "GeometryFilter": ("adsorption.filters", "GeometryFilter"),
    "GraphAtomsSites": ("adsorption.geometry", "GraphAtomsSites"),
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
    "SingleAdsorbate": ("adsorption.generate.adsorbate", "SingleAdsorbate"),
    "SiteSelection": ("adsorption.geometry", "SiteSelection"),
    "SiteSource": ("adsorption.geometry", "SiteSource"),
    "SiteSpec": ("adsorption.geometry", "SiteSpec"),
    "TopLayerSites": ("adsorption.geometry", "TopLayerSites"),
    "Trial": ("adsorption.base", "Trial"),
    "TrialDeduplicator": ("adsorption.dedup", "TrialDeduplicator"),
    "Verdict": ("adsorption.base", "Verdict"),
    "bliss_key": ("adsorption.dedup", "bliss_key"),
    "classify_motifs_and_basins": (
        "adsorption.analysis.basins",
        "classify_motifs_and_basins",
    ),
    "local_bliss_key": ("adsorption.dedup", "local_bliss_key"),
    "GeometricTolerance": ("adsorption.system", "GeometricTolerance"),
    "GeometricToleranceMixin": (
        "adsorption.system",
        "GeometricToleranceMixin",
    ),
}


def __getattr__(name: str) -> Any:
    """Import exported symbols lazily so workers avoid heavy imports."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'adsorption' has no attribute {name!r}")
    module_name, attribute = target
    module = __import__(module_name, fromlist=[attribute])
    value = getattr(module, attribute)
    globals()[name] = value
    return value

