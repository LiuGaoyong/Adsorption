"""Adsorption: geometric pre-screening of adsorption configurations."""

from adsorption.generate.adsorbate import (
    AdsorbateSource,
    ETKDGEnsemble,
    ExplicitEnsemble,
    RigidAdsorbate,
    RotamerEnsemble,
    SingleAdsorbate,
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
from adsorption.dedup import BasinDeduplicator, TrialDeduplicator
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
    "GeometricTolerance",
    "GeometricToleranceMixin",
]

_SYSTEM_EXPORTS = frozenset({"GeometricTolerance", "GeometricToleranceMixin"})


def __getattr__(name: str) -> object:
    """Import the GraphAtoms-backed system module only when it is used."""
    if name in _SYSTEM_EXPORTS:
        from adsorption import system  # noqa: PLC0415

        return getattr(system, name)
    raise AttributeError(f"module 'adsorption' has no attribute {name!r}")
