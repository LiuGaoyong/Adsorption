"""Deprecated alias of :mod:`adsorption.geometry.site_sources`."""

import warnings

from adsorption.geometry.site_sources import *  # noqa: F403
from adsorption.geometry.site_sources import (  # noqa: F401
    AutoSites,
    ExplicitSites,
    GraphAtomsSites,
    ResolvedSites,
    SiteSelection,
    SiteSource,
    SiteSpec,
    TopLayerSites,
    __all__,
    _all_cores,
    _digest_cores,
    _environment_key,
    _graphatoms_system,
    _normalize_cores,
    _unique_cores,
)

warnings.warn(
    "adsorption.geometry.sites is deprecated; "
    "import from adsorption.geometry.site_sources instead.",
    DeprecationWarning,
    stacklevel=2,
)
