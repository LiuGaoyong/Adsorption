"""Process A: generators of adsorption configurations.

Two generators share the sites, the adsorbates and the budget:
:class:`AdsorptionConfigurationGenerator` enumerates the Cartesian product of
a direction grid, a rotation set and a distance array, and
:class:`RandomConfigurationGenerator` draws every candidate independently.
"""

from adsorption.generate.generator import AdsorptionConfigurationGenerator
from adsorption.generate.ladder import (
    LADDER_RUNGS,
    LadderLevel,
    LadderRung,
    coverage_radius_to_grid,
    ladder_rung,
    sampling_from_ladder,
)
from adsorption.generate.orientation import (
    OrientationShape,
    build_orientation,
    detect_shape,
)
from adsorption.geometry.poses import (
    SiteFrame,
    compute_site_frame,
    generate_adsorption_poses,
)
from adsorption.generate.random import RandomConfigurationGenerator
from adsorption.generate.sampling import (
    DEFAULT_D_CONTACT_SCALE,
    DEFAULT_D_MAX,
    DEFAULT_D_MAX_RADIUS_SCALE,
    DEFAULT_D_MIN,
    DEFAULT_D_MIN_RADIUS_SCALE,
    DEFAULT_HEMISPHERE,
    DEFAULT_N_D,
    DEFAULT_N_OA,
    DEFAULT_N_ROT,
    BoundAdsorbate,
    Sampling,
)

__all__ = [
    "AdsorptionConfigurationGenerator",
    "BoundAdsorbate",
    "DEFAULT_D_CONTACT_SCALE",
    "DEFAULT_D_MAX",
    "DEFAULT_D_MAX_RADIUS_SCALE",
    "DEFAULT_D_MIN",
    "DEFAULT_D_MIN_RADIUS_SCALE",
    "DEFAULT_HEMISPHERE",
    "DEFAULT_N_D",
    "DEFAULT_N_OA",
    "DEFAULT_N_ROT",
    "LADDER_RUNGS",
    "LadderLevel",
    "LadderRung",
    "RandomConfigurationGenerator",
    "Sampling",
    "SiteFrame",
    "OrientationShape",
    "build_orientation",
    "compute_site_frame",
    "coverage_radius_to_grid",
    "detect_shape",
    "generate_adsorption_poses",
    "ladder_rung",
    "sampling_from_ladder",
]
