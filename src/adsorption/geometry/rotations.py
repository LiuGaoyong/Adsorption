"""Deprecated alias of :mod:`adsorption.geometry.rotation_sets`."""

import warnings

from adsorption.geometry.rotation_sets import *  # noqa: F403
from adsorption.geometry.rotation_sets import (  # noqa: F401
    _ANTIPARALLEL_TOL,
    DirectionRollSet,
    FixedRotation,
    RotationSet,
    ShortestArcSet,
    __all__,
    _shortest_arc_quaternions,
)

warnings.warn(
    "adsorption.geometry.rotations is deprecated; "
    "import from adsorption.geometry.rotation_sets instead.",
    DeprecationWarning,
    stacklevel=2,
)
