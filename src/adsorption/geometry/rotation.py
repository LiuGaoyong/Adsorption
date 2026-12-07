"""Deprecated alias of :mod:`adsorption.geometry.quaternion`."""

import warnings

from adsorption.geometry.quaternion import *  # noqa: F403
from adsorption.geometry.quaternion import (  # noqa: F401
    __all__,
    apply_quaternion,
    axis_angle_quaternion,
    quaternion_from_scipy,
    scipy_from_quaternion,
    shortest_arc_quaternion,
    unit_vector,
)

warnings.warn(
    "adsorption.geometry.rotation is deprecated; "
    "import from adsorption.geometry.quaternion instead.",
    DeprecationWarning,
    stacklevel=2,
)
