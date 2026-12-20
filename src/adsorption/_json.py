"""Shared strict-JSON conversion helper for NumPy, Path and float values."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np

__all__ = ["to_jsonable"]


def to_jsonable(
    value: Any,
    *,
    non_finite: Literal["str", "none"] = "str",
) -> Any:
    """Convert NumPy scalars/arrays, paths and non-finite floats for JSON.

    Args:
        value: Arbitrary nested Python/NumPy value.
        non_finite: How to encode ``NaN`` / ``Inf`` floats: ``"str"`` turns
            them into ``"nan"``/``"inf"`` strings, ``"none"`` turns them
            into JSON ``null``.

    Returns:
        Any: A strict JSON-serialisable value.
    """
    if isinstance(value, Mapping):
        return {
            str(key): to_jsonable(item, non_finite=non_finite)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item, non_finite=non_finite) for item in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist(), non_finite=non_finite)
    if isinstance(value, np.generic):
        return to_jsonable(value.item(), non_finite=non_finite)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None if non_finite == "none" else str(value)
    return value
