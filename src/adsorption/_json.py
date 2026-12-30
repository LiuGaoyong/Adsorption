"""Shared strict-JSON conversion helper for NumPy, Path and float values."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

__all__ = [
    "coerce_adsorbate_groups",
    "encode_adsorbate_groups",
    "to_jsonable",
]


def coerce_adsorbate_groups(
    raw: Any,
) -> tuple[tuple[int, ...], ...] | None:
    """Normalize ``adsorbate_groups`` from JSON, list, or ndarray form.

    Accepts ``None``, compact JSON strings (as stored in extended-XYZ headers
    so ragged co-adsorbate groups round-trip safely through ASE), sequences
    of index sequences, or 1D/2D NumPy integer arrays.

    Args:
        raw: Raw ``adsorbate_groups`` value or ``None``.

    Returns:
        tuple[tuple[int, ...], ...] | None: Normalized tuples of global atom
        indices, or ``None`` when ``raw`` is ``None`` or an empty string.
    """
    if raw is None:
        return None
    parsed: Any = raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        parsed = json.loads(text)
    if isinstance(parsed, np.ndarray):
        if parsed.ndim == 0:
            raise ValueError(
                f"adsorbate_groups scalar array is invalid: {raw!r}."
            )
        if parsed.ndim == 1:
            if parsed.size == 0:
                return ()
            return (tuple(int(i) for i in parsed.tolist()),)
        return tuple(
            tuple(int(i) for i in row.tolist()) for row in parsed
        )
    if isinstance(parsed, Sequence) and not isinstance(parsed, (bytes, str)):
        return tuple(tuple(int(i) for i in grp) for grp in parsed)
    raise TypeError(
        f"adsorbate_groups must be a sequence, ndarray, JSON string, or None; "
        f"got {type(raw).__name__}."
    )


def encode_adsorbate_groups(groups: Any) -> str:
    """Serialize ``adsorbate_groups`` as a compact JSON string for extxyz.

    Args:
        groups: Raw or normalized adsorbate index groups.

    Returns:
        str: Compact JSON representation safe for ``atoms.info`` in extxyz.
    """
    parsed = coerce_adsorbate_groups(groups)
    if parsed is None:
        return "[]"
    return json.dumps(
        [[int(i) for i in grp] for grp in parsed], separators=(",", ":")
    )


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
