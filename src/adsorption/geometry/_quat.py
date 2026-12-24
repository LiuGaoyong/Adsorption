"""Array API compatible version of quaternion operations."""

from __future__ import annotations

from typing import Any

import numpy as np


def _namespace(*arrays: Any) -> Any:
    """Return ``numpy`` for plain NumPy inputs, else resolve via Array API."""
    if all(isinstance(array, np.ndarray) for array in arrays):
        return np
    from graphatoms.arrayapi import get_namespace  # noqa: PLC0415

    return get_namespace(*arrays)


def quaternion_apply(quaternion: Any, point: Any) -> Any:
    """Apply the rotation given by a quaternion to a 3D point.

    Usual array API rules for broadcasting apply.

    Args:
        quaternion: Array of quaternions, real part first, of shape (..., 4).
        point: Array of 3D points of shape (..., 3).

    Returns:
        Array of rotated points of shape (..., 3).
    """
    xp: Any = _namespace(quaternion, point)

    if point.shape[-1] != 3:
        raise ValueError(f"Points are not in 3D, {point.shape}.")

    real_parts = xp.zeros(
        tuple(int(d) for d in point.shape[:-1]) + (1,),
        dtype=point.dtype,
        device=point.device,
    )
    point_as_quaternion = xp.concat((real_parts, point), axis=-1)
    out = quaternion_raw_multiply(
        quaternion_raw_multiply(quaternion, point_as_quaternion),
        quaternion_invert(quaternion),
    )
    return out[..., 1:]


def standardize_quaternion(quaternions: Any) -> Any:
    """Convert a unit quaternion to a standard form.

    i.e. get one in which the real part is non negative.

    Args:
        quaternions: Quaternions with real part first,
            as array of shape (..., 4).

    Returns:
        Standardized quaternions as array of shape (..., 4).
    """
    xp: Any = _namespace(quaternions)
    return xp.where(quaternions[..., 0:1] < 0, -quaternions, quaternions)


def quaternion_invert(quaternion: Any) -> Any:
    """Given a quaternion representing rotation.

    i.e. get the quaternion representing its inverse.

    Args:
        quaternion: Quaternions as array of shape (..., 4), with real part
            first, which must be versors (unit quaternions).

    Returns:
        The inverse, an array of quaternions of shape (..., 4).
    """
    xp: Any = _namespace(quaternion)
    scaling = xp.asarray([1, -1, -1, -1], device=quaternion.device)
    return quaternion * scaling


def quaternion_raw_multiply(a: Any, b: Any) -> Any:
    """Multiply two quaternions.

    Usual array API rules for broadcasting apply.

    Args:
        a: Quaternions as array of shape (..., 4), real part first.
        b: Quaternions as array of shape (..., 4), real part first.

    Returns:
        The product of a and b, an array of quaternions shape (..., 4).
    """
    xp: Any = _namespace(a, b)

    aw, ax, ay, az = xp.unstack(a, axis=-1)
    bw, bx, by, bz = xp.unstack(b, axis=-1)
    ow = aw * bw - ax * bx - ay * by - az * bz
    ox = aw * bx + ax * bw + ay * bz - az * by
    oy = aw * by - ax * bz + ay * bw + az * bx
    oz = aw * bz + ax * by - ay * bx + az * bw
    return xp.stack((ow, ox, oy, oz), axis=-1)


def random_quaternions(
    n: int,
    *,
    xp: Any | None = None,
    rng: np.random.Generator | None = None,
) -> Any:
    """Generate Haar-uniform random quaternions representing rotations.

    i.e. versors with nonnegative real part. Normalised standard Gaussian
    four-vectors are uniform on the unit 3-sphere ``S^3`` and therefore
    induce the Haar measure on ``SO(3)``.

    Args:
        n: Number of quaternions in a batch to return.
        xp: Array namespace (optional, uses numpy if not provided).
        rng: Optional ``numpy.random.Generator``; a fresh one when ``None``.

    Returns:
        Quaternions as array of shape (N, 4).
    """
    ns: Any = np if xp is None else xp

    generator = np.random.default_rng() if rng is None else rng
    o = generator.standard_normal((int(n), 4)).astype(float, copy=False)
    norms = np.linalg.norm(o, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    o = o / norms
    o[o[:, 0] < 0] *= -1.0
    return ns.asarray(o, dtype=float)


def _copysign(a: Any, b: Any) -> Any:
    """Return an array where each element has the absolute value.

    taken from the corresponding element of a, with sign taken from
    the corresponding element of b. This is like the standard copysign
    floating-point operation, but is not careful about negative 0 and NaN.

    Args:
        a: source array.
        b: array whose signs will be used, of the same shape as a.

    Returns:
        Array of the same shape as a with the signs of b.
    """
    xp: Any = _namespace(a, b)

    signs_differ = (a < 0) != (b < 0)
    return xp.where(signs_differ, -a, a)

