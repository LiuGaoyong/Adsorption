"""Independent random placement: the stochastic counterpart of the product.

:class:`~adsorption.generate.generator.AdsorptionConfigurationGenerator`
enumerates the Cartesian product of a direction grid, a rotation set and a
distance array. :class:`RandomConfigurationGenerator` draws every candidate
on its own instead:

* the approach direction is a uniform random unit vector (a normalized
  Gaussian triple), reflected into the outward hemisphere of the site when
  the protocol restricts the directions to it;
* the orientation is a Haar-uniform random unit quaternion (a normalized
  Gaussian quadruple); a single atom has none;
* the anchor distance is uniform between the two ends of the distance array
  the product would use for the same site and adsorbate.

Nothing else differs. The sites, the adsorbates, the anchor and the number
of candidates of every ``(conformer, site)`` component are those of the
product generator with the same protocol, so the two generators spend the
same budget component by component.

The draws are reproducible. Each component has three streams seeded with
``(seed, conformer, site, stream)``; candidate ``m`` of a component uses row
``m`` of each stream. A candidate is therefore a pure function of the seed
and its index, any partition of the index range gives the same structures,
and the first ``n`` draws of a component do not depend on how many follow.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from adsorption.base import Trial
from adsorption.generate.generator import AdsorptionConfigurationGenerator
from adsorption.geometry.quaternion import apply_quaternion
from adsorption.geometry.rotation_sets import FixedRotation

__all__ = ["RandomConfigurationGenerator"]

_IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])

_BLOCK = 256
"""Draws are made in whole blocks so that a prefix never depends on the
number of candidates requested."""


def _unit_rows(
    seed: tuple[int, ...],
    count: int,
    width: int,
) -> np.ndarray:
    """Return ``count`` uniform random unit vectors of ``width`` components.

    The vectors are normalized Gaussian tuples, which is uniform on the
    sphere for ``width = 3`` and Haar-uniform on the unit quaternions for
    ``width = 4``.
    """
    rounded = -(-int(count) // _BLOCK) * _BLOCK
    rows = np.random.default_rng(seed).normal(size=(rounded, int(width)))
    rows = rows[: int(count)]
    return rows / np.linalg.norm(rows, axis=1)[:, None]


def _uniform(seed: tuple[int, ...], count: int) -> np.ndarray:
    """Return ``count`` uniform random numbers in ``[0, 1)``."""
    rounded = -(-int(count) // _BLOCK) * _BLOCK
    return np.random.default_rng(seed).random(rounded)[: int(count)]


@dataclass
class _DrawStream:
    """Sequential block cursor over the three RNG streams of a component."""

    key: tuple[int, int, int]
    hemisphere: bool
    normal: np.ndarray | None
    fixed_orientation: bool
    low: float
    high: float
    adaptive: bool
    directions_rng: Any = None
    quaternions_rng: Any = None
    distances_rng: Any = None
    block_id: int = -1
    directions: np.ndarray | None = None
    quaternions: np.ndarray | None = None
    fractions: np.ndarray | None = None

    def _skip_blocks(self, block_id: int) -> None:
        self.directions_rng = np.random.default_rng((*self.key, 0))
        self.quaternions_rng = (
            None
            if self.fixed_orientation
            else np.random.default_rng((*self.key, 1))
        )
        self.distances_rng = np.random.default_rng((*self.key, 2))
        skip = int(block_id) * _BLOCK
        while skip > 0:
            step = min(skip, 65536)
            self.directions_rng.normal(size=(step, 3))
            if self.quaternions_rng is not None:
                self.quaternions_rng.normal(size=(step, 4))
            self.distances_rng.random(step)
            skip -= step

    def _fill_block(self, block_id: int) -> None:
        if self.directions_rng is None:
            self._skip_blocks(0)
        elif block_id != self.block_id + 1:
            self._skip_blocks(block_id)
        assert self.directions_rng is not None
        assert self.distances_rng is not None
        directions = self.directions_rng.normal(size=(_BLOCK, 3))
        directions = directions / np.linalg.norm(directions, axis=1)[:, None]
        if self.hemisphere and self.normal is not None:
            directions[directions @ self.normal < 0.0] *= -1.0
        if self.fixed_orientation:
            quaternions = np.tile(_IDENTITY, (_BLOCK, 1))
        else:
            assert self.quaternions_rng is not None
            quaternions = self.quaternions_rng.normal(size=(_BLOCK, 4))
            quaternions = quaternions / np.linalg.norm(
                quaternions, axis=1
            )[:, None]
            quaternions[quaternions[:, 0] < 0.0] *= -1.0
        fractions = self.distances_rng.random(_BLOCK)
        self.block_id = int(block_id)
        self.directions = directions
        self.quaternions = quaternions
        self.fractions = fractions

    def row(self, draw: int) -> tuple[np.ndarray, np.ndarray, float]:
        """Return ``(direction, quaternion, fraction)`` for one draw."""
        block_id = int(draw) // _BLOCK
        if block_id != self.block_id:
            self._fill_block(block_id)
        offset = int(draw) % _BLOCK
        assert self.directions is not None
        assert self.quaternions is not None
        assert self.fractions is not None
        direction = self.directions[offset]
        quaternion = self.quaternions[offset]
        fraction = float(self.fractions[offset])
        if self.adaptive:
            return direction, quaternion, fraction
        return (
            direction,
            quaternion,
            self.low + (self.high - self.low) * fraction,
        )


class RandomConfigurationGenerator(AdsorptionConfigurationGenerator):
    """Draw every trial configuration independently at random.

    The constructor takes the arguments of
    :class:`AdsorptionConfigurationGenerator` plus a seed. The grid sizes
    only set the number of candidates of each component,
    ``n_oa * n_rot * n_d`` as realised by the product generator; no grid
    point is used.

    Attributes:
        seed: Seed of the random streams.
    """

    _supports_batch_coords: bool = False

    def __init__(self, *args: Any, seed: int = 0, **kwargs: Any) -> None:
        """Build the component table and store the seed.

        Args:
            *args: Positional arguments of the product generator.
            seed: Non-negative seed of the random streams.
            **kwargs: Keyword arguments of the product generator.

        Raises:
            ValueError: If the seed is negative.
        """
        if int(seed) < 0:
            raise ValueError(f"seed must not be negative, got {seed}.")
        super().__init__(*args, **kwargs)
        self.seed = int(seed)
        self._draws: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._streams: dict[int, _DrawStream] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Drop cached random draws so pickling stays small for workers."""
        state = dict(super().__getstate__())
        state["_draws"] = {}
        state["_streams"] = {}
        return state

    def _stream(self, position: int) -> _DrawStream:
        """Return (and remember) the block cursor of one component."""
        stream = self._streams.get(position)
        if stream is None:
            component = self._components[position]
            bound = component.adsorbate
            key = (
                self.seed,
                int(component.conformer),
                int(component.site_index),
            )
            normal = (
                np.asarray(component.site.normal, dtype=float)
                if self.sampling.hemisphere
                else None
            )
            low = float(np.min(bound.distances))
            high = float(np.max(bound.distances))
            stream = _DrawStream(
                key=key,
                hemisphere=bool(self.sampling.hemisphere),
                normal=normal,
                fixed_orientation=isinstance(
                    bound.orientation, FixedRotation
                ),
                low=low,
                high=high,
                adaptive=bool(bound.adaptive),
            )
            self._streams[position] = stream
        return stream

    def _draw_row(
        self, position: int, draw: int
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return ``(direction, quaternion, distance)`` of one draw."""
        direction, quaternion, value = self._stream(position).row(draw)
        return direction, quaternion, float(value)

    def _component_draws(
        self,
        position: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the directions, quaternions and distances of a component.

        Args:
            position: Position of the component in the component table.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Unit directions
            ``(n, 3)``, unit quaternions ``(n, 4)`` in ``(w, x, y, z)``
            order and distances ``(n,)``, one row per candidate.
        """
        cached = self._draws.get(position)
        if cached is not None:
            return cached
        component = self._components[position]
        count = component.n_candidates
        key = (self.seed, int(component.conformer), int(component.site_index))

        directions = _unit_rows((*key, 0), count, 3)
        if self.sampling.hemisphere:
            normal = np.asarray(component.site.normal, dtype=float)
            inward = directions @ normal < 0.0
            directions[inward] *= -1.0

        bound = component.adsorbate
        if isinstance(bound.orientation, FixedRotation):
            quaternions = np.tile(_IDENTITY, (count, 1))
        else:
            quaternions = _unit_rows((*key, 1), count, 4)
            quaternions[quaternions[:, 0] < 0.0] *= -1.0

        low = float(np.min(bound.distances))
        high = float(np.max(bound.distances))
        fractions = _uniform((*key, 2), count)
        # The adaptive ends depend on the draw itself, so the fraction is kept
        # and mapped onto [d_lo, d_hi] when the trial is built.
        distances = (
            fractions if bound.adaptive else low + (high - low) * fractions
        )

        draws = (directions, quaternions, distances)
        self._draws[position] = draws
        return draws

    def _build(
        self,
        position: int,
        i: int,
        j: int,
        k: int,
        index: int,
    ) -> Trial:
        """Build one trial from the random draw of its local index.

        ``(i, j, k)`` are only the mixed-radix digits of the local index;
        they select no grid point here.
        """
        component = self._components[position]
        bound = component.adsorbate
        draw = ((i - 1) * component.n_rot + (j - 1)) * component.n_d + (k - 1)
        direction, quaternion, distance = self._draw_row(position, draw)

        relative = (
            np.asarray(bound.rigid.atoms.positions, dtype=float)
            - bound.rigid.anchor.position
        )
        body = apply_quaternion(quaternion, relative)
        adaptive: dict[str, Any] = {}
        if bound.adaptive:
            lows, high, blocked = self._adaptive_ends(
                position, direction[None, :], body
            )
            low = float(lows[0])
            # In adaptive mode ``_draw_row`` returns the [0, 1) fraction.
            distance = low + max(high - low, 0.0) * float(distance)
            adaptive = {
                "d_mode": "adaptive",
                "d_lo": low,
                "d_hi": float(high),
                "blocked": bool(blocked[0]),
            }
        target = np.asarray(component.site.center, dtype=float) + (
            distance * direction
        )
        n_substrate = len(self.substrate)
        structure = self._clone_with_adsorbate(
            self._template(position), n_substrate, target + body
        )
        meta: dict[str, Any] = {
            **self._static_meta(position),
            "sampling": "random",
            "seed": self.seed,
            "draw": int(draw),
            "direction": [float(value) for value in direction],
            "quaternion": [float(value) for value in quaternion],
            "distance": distance,
            "n_component": int(component.n_candidates),
            **adaptive,
        }
        return Trial(
            atoms=structure,
            index=int(index),
            n_total=self.n_candidates,
            meta=meta,
        )

    def signature(self) -> Mapping[str, Any]:
        """Return the parameters that identify this generator.

        Returns:
            Mapping[str, Any]: The signature of the product generator (which
            fixes the sites, the adsorbates and the per-component counts)
            with the placement kind and the seed.
        """
        signature = dict(super().signature())
        signature["placement"] = {
            "kind": "random",
            "seed": self.seed,
            "direction": "uniform unit vector"
            + (", outward hemisphere" if self.sampling.hemisphere else ""),
            "orientation": "Haar-uniform unit quaternion",
            "distance": (
                "uniform between the adaptive ends of the drawn direction "
                "and orientation"
                if self.sampling.adaptive
                else "uniform between the ends of the distance array"
            ),
        }
        return signature
