"""Process B, geometric tier: the pairwise distance floor.

The floor of a pair is ``a_i + a_j`` with ``a_i = 0.5 * scale * sigma_i``,
i.e. ``r_min,ij = scale * sigma_ij`` with the Lorentz-Berthelot mixing
``sigma_ij = (sigma_i + sigma_j) / 2``. The criterion is
``r_ij >= a_i + a_j`` for every pair. The default ``scale`` is 1.0, so the
floor is the Lennard-Jones zero crossing ``sigma_ij``; the equilibrium
``2**(1/6) * sigma_ij`` lies above it. The coefficient is a screening floor,
not a bond length: severe overlaps are removed before any energy evaluation.
"""

from __future__ import annotations

import math
import threading
import warnings
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
from arrayff.models.pairwise.lj import KIM_LJ_PARAMETERS
from arrayff.neighbors import distance_pairs

from adsorption.base import (
    AdsorptionConfigurationFilterABC,
    Trial,
    Verdict,
)
from adsorption.geometry.mic import (
    PeriodicImageTree,
    displacements_mic,
    lattice_shifts,
    unwrap_mst,
)

__all__ = ["GeometryFilter", "cross_pairs"]

_IMAGE_CACHE_LIMIT = 8
"""Substrates whose image trees one filter keeps alive at a time."""

_PROCESS_IMAGE_CACHE: OrderedDict[
    tuple[bytes, bytes, bytes, float], _SubstrateImages
] = OrderedDict()
_PROCESS_IMAGE_CACHE_LOCK = threading.Lock()
_PROCESS_IMAGE_CACHE_LIMIT = 16
"""Process-wide bounded LRU of substrate image trees shared across chunks.

Cached ``_SubstrateImages`` / ``MICKDTree`` instances are strictly read-only
for query operations; ``_nz_shifts_cache`` is guarded by a dedicated lock so
cross-thread sharing remains safe.
"""

_ADS_FLOOR_CACHE_LIMIT = 16
"""Maximum adsorbate species floor matrices cached per filter instance."""

_SHIFT_BUCKET_SIZE = 0.5
"""Quantization step (Angstrom) for caching non-zero self-image shift sets."""

_LJ_EQUILIBRIUM = 2.0 ** (1.0 / 6.0)

_DENSE_PAIR_LIMIT = 200_000
"""Largest ``n_substrate * n_adsorbate`` evaluated as a dense matrix."""


def _cross_pairs(
    substrate: np.ndarray,
    adsorbate: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    cutoff: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the substrate-adsorbate pairs closer than ``cutoff``.

    The cross block is small (a few hundred to a few thousand pairs), so a
    dense minimum-image distance matrix is an order of magnitude cheaper
    than fitting a neighbour tree per trial. Only the closest image of each
    pair is reported, which is all the floor test needs. Blocks above
    ``_DENSE_PAIR_LIMIT`` fall back to :func:`arrayff.neighbors.distance_pairs`.

    Args:
        substrate: Substrate positions, shape ``(n, 3)``.
        adsorbate: Adsorbate positions, shape ``(m, 3)``.
        cell: ``(3, 3)`` cell matrix.
        pbc: ``(3,)`` periodic-axis mask.
        cutoff: Pair cutoff in Angstrom.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Substrate indices,
        adsorbate indices (both local to their block) and the distances.
    """
    n, m = len(substrate), len(adsorbate)
    if n * m > _DENSE_PAIR_LIMIT:
        # The sklearn backend expects at least as many points in ``p1`` as
        # in ``p2``; keep that order and swap the indices back afterwards.
        if n >= m:
            first, second, distance = distance_pairs(
                p1=substrate, p2=adsorbate, cell=cell, pbc=pbc,
                cutoff=cutoff, quantities="ijd",
            )
            left, right = first, second
        else:
            first, second, distance = distance_pairs(
                p1=adsorbate, p2=substrate, cell=cell, pbc=pbc,
                cutoff=cutoff, quantities="ijd",
            )
            left, right = second, first
        return (
            np.asarray(left, dtype=int),
            np.asarray(right, dtype=int),
            np.asarray(distance, dtype=float),
        )
    vectors = adsorbate[None, :, :] - substrate[:, None, :]
    vectors = displacements_mic(vectors, cell, pbc)
    distance = np.linalg.norm(vectors, axis=-1)
    left, right = np.nonzero(distance < cutoff)
    return left, right, distance[left, right]


cross_pairs = _cross_pairs


class _SubstrateImages:
    """A neighbour tree over the periodic images of one rigid substrate.

    The screening loop places thousands of adsorbates on the same substrate,
    so the substrate side of the cross block is built once: its atoms are
    wrapped into the cell, replicated over every lattice translation that can
    bring an image within ``cutoff`` of a wrapped point, and stored in a
    :class:`scipy.spatial.cKDTree`. A trial then only wraps its adsorbate and
    queries the tree; the minimum over the images of a pair is its exact
    minimum-image distance.
    """

    def __init__(
        self,
        substrate: np.ndarray,
        cell: np.ndarray,
        pbc: np.ndarray,
        cutoff: float,
    ) -> None:
        self._tree = PeriodicImageTree(substrate, cell, pbc, cutoff)
        self.cutoff = self._tree.cutoff
        self.n = self._tree.n
        self.periodic = self._tree.periodic
        self.cell = self._tree.cell
        self.inverse = self._tree.inverse
        self.axes = self._tree.axes
        self.owner = self._tree.owner
        self.tree = self._tree.tree
        if (
            self.periodic
            and self.inverse is not None
            and np.any(self.axes)
        ):
            heights = [
                1.0 / float(np.linalg.norm(self.inverse[:, ax]))
                for ax in range(3)
                if bool(self.axes[ax])
            ]
            self.min_periodic_height = float(min(heights))
        else:
            self.min_periodic_height = float("inf")
        self._nz_shifts_cache: dict[int, np.ndarray] = {}
        self._shifts_lock = threading.Lock()

    def nonzero_shifts(self, reach: float) -> np.ndarray:
        """Return cached non-zero periodic lattice shifts covering ``reach``."""
        if not self.periodic or self.cell is None:
            return np.empty((0, 3), dtype=float)
        bucket = max(1, int(math.ceil(float(reach) / _SHIFT_BUCKET_SIZE)))
        with self._shifts_lock:
            cached = self._nz_shifts_cache.get(bucket)
        if cached is not None:
            return cached
        all_shifts = lattice_shifts(
            self.cell,
            self.axes,
            bucket * _SHIFT_BUCKET_SIZE,
            inverse=self.inverse,
        )
        nz_mask = np.einsum("ij,ij->i", all_shifts, all_shifts) > 1e-12
        nz_shifts = all_shifts[nz_mask]
        with self._shifts_lock:
            if len(self._nz_shifts_cache) >= 8:
                self._nz_shifts_cache.clear()
            self._nz_shifts_cache[bucket] = nz_shifts
        return nz_shifts

    def wrap(self, positions: np.ndarray) -> np.ndarray:
        """Wrap positions into the cell along the periodic axes."""
        return self._tree.wrap(positions)

    def query_raw(
        self, adsorbate: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return raw image hits: substrate owner, adsorbate index, distance."""
        return self._tree.query_raw(adsorbate)

    def query(
        self, adsorbate: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the cross pairs closer than the cutoff.

        The pairs come sorted by substrate index, then adsorbate index, the
        order :func:`_cross_pairs` reports them in.
        """
        left, right, distance = self._tree.query_raw(adsorbate)
        if len(left) == 0:
            return left, right, distance
        n_ads = len(adsorbate)
        pair = left * n_ads + right
        order = np.lexsort((distance, pair))
        pair, distance = pair[order], distance[order]
        first = np.ones(len(pair), dtype=bool)
        first[1:] = pair[1:] != pair[:-1]
        pair, distance = pair[first], distance[first]
        return pair // n_ads, pair % n_ads, distance


class GeometryFilter(AdsorptionConfigurationFilterABC):
    """Reject adsorption configurations with pairs whose closest pair is below the pairwise floor.

    Attributes:
        sigma: Per-element Lennard-Jones sigma in Angstrom.
        scale: Coefficient of the default pair floor
            ``r_min,ij = scale * sigma_ij``.
        element_overrides: Per-element floor radii that replace ``a_i``.
        pair_overrides: Per-pair floors that replace ``a_i + a_j``.
        r_cut: Pair cutoff in Angstrom. When not given explicitly it defaults
            to ``1.05 * max floor`` and is narrowed per trial to the element
            pairs that occur, so pairs beyond it never enter the verdict.
    """  # noqa: E501

    def __init__(
        self,
        *,
        scale: float = 1.0,
        r_cut: float | None = None,
        element_overrides: Mapping[int, float] | None = None,
        pair_overrides: Mapping[tuple[int, int], float] | None = None,
        floor_check: Literal["warn", "error", "off"] = "warn",
        sigma: Mapping[int, float] | None = None,
        record_key: bool = False,
        key_cutoff: float = 5.0,
        **kw: Any,
    ) -> None:
        """Store the parameter table and verify the internal bound.

        Args:
            sigma: Per-element Lennard-Jones sigma in Angstrom.
            scale: Coefficient of the default pair floor
                ``r_min,ij = scale * sigma_ij``.
            element_overrides: Per-element floor radii.
            pair_overrides: Per-pair floors, keyed by sorted atomic numbers.
            r_cut: Pair cutoff. Defaults to ``1.05 * max floor``.
            floor_check: How to react when a floor exceeds the Lennard-Jones
                equilibrium ``2**(1/6) * sigma_ij``.
            record_key: Whether to store the canonical key of an accepted
                trial in ``trial.meta``.
            key_cutoff: Neighbor cutoff of that key, in Angstrom.
            kw: Unused arguments.

        Raises:
            ValueError: If the table or a threshold is invalid.
        """
        super().__init__(record_key=record_key, key_cutoff=key_cutoff)
        if sigma is None:
            from ase.data import covalent_radii as cov_r  # noqa: PLC0415

            sigma = {i: KIM_LJ_PARAMETERS[i][2] for i in KIM_LJ_PARAMETERS}
            for z in range(1, len(cov_r)):
                if z not in sigma and float(cov_r[z]) > 0.0:
                    sigma[z] = 2.0 * float(cov_r[z])
        if not sigma:
            raise ValueError("sigma must not be empty.")
        values = {int(key): float(value) for key, value in sigma.items()}
        for number, value in values.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"sigma[{number}] must be positive, got {value}."
                )
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"scale must be positive, got {scale}.")

        half = 0.5 * float(scale)
        floors = {number: half * value for number, value in values.items()}
        if element_overrides:
            for number, value in element_overrides.items():
                if not np.isfinite(value) or value <= 0.0:
                    raise ValueError(
                        f"element_overrides[{number}] must be positive."
                    )
                floors[int(number)] = float(value)
        pairs: dict[tuple[int, int], float] = {}
        if pair_overrides:
            for key, value in pair_overrides.items():
                left, right = int(key[0]), int(key[1])
                if not np.isfinite(value) or value <= 0.0:
                    raise ValueError(f"pair_overrides[{key}] must be positive.")
                pairs[(min(left, right), max(left, right))] = float(value)

        self.sigma = values
        self.scale = float(scale)
        self.element_overrides = {
            int(key): float(value)
            for key, value in (element_overrides or {}).items()
        }
        self.pair_overrides = pairs
        self._floors = floors
        self._floor_matrix = self._build_floor_matrix()
        self._explicit_r_cut = r_cut is not None
        self._r_cut_cache: dict[tuple[bytes, bytes], float] = {}
        if r_cut is None:
            r_cut = 1.05 * float(np.nanmax(self._floor_matrix))
        if not np.isfinite(r_cut) or r_cut <= 0.0:
            raise ValueError(f"r_cut must be positive, got {r_cut}.")
        self.r_cut = float(r_cut)
        self._images_cache: dict[
            tuple[bytes, bytes, bytes, float], _SubstrateImages
        ] = {}
        self._check_bound(floor_check)

    def _build_floor_matrix(self) -> np.ndarray:
        """Return the ``(Zmax + 1, Zmax + 1)`` table of pairwise floors.

        Entries of elements without a sigma or an override are ``NaN``; the
        pair overrides are written on top of the ``a_i + a_j`` sums.
        """
        numbers = set(self._floors)
        for left, right in self.pair_overrides:
            numbers.update((left, right))
        size = max(numbers) + 1
        radii = np.full(size, np.nan, dtype=float)
        for number, value in self._floors.items():
            radii[number] = value
        matrix = radii[:, None] + radii[None, :]
        for (left, right), value in self.pair_overrides.items():
            matrix[left, right] = value
            matrix[right, left] = value
        return matrix

    def _floor(self, left: int, right: int) -> float:
        """Return the floor of one atomic-number pair.

        Args:
            left: Atomic number of the first atom.
            right: Atomic number of the second atom.

        Returns:
            float: The pairwise floor in Angstrom.

        Raises:
            KeyError: If an element has no sigma and no override.
        """
        key = (min(int(left), int(right)), max(int(left), int(right)))
        if key in self.pair_overrides:
            return self.pair_overrides[key]
        try:
            return self._floors[int(left)] + self._floors[int(right)]
        except KeyError as error:
            raise KeyError(
                f"No sigma or element override for Z={error.args[0]}."
            ) from error

    def _check_bound(self, mode: str) -> None:
        """Check that no floor exceeds the Lennard-Jones equilibrium.

        Args:
            mode: ``"warn"``, ``"error"`` or ``"off"``.

        Raises:
            ValueError: If ``mode`` is ``"error"`` and a floor is too large.
        """
        if mode not in {"warn", "error", "off"}:
            raise ValueError(f"Unknown floor_check mode: {mode!r}.")
        if mode == "off":
            return
        numbers = np.fromiter(self.sigma, dtype=int)
        sigma = np.fromiter(self.sigma.values(), dtype=float)
        equilibrium = _LJ_EQUILIBRIUM * 0.5 * (sigma[:, None] + sigma[None, :])
        floor = self._floor_matrix[np.ix_(numbers, numbers)]
        rows, cols = np.nonzero(floor > equilibrium)
        if rows.size == 0:
            return
        offenders = [
            f"({numbers[i]},{numbers[j]}): {floor[i, j]:.3f} > "
            f"{equilibrium[i, j]:.3f}"
            for i, j in zip(rows[:5], cols[:5])
        ]
        message = (
            "The pairwise floor exceeds the Lennard-Jones equilibrium for "
            + ", ".join(offenders)
            + (" ..." if rows.size > 5 else "")
        )
        if mode == "error":
            raise ValueError(message)
        warnings.warn(message, UserWarning, stacklevel=3)

    def _pair_floors(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Return the floors of the given atomic-number pairs.

        Args:
            left: Atomic numbers of the first atoms.
            right: Atomic numbers of the second atoms.

        Returns:
            np.ndarray: The pairwise floors in Angstrom.

        Raises:
            KeyError: If an element has no sigma and no override.
        """
        size = self._floor_matrix.shape[0]
        if left.size and (left.max() >= size or right.max() >= size):
            missing = max(int(left.max()), int(right.max()))
            raise KeyError(f"No sigma or element override for Z={missing}.")
        floors = self._floor_matrix[left, right]
        if np.isnan(floors).any():
            position = int(np.flatnonzero(np.isnan(floors))[0])
            # Re-raise through the scalar path for the original message.
            self._floor(int(left[position]), int(right[position]))
        return floors

    def _cross_cutoff(
        self,
        substrate_numbers: np.ndarray,
        adsorbate_numbers: np.ndarray,
    ) -> float:
        """Return the pair cutoff used for one trial.

        An explicit ``r_cut`` is used as is. The default cutoff is narrowed to
        ``1.05 * max floor`` over the substrate-adsorbate element pairs that
        actually occur, so a Cu/O trial does not pay for the widest pair of
        the whole periodic table.

        Args:
            substrate_numbers: Atomic numbers of the substrate.
            adsorbate_numbers: Atomic numbers of the adsorbate.

        Returns:
            float: The cutoff in Angstrom.
        """
        if self._explicit_r_cut:
            return self.r_cut
        sub_key = np.ascontiguousarray(substrate_numbers, dtype=int).tobytes()
        ads_key = np.ascontiguousarray(adsorbate_numbers, dtype=int).tobytes()
        key = (sub_key, ads_key)
        cutoff = self._r_cut_cache.get(key)
        if cutoff is None:
            substrate = np.unique(substrate_numbers)
            adsorbate = np.unique(adsorbate_numbers)
            size = self._floor_matrix.shape[0]
            if substrate.max() >= size or adsorbate.max() >= size:
                cutoff = self.r_cut
            else:
                block = self._floor_matrix[np.ix_(substrate, adsorbate)]
                maximum = float(np.nanmax(block)) if block.size else np.nan
                cutoff = (
                    min(self.r_cut, 1.05 * maximum)
                    if np.isfinite(maximum)
                    else self.r_cut
                )
            self._r_cut_cache[key] = cutoff
        return cutoff

    def _substrate_images(
        self,
        substrate: np.ndarray,
        cell: np.ndarray,
        pbc: np.ndarray,
        cutoff: float,
    ) -> _SubstrateImages:
        """Return the cached image tree of one substrate.

        Checks the instance-local cache first (lock-free), then falls back to
        the thread-safe process-wide LRU cache so unpickled worker filters
        (e.g. across joblib chunks) reuse the same KD-tree.
        """
        cache = getattr(self, "_images_cache", None)
        if cache is None:
            cache = {}
            self._images_cache = cache
        key = (
            np.ascontiguousarray(substrate, dtype=float).tobytes(),
            np.asarray(cell, dtype=float).tobytes(),
            np.asarray(pbc, dtype=bool).tobytes(),
            float(cutoff),
        )
        images = cache.get(key)
        if images is not None:
            return images
        with _PROCESS_IMAGE_CACHE_LOCK:
            images = _PROCESS_IMAGE_CACHE.get(key)
            if images is not None:
                _PROCESS_IMAGE_CACHE.move_to_end(key)
        if images is None:
            images = _SubstrateImages(substrate, cell, pbc, cutoff)
            with _PROCESS_IMAGE_CACHE_LOCK:
                _PROCESS_IMAGE_CACHE[key] = images
                _PROCESS_IMAGE_CACHE.move_to_end(key)
                if len(_PROCESS_IMAGE_CACHE) > _PROCESS_IMAGE_CACHE_LIMIT:
                    _PROCESS_IMAGE_CACHE.popitem(last=False)
        if len(cache) >= _IMAGE_CACHE_LIMIT:
            cache.clear()
        cache[key] = images
        return images

    def _adsorbate_floor_data(
        self, ads_nums: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Return cached ``(floor_matrix, max_floor)`` for an adsorbate."""
        cache = getattr(self, "_ads_floor_cache", None)
        if cache is None:
            cache = {}
            self._ads_floor_cache = cache
        key = np.ascontiguousarray(ads_nums, dtype=np.int64).tobytes()
        cached = cache.get(key)
        if cached is not None:
            return cached
        m = len(ads_nums)
        left = np.repeat(ads_nums, m)
        right = np.tile(ads_nums, m)
        mat = self._pair_floors(left, right).reshape(m, m)
        max_f = float(np.max(mat)) if mat.size else 0.0
        entry = (mat, max_f)
        if len(cache) >= _ADS_FLOOR_CACHE_LIMIT:
            cache.clear()
        cache[key] = entry
        return entry

    def _self_image_clash(
        self,
        adsorbate: np.ndarray,
        ads_nums: np.ndarray,
        images: _SubstrateImages,
        n_substrate: int,
        *,
        ads_floor_matrix: np.ndarray | None = None,
        max_ads_floor: float | None = None,
        nz_shifts: np.ndarray | None = None,
    ) -> Verdict | None:
        """Return a rejection verdict if the adsorbate clashes with its image.

        Uses the exact Cauchy-Schwarz lower bound ``images.min_periodic_height``
        on every non-zero periodic lattice vector to skip normal-sized cells
        in O(1) time.
        """
        if not images.periodic or len(adsorbate) == 0 or images.cell is None:
            return None
        min_h = images.min_periodic_height
        if ads_floor_matrix is None or max_ads_floor is None:
            ads_floor_matrix, max_ads_floor = self._adsorbate_floor_data(
                ads_nums
            )
        # Fast O(1) skip when raw span cannot possibly reach a periodic image
        # or wrap across opposite periodic boundaries.
        raw_rad = (
            float(
                np.linalg.norm(
                    adsorbate - adsorbate.mean(axis=0), axis=-1
                ).max()
            )
            if len(adsorbate) > 1
            else 0.0
        )
        if 2.0 * raw_rad + max(max_ads_floor, 2.5) <= min_h:
            return None
        # Keep intact molecules (> L/2 wide) untouched when MST edges <= 3.0 A.
        u_pos = unwrap_mst(
            adsorbate, images.cell, images.axes, contiguous_tol=3.0
        )
        u_rad = (
            float(
                np.linalg.norm(u_pos - u_pos.mean(axis=0), axis=-1).max()
            )
            if len(u_pos) > 1
            else 0.0
        )
        reach = 2.0 * u_rad + max_ads_floor
        if reach <= min_h:
            return None
        if nz_shifts is None:
            nz_shifts = images.nonzero_shifts(reach)
        if len(nz_shifts) == 0:
            return None
        # Pairwise inter-image displacements: (S, m, m, 3)
        base = u_pos[None, :, :] - u_pos[:, None, :]
        vecs = base[None, :, :, :] + nz_shifts[:, None, None, :]
        dists = np.linalg.norm(vecs, axis=-1)
        slacks = dists - ads_floor_matrix[None, :, :]
        flat_min = int(np.argmin(slacks))
        min_slack = float(slacks.ravel()[flat_min])
        if min_slack >= 0.0:
            return None
        m = len(u_pos)
        _, rem = divmod(flat_min, m * m)
        i_loc, j_loc = divmod(rem, m)
        return Verdict(
            accepted=False,
            value=min_slack,
            reason="floor",
            detail={
                "pair": (int(i_loc) + n_substrate, int(j_loc) + n_substrate),
                "r": float(dists.ravel()[flat_min]),
                "floor": float(ads_floor_matrix[i_loc, j_loc]),
                "self_image": True,
            },
        )

    def __getstate__(self) -> dict[str, Any]:
        """Drop the image trees and caches before pickling."""
        state = dict(self.__dict__)
        state.pop("_images_cache", None)
        state.pop("_ads_floor_cache", None)
        return state

    def _evaluate(self, trial: Trial) -> Verdict:
        """Return the minimum slack over the substrate-adsorbate pairs.

        Substrate-substrate and adsorbate-adsorbate distances are fixed by the
        input structures (the substrate is rigid and the adsorbate is placed
        as a rigid body), so only the cross pairs can create a new steric
        clash.  Evaluating the cross pairs also avoids the quadratic all-pairs
        list and its self-pairs.

        Args:
            trial: The trial to judge.

        Returns:
            Verdict: Accepted when ``slack_min >= 0``; ``value`` is the
            minimum slack and ``detail`` names the closest pair.
        """
        if trial.meta.get("blocked"):
            return Verdict(False, None, "blocked", None)
        n_substrate = trial.natoms_substrate
        positions = trial.atoms.positions
        numbers = np.asarray(trial.atoms.numbers, dtype=int)
        substrate = positions[:n_substrate]
        adsorbate = positions[n_substrate:]
        cutoff = self._cross_cutoff(
            numbers[:n_substrate], numbers[n_substrate:]
        )
        images = self._substrate_images(
            substrate, trial.atoms.cell.array, trial.atoms.pbc, cutoff
        )
        left, ads, distance = images.query_raw(adsorbate)
        if len(left) == 0:
            self_clash = self._self_image_clash(
                adsorbate, numbers[n_substrate:], images, n_substrate
            )
            if self_clash is not None:
                return self_clash
            return Verdict(True, value=float("inf"), reason="ok")
        right = ads + n_substrate
        floors = self._pair_floors(numbers[left], numbers[right])
        slack = np.asarray(distance, dtype=float) - floors
        position = int(np.argmin(slack))
        value = float(slack[position])
        accepted = value >= 0.0
        if accepted:
            self_clash = self._self_image_clash(
                adsorbate, numbers[n_substrate:], images, n_substrate
            )
            if self_clash is not None:
                return self_clash
        return Verdict(
            accepted=accepted,
            value=value,
            reason="ok" if accepted else "floor",
            detail={
                "pair": (int(left[position]), int(right[position])),
                "r": float(distance[position]),
                "floor": float(floors[position]),
            },
        )

    def evaluate_positions_batch(
        self,
        substrate_positions: np.ndarray,
        substrate_numbers: np.ndarray,
        cell: np.ndarray,
        pbc: np.ndarray,
        ads_positions_batch: np.ndarray,
        adsorbate_numbers: np.ndarray,
        *,
        blocked: np.ndarray | None = None,
    ) -> list[Verdict]:
        """Screen ``B`` adsorbate placements against one rigid substrate.

        Executes a single batched KD-tree query across all ``B * m`` adsorbate
        coordinates without constructing any :class:`ase.Atoms` or
        :class:`~adsorption.base.Trial` objects. The returned verdicts are
        bit-for-bit identical to calling :meth:`_evaluate` on each placement.

        Args:
            substrate_positions: Rigid substrate coordinates, shape ``(n, 3)``.
            substrate_numbers: Substrate atomic numbers, shape ``(n,)``.
            cell: ``(3, 3)`` cell matrix.
            pbc: ``(3,)`` periodic-axis mask.
            ads_positions_batch: Batch of adsorbate positions, shape
                ``(B, m, 3)``.
            adsorbate_numbers: Adsorbate atomic numbers, shape ``(m,)``.
            blocked: Optional boolean mask of shape ``(B,)`` marking trials
                already blocked by adaptive placement; they are rejected with
                reason ``"blocked"`` without querying the tree or self-images.

        Returns:
            list[Verdict]: One geometric verdict per candidate in the batch.
        """
        batch = np.asarray(ads_positions_batch, dtype=float)
        if batch.ndim != 3 or batch.shape[2] != 3:
            raise ValueError(
                f"ads_positions_batch must be (B, m, 3), got {batch.shape}."
            )
        n_batch, n_ads, _ = batch.shape
        if n_batch == 0:
            return []
        blocked_mask: np.ndarray | None = None
        if blocked is not None:
            blocked_mask = np.asarray(blocked, dtype=bool).ravel()
            if blocked_mask.shape != (n_batch,):
                raise ValueError(
                    f"blocked must have shape ({n_batch},), "
                    f"got {blocked_mask.shape}."
                )
            if bool(np.all(blocked_mask)):
                return [
                    Verdict(False, None, "blocked", None)
                    for _ in range(n_batch)
                ]
        sub_nums = np.asarray(substrate_numbers, dtype=int)
        ads_nums = np.asarray(adsorbate_numbers, dtype=int)
        n_substrate = len(sub_nums)
        cutoff = self._cross_cutoff(sub_nums, ads_nums)
        images = self._substrate_images(
            np.asarray(substrate_positions, dtype=float),
            np.asarray(cell, dtype=float),
            np.asarray(pbc, dtype=bool),
            cutoff,
        )
        flat_ads = batch.reshape(n_batch * n_ads, 3)
        left, flat_idx, distance = images.query_raw(flat_ads)

        # Precompute batch-invariant self-image metadata once for small cells.
        check_self = False
        ads_floor_mat: np.ndarray | None = None
        max_ads_floor: float | None = None
        if images.periodic and n_ads > 0:
            ads_floor_mat, max_ads_floor = self._adsorbate_floor_data(
                ads_nums
            )
            # Check max raw bounding radius across the batch once.
            if n_ads > 1:
                centered = batch - batch.mean(axis=1, keepdims=True)
                max_batch_rad = float(
                    np.linalg.norm(centered, axis=-1).max()
                )
            else:
                max_batch_rad = 0.0
            check_self = (
                2.0 * max_batch_rad + max(max_ads_floor, 2.5)
                > images.min_periodic_height
            )

        if len(left) == 0:
            if not check_self:
                return [
                    Verdict(False, None, "blocked", None)
                    if blocked_mask is not None and bool(blocked_mask[idx])
                    else Verdict(True, value=float("inf"), reason="ok")
                    for idx in range(n_batch)
                ]
            verdicts_empty: list[Verdict] = []
            for idx in range(n_batch):
                if blocked_mask is not None and bool(blocked_mask[idx]):
                    verdicts_empty.append(
                        Verdict(False, None, "blocked", None)
                    )
                    continue
                clash = self._self_image_clash(
                    batch[idx],
                    ads_nums,
                    images,
                    n_substrate,
                    ads_floor_matrix=ads_floor_mat,
                    max_ads_floor=max_ads_floor,
                )
                verdicts_empty.append(
                    clash
                    if clash is not None
                    else Verdict(True, value=float("inf"), reason="ok")
                )
            return verdicts_empty

        batch_ids = flat_idx // n_ads
        local_ads = flat_idx % n_ads
        floors = self._pair_floors(sub_nums[left], ads_nums[local_ads])
        slack = np.asarray(distance, dtype=float) - floors

        # Group hits by batch index while preserving per-trial hit order so
        # exact ties match single-trial ``np.argmin`` bit-for-bit.
        order = np.argsort(batch_ids, kind="stable")
        s_batch = batch_ids[order]
        s_left = left[order]
        s_ads = local_ads[order]
        s_dist = distance[order]
        s_floor = floors[order]
        s_slack = slack[order]

        starts = np.searchsorted(s_batch, np.arange(n_batch), side="left")
        ends = np.searchsorted(s_batch, np.arange(n_batch), side="right")

        verdicts: list[Verdict] = []
        for idx in range(n_batch):
            if blocked_mask is not None and bool(blocked_mask[idx]):
                verdicts.append(Verdict(False, None, "blocked", None))
                continue
            lo = int(starts[idx])
            hi = int(ends[idx])
            if lo == hi:
                if check_self:
                    clash = self._self_image_clash(
                        batch[idx],
                        ads_nums,
                        images,
                        n_substrate,
                        ads_floor_matrix=ads_floor_mat,
                        max_ads_floor=max_ads_floor,
                    )
                    if clash is not None:
                        verdicts.append(clash)
                        continue
                verdicts.append(Verdict(True, value=float("inf"), reason="ok"))
                continue
            pos = lo + int(np.argmin(s_slack[lo:hi]))
            val = float(s_slack[pos])
            ok = val >= 0.0
            if ok and check_self:
                clash = self._self_image_clash(
                    batch[idx],
                    ads_nums,
                    images,
                    n_substrate,
                    ads_floor_matrix=ads_floor_mat,
                    max_ads_floor=max_ads_floor,
                )
                if clash is not None:
                    verdicts.append(clash)
                    continue
            verdicts.append(
                Verdict(
                    accepted=ok,
                    value=val,
                    reason="ok" if ok else "floor",
                    detail={
                        "pair": (
                            int(s_left[pos]),
                            int(s_ads[pos]) + n_substrate,
                        ),
                        "r": float(s_dist[pos]),
                        "floor": float(s_floor[pos]),
                    },
                )
            )
        return verdicts

    def signature(self) -> Mapping[str, Any]:
        """Return the parameters that identify this filter.

        Returns:
            Mapping[str, Any]: A JSON-serialisable description.
        """
        return {
            "kind": "geometry",
            "scale": self.scale,
            "sigma": {str(key): value for key, value in self.sigma.items()},
            "element_overrides": {
                str(key): value for key, value in self.element_overrides.items()
            },
            "pair_overrides": {
                f"{left},{right}": value
                for (left, right), value in self.pair_overrides.items()
            },
            "r_cut": self.r_cut,
        }
