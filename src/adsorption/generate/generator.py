"""The single process-A generator.

One class covers every multiplicity: one or several sites, one or several
rigid adsorbates, and one sampling protocol. The candidate space is the flat
concatenation of ``(site, rigid adsorbate)`` components in conformer-major
order; a global index is decoded into ``(conformer, site, i, j, k)`` with a
prefix-sum table.

Example:
    >>> from ase.build import fcc111, molecule
    >>> from adsorption.generate import AdsorptionConfigurationGenerator
    >>> slab = fcc111("Cu", (2, 2, 2), vacuum=8.0, orthogonal=True)
    >>> generator = AdsorptionConfigurationGenerator(
    ...     slab, [0], molecule("CO"), n_oa=2, n_rot=1, n_d=1
    ... )
    >>> generator.n_candidates
    2
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from ase import Atoms

from adsorption.base import AdsorptionConfigurationGeneratorABC, Trial
from adsorption.generate._axes import _AxisExpansionMixin
from adsorption.generate._component import (
    _Component,
    _decode,
    _prefix_sums,
)
from adsorption.generate.adsorbate import (
    AdsorbateSource,
    RigidAdsorbate,
    SingleAdsorbate,
    rigid_digest,
)
from adsorption.generate.orientation import OrientationShape
from adsorption.generate.sampling import (
    DEFAULT_D_CONTACT_SCALE,
    DEFAULT_D_FLOOR,
    DEFAULT_D_MAX,
    DEFAULT_D_MAX_RADIUS_SCALE,
    DEFAULT_D_MIN,
    DEFAULT_D_MIN_RADIUS_SCALE,
    DEFAULT_D_MODE,
    DEFAULT_D_PAD,
    DEFAULT_HEMISPHERE,
    DEFAULT_N_D,
    DEFAULT_N_OA,
    DEFAULT_N_ROT,
    BoundAdsorbate,
    DistanceMode,
    Sampling,
)
from adsorption.geometry.contact import (
    adaptive_contact,
    adaptive_environment,
    pair_floor,
)
from adsorption.geometry.placement import Anchor, ResolvedAnchor
from adsorption.geometry.quaternion import apply_quaternion
from adsorption.geometry.rotation_sets import RotationSet
from adsorption.geometry.site import SiteGeometry
from adsorption.geometry.site_sources import (
    ExplicitSites,
    ResolvedSites,
    SiteSource,
)

__all__ = ["AdsorptionConfigurationGenerator"]

_ADAPTIVE_MARGIN = 1e-6
"""Margin added to ``d*`` so that round-off cannot fail the floor test."""


def _is_default_anchor(anchor: Anchor | ResolvedAnchor) -> bool:
    """Return whether the anchor is the default ``"com"`` declaration."""
    return isinstance(anchor, str) and anchor == "com"


def _ceiling_image_mask(
    substrate_positions: np.ndarray,
    center: np.ndarray,
    offsets: np.ndarray,
    normal: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
) -> np.ndarray | None:
    """Flag periodic substrate images lying across an outward vacuum gap."""
    pbc_arr = np.asarray(pbc, dtype=bool)
    if not np.any(pbc_arr) or len(offsets) == 0:
        return None
    cell_arr = np.asarray(cell, dtype=float)
    if abs(float(np.linalg.det(cell_arr))) <= 1e-12:
        return None
    inv_cell = np.linalg.inv(cell_arr)
    raw_frac = (np.asarray(substrate_positions, dtype=float) @ inv_cell) % 1.0
    ctr_frac = (np.asarray(center, dtype=float) @ inv_cell) % 1.0
    img_disp = -np.asarray(offsets, dtype=float)
    mask = np.zeros(len(offsets), dtype=bool)

    for ax in range(3):
        if not bool(pbc_arr[ax]):
            continue
        col = inv_cell[:, ax]
        col_norm = float(np.linalg.norm(col))
        if col_norm <= 1e-12:
            continue
        h_ax = 1.0 / col_norm
        u_ax = col * h_ax
        n_dot = float(np.dot(normal, u_ax))
        if abs(n_dot) < 0.2:
            continue
        # Orient u_ax along the outward normal so positive projection points
        # into the outward vacuum gap.
        sign = 1.0 if n_dot > 0.0 else -1.0
        f_vals = np.sort((sign * raw_frac[:, ax]) % 1.0)
        gaps = np.empty(len(f_vals), dtype=float)
        if len(f_vals) > 1:
            gaps[:-1] = np.diff(f_vals)
        gaps[-1] = 1.0 - float(f_vals[-1]) + float(f_vals[0])
        best_i = int(np.argmax(gaps))
        gap_ang = float(gaps[best_i]) * h_ax
        if gap_ang <= 3.5:
            continue
        # Signed distance from center to the slab edge bordering the vacuum.
        f_edge = float(f_vals[best_i])
        f_ctr = float((sign * ctr_frac[ax]) % 1.0)
        d_edge = ((f_edge - f_ctr + 0.5) % 1.0 - 0.5) * h_ax
        proj = img_disp @ (sign * u_ax)
        mask |= proj > d_edge + 0.5 * gap_ang

    return mask


class AdsorptionConfigurationGenerator(
    _AxisExpansionMixin,
    AdsorptionConfigurationGeneratorABC,
):
    """Enumerate the trial configurations of a site and adsorbate ensemble.

    The constructor mirrors the previous single-site generator: a substrate,
    a core set and an adsorbate, plus the three grid sizes and the distance
    bounds. The same arguments also accept a site source and an adsorbate
    source, in which case the candidate space covers every pair.

    Attributes:
        substrate: The substrate structure.
        sampling: The global sampling protocol.
        resolved: The resolved site set.
        rigids: The resolved rigid adsorbates.
        n_candidates: Total number of candidates.
    """

    _supports_batch_coords: bool = True

    def __init__(
        self,
        substrate: Atoms,
        core: int | Sequence[int] | np.ndarray | SiteSource,
        adsorbate: Atoms | AdsorbateSource,
        *,
        n_oa: int = DEFAULT_N_OA,
        n_rot: int = DEFAULT_N_ROT,
        n_d: int = DEFAULT_N_D,
        d_min: float | None = DEFAULT_D_MIN,
        d_max: float = DEFAULT_D_MAX,
        d_min_radius_scale: float = DEFAULT_D_MIN_RADIUS_SCALE,
        d_max_radius_scale: float = DEFAULT_D_MAX_RADIUS_SCALE,
        d_contact_scale: float = DEFAULT_D_CONTACT_SCALE,
        hemisphere: bool = DEFAULT_HEMISPHERE,
        d_mode: DistanceMode = DEFAULT_D_MODE,
        d_floor: float = DEFAULT_D_FLOOR,
        d_pad: float = DEFAULT_D_PAD,
        distances: np.ndarray | Sequence[float] | None = None,
        anchor: Anchor | ResolvedAnchor = "com",
        orientation: RotationSet | None = None,
        orientation_kind: OrientationShape = "auto",
        grid: Any | None = None,
        scale: float | None = None,
        skin: float | None = None,
        sampling: Sampling | None = None,
        site_index: int = 0,
        conformer: int = 0,
        n_clean_substrate: int | None = None,
        adsorbate_groups: Sequence[Sequence[int]] | None = None,
    ) -> None:
        """Build the site set, the rigid adsorbates and the component table.

        Args:
            substrate: The substrate structure.
            core: A core index (or indices) of one site, or a site source.
            adsorbate: The adsorbate structure, or an adsorbate source.
            n_oa: Number of approach directions.
            n_rot: Number of molecular orientations.
            n_d: Number of anchor distances.
            d_min: Lower bound of the anchor-distance array in Angstrom, or
                ``None`` for the hard-sphere contact distance of each site
                and adsorbate.
            d_max: Upper bound of the anchor-distance array, in Angstrom.
            d_min_radius_scale: Coefficient of the adsorbate radius added to
                the lower bound.
            d_max_radius_scale: Coefficient of the adsorbate radius added to
                ``d_max``.
            d_contact_scale: Coefficient of the pairwise Lennard-Jones floor
                that defines the contact distance.
            hemisphere: Whether to keep only the approach directions on the
                outward side of each site.
            d_mode: ``"array"`` for one distance array per site and
                adsorbate, ``"adaptive"`` for one per direction and
                orientation that starts at the smallest overlap-free distance.
            d_floor: Smallest lower end point of the adaptive array.
            d_pad: Distance added to ``rho_c`` for the adaptive upper end
                point.
            distances: Explicit anchor-distance array; overrides ``n_d``,
                ``d_min``, ``d_max`` and both radius coefficients.
            anchor: The anchor declaration used when ``adsorbate`` is a bare
                structure.
            orientation: An explicit rotation set; overrides
                ``orientation_kind`` and ``n_rot``.
            orientation_kind: How to build the rotation set when
                ``orientation`` is not given: ``"auto"``, ``"fixed"``,
                ``"s2"`` or ``"so3"``.
            grid: Direction grid. Defaults to the spherical Fibonacci lattice.
            scale: Direction-sphere scale factor of an explicit core.
            skin: Steric margin of an explicit core, in Angstrom.
            sampling: A complete sampling protocol; overrides the three-grid
                arguments and the distance bounds.
            site_index: Provenance index of the single component.
            conformer: Provenance index of the single component.
            n_clean_substrate: Optional clean-substrate atom count for
                three-role sequential co-adsorption placements (defaults to
                ``len(substrate)``).
            adsorbate_groups: Optional existing adsorbate index groups within
                ``substrate`` when placing additional co-adsorbates.

        Raises:
            TypeError: If the substrate or the adsorbate is invalid.
            ValueError: If a parameter or a source is invalid.
        """
        if not isinstance(substrate, Atoms):
            raise TypeError(
                f"substrate must be an ase.Atoms, got {type(substrate)}."
            )
        if n_clean_substrate is not None:
            n_clean_int = int(n_clean_substrate)
            if not 0 < n_clean_int <= len(substrate):
                raise ValueError(
                    f"n_clean_substrate must be in (0, {len(substrate)}], "
                    f"got {n_clean_substrate}."
                )
            self._n_clean_substrate: int | None = n_clean_int
        else:
            self._n_clean_substrate = None
        self._pre_adsorbate_groups: tuple[tuple[int, ...], ...] | None = (
            None
            if adsorbate_groups is None
            else tuple(tuple(int(i) for i in grp) for grp in adsorbate_groups)
        )
        site_source, adsorbate_source = self._resolve_inputs(
            core,
            adsorbate,
            anchor=anchor,
            scale=scale,
            skin=skin,
        )
        self.substrate = substrate
        self._site_source: SiteSource = site_source
        self._adsorbate_source: AdsorbateSource = adsorbate_source
        self.sampling = (
            sampling
            if sampling is not None
            else Sampling(
                n_oa=n_oa,
                n_rot=n_rot,
                n_d=n_d,
                d_min=d_min,
                d_max=d_max,
                d_min_radius_scale=d_min_radius_scale,
                d_max_radius_scale=d_max_radius_scale,
                d_contact_scale=d_contact_scale,
                hemisphere=hemisphere,
                d_mode=d_mode,
                d_floor=d_floor,
                d_pad=d_pad,
                distances=distances,
                orientation=orientation,
                orientation_kind=orientation_kind,
                grid=grid,
            )
        )
        self.resolved: ResolvedSites = site_source.resolve(substrate)
        self.rigids: tuple[RigidAdsorbate, ...] = tuple(
            adsorbate_source.resolve()
        )
        if len(self.rigids) == 0:
            raise ValueError("The adsorbate source resolved no structure.")
        components = tuple(self._expand())
        if len(components) == 0:
            raise ValueError("The site and adsorbate sources resolved no pair.")
        if len(components) == 1:
            components = (
                replace(
                    components[0],  # type: ignore
                    site_index=int(site_index),
                    conformer=int(conformer),
                ),
            )
        elif site_index != 0 or conformer != 0:
            raise ValueError(
                "site_index and conformer are only accepted when the "
                "candidate space has exactly one component."
            )
        self._components: tuple[_Component, ...] = components
        self._offsets, self._total = _prefix_sums(self._components)
        # Per-component build caches: a template structure (substrate plus
        # the unplaced adsorbate, so every array of the substrate survives)
        # and the body-frame coordinates rotated by orientation ``j``.
        self._templates: dict[int, Atoms] = {}
        self._rotated: dict[tuple[int, int], np.ndarray] = {}
        # Adaptive mode: the substrate images near each site and the lower
        # end points of every direction at orientation ``j``.
        self._environments: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray | None]
        ] = {}
        self._adaptive_low: dict[
            tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._static_templates: dict[int, dict[str, Any]] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Drop lazy build caches so pickling stays small for workers."""
        state = dict(self.__dict__)
        state["_templates"] = {}
        state["_rotated"] = {}
        state["_environments"] = {}
        state["_adaptive_low"] = {}
        state["_static_templates"] = {}
        return state

    def _static_meta(self, position: int) -> dict[str, Any]:
        """Return the cached per-component provenance fields."""
        cached = self._static_templates.get(position)
        if cached is None:
            component = self._components[position]
            bound: BoundAdsorbate = component.adsorbate
            n_sub = int(len(self.substrate))
            n_ads = int(len(bound.rigid.atoms))
            cached = {
                "kind": "adsorption",
                "site": int(component.site_index),
                "site_core": [
                    int(value) for value in component.site.core_indices
                ],
                "site_center": [
                    float(value)
                    for value in np.asarray(component.site.center)
                ],
                "conformer": int(component.conformer),
                "conformer_label": bound.rigid.label,
                "n_substrate": n_sub,
                "n_oa": int(component.n_oa),
                "n_rot": int(component.n_rot),
                "n_d": int(component.n_d),
            }
            if (
                self._n_clean_substrate is not None
                or self._pre_adsorbate_groups is not None
            ):
                n_clean = (
                    n_sub
                    if self._n_clean_substrate is None
                    else int(self._n_clean_substrate)
                )
                pre_groups = (
                    self._pre_adsorbate_groups
                    if self._pre_adsorbate_groups is not None
                    else (
                        (tuple(range(n_clean, n_sub)),)
                        if n_clean < n_sub
                        else ()
                    )
                )
                new_group = tuple(range(n_sub, n_sub + n_ads))
                cached["n_clean_substrate"] = n_clean
                cached["adsorbate_groups"] = [
                    list(grp) for grp in (*pre_groups, new_group)
                ]
            self._static_templates[position] = cached
        return cached

    @staticmethod
    def _clone_with_adsorbate(
        template: Atoms, n_substrate: int, ads_positions: np.ndarray
    ) -> Atoms:
        """Clone ``template`` with new adsorbate positions."""
        if not template.constraints and type(template) is Atoms:
            structure = Atoms.__new__(Atoms)
            coords = template.arrays["positions"].copy()
            coords[n_substrate:] = ads_positions
            arrays = {
                name: arr.copy()
                for name, arr in template.arrays.items()
                if name != "positions"
            }
            arrays["positions"] = coords
            structure.arrays = arrays
            structure._cellobj = template._cellobj.copy()
            structure._pbc = template._pbc.copy()
            structure._constraints = []
            structure._celldisp = template._celldisp.copy()
            structure._calc = None
            structure.info = dict(template.info) if template.info else {}
            return structure
        structure = template.copy()
        structure.positions[n_substrate:] = ads_positions
        return structure

    def _template(self, position: int) -> Atoms:
        """Return the cached substrate-plus-adsorbate template."""
        template = self._templates.get(position)
        if template is None:
            template = self.substrate.copy()
            template.extend(self._components[position].adsorbate.rigid.atoms)
            self._templates[position] = template
        return template

    def _rotated_body(self, position: int, j: int) -> np.ndarray:
        """Return the anchor-relative adsorbate coordinates at orientation j.

        The rotation does not depend on the direction or the distance, so
        the ``(n_atoms, 3)`` block is computed once per ``(component, j)``.
        """
        key = (position, int(j))
        rotated = self._rotated.get(key)
        if rotated is None:
            bound: BoundAdsorbate = self._components[position].adsorbate
            relative = (
                np.asarray(bound.rigid.atoms.positions, dtype=float)
                - bound.rigid.anchor.position
            )
            quaternion = bound.orientation.quaternion(j - 1)
            rotated = apply_quaternion(quaternion, relative)
            self._rotated[key] = rotated
        return rotated

    def _environment(
        self, position: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Return the substrate images that can constrain a component.

        An image farther from the site centre than
        ``d_hi + max |u_b| + max f_ab`` cannot come within its floor of any
        adsorbate atom at a distance up to ``d_hi``. Periodic ceiling images
        shifted strictly above the substrate along the site normal are flagged
        in the third element so they cap ``d_hi`` instead of inflating ``d*``.
        """
        cached = self._environments.get(position)
        if cached is None:
            component = self._components[position]
            bound: BoundAdsorbate = component.adsorbate
            body = (
                np.asarray(bound.rigid.atoms.positions, dtype=float)
                - bound.rigid.anchor.position
            )
            largest_floor = max(
                pair_floor(int(a), int(b), scale=bound.d_contact_scale)
                for a in np.unique(self.substrate.numbers)
                for b in np.unique(bound.rigid.atoms.numbers)
            )
            reach = (
                float(bound.d_hi)  # type: ignore[arg-type]
                + float(np.linalg.norm(body, axis=1).max())
                + largest_floor
            )
            center = np.asarray(component.site.center, dtype=float)
            offsets, numbers = adaptive_environment(
                self.substrate.positions,
                self.substrate.numbers,
                center,
                reach,
                cell=self.substrate.cell.array,
                pbc=self.substrate.pbc,
            )
            ceiling_mask: np.ndarray | None = None
            try:
                normal = np.asarray(component.site.normal, dtype=float)
                ceiling_mask = _ceiling_image_mask(
                    self.substrate.positions,
                    center,
                    offsets,
                    normal,
                    self.substrate.cell.array,
                    self.substrate.pbc,
                )
            except ValueError:
                ceiling_mask = None
            cached = (offsets, numbers, ceiling_mask)
            self._environments[position] = cached
        return cached

    def _adaptive_ends(
        self,
        position: int,
        directions: np.ndarray,
        body: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the adaptive end points of the given directions.

        Args:
            position: Position of the component.
            directions: Unit approach directions, shape ``(n, 3)``.
            body: Rotated anchor-relative adsorbate vectors.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Lower end points,
            per-direction upper end points (capped by any ceiling obstacle)
            and the blocked mask.
        """
        bound: BoundAdsorbate = self._components[position].adsorbate
        offsets, numbers, ceiling_mask = self._environment(position)
        d_star, d_ceil = adaptive_contact(
            offsets,
            numbers,
            directions,
            body,
            bound.rigid.atoms.numbers,
            scale=bound.d_contact_scale,
            d_floor=float(bound.d_floor),
            ceiling_mask=ceiling_mask,
            return_ceiling=True,
        )
        low = np.maximum(d_star + _ADAPTIVE_MARGIN, float(bound.d_floor))
        base_hi = float(bound.d_hi)  # type: ignore[arg-type]
        highs = np.minimum(base_hi, d_ceil - _ADAPTIVE_MARGIN)
        return low, highs, low > highs

    def _adaptive_row(
        self,
        position: int,
        j: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the adaptive end points of all directions at orientation j."""
        key = (position, int(j))
        cached = self._adaptive_low.get(key)
        if cached is None:
            bound: BoundAdsorbate = self._components[position].adsorbate
            cached = self._adaptive_ends(
                position, bound.directions, self._rotated_body(position, j)
            )
            self._adaptive_low[key] = cached
        return cached

    @staticmethod
    def _adaptive_distance(low: float, high: float, n_d: int, k: int) -> float:
        """Return distance ``k`` of the array from ``low`` to ``high``.

        A blocked combination (``low > high``) keeps ``low`` for every ``k``,
        so the label and the serial number stay defined.
        """
        if low >= high:
            return float(low)
        count = int(n_d)
        if count == 1:
            return float(low)
        derived = (float(high) - float(low)) / float(count - 1)
        return float(low) + derived * float(int(k) - 1)

    @staticmethod
    def _resolve_inputs(
        core: int | Sequence[int] | np.ndarray | SiteSource,
        adsorbate: Atoms | AdsorbateSource,
        *,
        anchor: Anchor | ResolvedAnchor,
        scale: float | None,
        skin: float | None,
    ) -> tuple[SiteSource, AdsorbateSource]:
        """Normalize the site and adsorbate inputs into sources."""
        if isinstance(core, SiteSource):
            if scale is not None or skin is not None:
                raise ValueError(
                    "scale and skin belong to an explicit core declaration; "
                    "set them on the site source instead."
                )
            site_source: SiteSource = core
        elif isinstance(core, (int, np.integer)):
            site_source = ExplicitSites([[int(core)]], scale=scale, skin=skin)
        else:
            if isinstance(core, np.ndarray):
                values = core.tolist()
            else:
                values = list(core)
            if len(values) == 0:
                raise ValueError("core must not be empty.")
            if all(
                isinstance(value, (int, np.integer))
                and not isinstance(value, bool)
                for value in values
            ):
                site_source = ExplicitSites([values], scale=scale, skin=skin)
            else:
                site_source = ExplicitSites(values, scale=scale, skin=skin)
        if isinstance(adsorbate, AdsorbateSource):
            if not _is_default_anchor(anchor):
                raise ValueError(
                    "anchor belongs to an adsorbate source; set it on the "
                    "source instead."
                )
            adsorbate_source: AdsorbateSource = adsorbate
        else:
            if not isinstance(adsorbate, Atoms):
                raise TypeError(
                    "adsorbate must be an ase.Atoms or an adsorbate source, "
                    f"got {type(adsorbate)}."
                )
            adsorbate_source = SingleAdsorbate(adsorbate, anchor=anchor)
        return site_source, adsorbate_source

    @property
    def n_candidates(self) -> int:
        """Return the total number of candidates."""
        return int(self._total)

    @property
    def offsets(self) -> tuple[int, ...]:
        """Return the zero-based offset of each component."""
        return self._offsets

    @property
    def total(self) -> int:
        """Return the total number of candidates."""
        return int(self._total)

    def _build_from_positions(
        self,
        position: int,
        i: int,
        j: int,
        k: int,
        index: int,
        ads_positions: np.ndarray,
        distance: float,
        adaptive: Mapping[str, Any] | None = None,
    ) -> Trial:
        """Materialize one ``Trial`` from precomputed adsorbate coordinates."""
        component = self._components[position]
        bound: BoundAdsorbate = component.adsorbate
        dir_indices = bound.direction_indices
        assert dir_indices is not None
        n_substrate = len(self.substrate)
        structure = self._clone_with_adsorbate(
            self._template(position), n_substrate, ads_positions
        )
        meta: dict[str, Any] = {
            **self._static_meta(position),
            "i": int(i),
            "i_grid": int(dir_indices[i - 1]),
            "j": int(j),
            "k": int(k),
            "distance": float(distance),
        }
        if adaptive:
            meta.update(adaptive)
        return Trial(
            atoms=structure,
            index=int(index),
            n_total=self.n_candidates,
            meta=meta,
        )

    def _batch_coordinates(
        self,
        position: int,
        local_first: int,
        local_last: int,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        """Compute adsorbate coordinates for a contiguous component slice.

        Returns ``(ads_pos, i_arr, j_arr, k_arr, distances, d_lo_arr,
        blocked_arr, d_hi_arr)`` without constructing any :class:`ase.Atoms`
        objects. ``ads_pos`` has shape ``(B, n_ads, 3)``.
        """
        component = self._components[position]
        bound: BoundAdsorbate = component.adsorbate
        count = int(local_last) - int(local_first) + 1
        local_ids = np.arange(local_first - 1, local_last, dtype=np.int64)
        n_rot = int(component.n_rot)
        n_d = int(component.n_d)
        block = n_rot * n_d
        i_arr = (local_ids // block) + 1
        rest = local_ids % block
        j_arr = (rest // n_d) + 1
        k_arr = (rest % n_d) + 1

        directions = np.asarray(bound.directions[i_arr - 1], dtype=float)
        center = np.asarray(component.site.center, dtype=float)

        # Gather rotated body coordinates per unique orientation j in the slice.
        uniq_j, inv_j = np.unique(j_arr, return_inverse=True)
        rot_stack = np.stack(
            [self._rotated_body(position, int(jv)) for jv in uniq_j.tolist()],
            axis=0,
        )
        rotated_batch = rot_stack[inv_j]

        d_lo_arr: np.ndarray | None = None
        blocked_arr: np.ndarray | None = None
        d_hi_arr: np.ndarray | None = None
        if bound.adaptive:
            distances = np.empty(count, dtype=float)
            d_lo_arr = np.empty(count, dtype=float)
            d_hi_arr = np.empty(count, dtype=float)
            blocked_arr = np.empty(count, dtype=bool)
            for jv in uniq_j.tolist():
                lows, highs, blocked = self._adaptive_row(position, int(jv))
                mask = j_arr == jv
                sel_i = i_arr[mask] - 1
                sel_k = k_arr[mask]
                lo_v = lows[sel_i]
                hi_v = highs[sel_i]
                d_lo_arr[mask] = lo_v
                d_hi_arr[mask] = hi_v
                blocked_arr[mask] = blocked[sel_i]
                if n_d == 1:
                    distances[mask] = lo_v
                else:
                    step = np.where(
                        lo_v >= hi_v, 0.0, (hi_v - lo_v) / float(n_d - 1)
                    )
                    distances[mask] = lo_v + step * (sel_k - 1).astype(float)
        else:
            distances = np.asarray(bound.distances[k_arr - 1], dtype=float)

        targets = center[None, :] + distances[:, None] * directions
        ads_pos = targets[:, None, :] + rotated_batch
        return (
            ads_pos,
            i_arr,
            j_arr,
            k_arr,
            distances,
            d_lo_arr,
            blocked_arr,
            d_hi_arr,
        )

    def _build(
        self,
        position: int,
        i: int,
        j: int,
        k: int,
        index: int,
    ) -> Trial:
        """Build one trial from a component position and its three indices.

        The placement is ``r = target + R_j (r0 - r_anchor)`` as in
        :func:`adsorption.geometry.placement.place`; the rotated block is
        taken from the per-orientation cache and only the translation is
        evaluated per candidate.
        """
        component = self._components[position]
        bound: BoundAdsorbate = component.adsorbate
        direction = np.asarray(bound.directions[i - 1], dtype=float)
        adaptive: dict[str, Any] = {}
        if bound.adaptive:
            lows, highs, blocked = self._adaptive_row(position, j)
            low = float(lows[i - 1])
            high = float(highs[i - 1])
            distance = self._adaptive_distance(low, high, component.n_d, k)
            adaptive = {
                "d_mode": "adaptive",
                "d_lo": low,
                "d_hi": high,
                "blocked": bool(blocked[i - 1]),
            }
        else:
            distance = float(bound.distances[k - 1])
        target = np.asarray(component.site.center, dtype=float) + (
            distance * direction
        )
        rotated = self._rotated_body(position, j)
        return self._build_from_positions(
            position, i, j, k, index, target + rotated, distance, adaptive
        )

    def trial(self, kappa: int) -> Trial:
        """Build the trial of one candidate index.

        Args:
            kappa: One-based candidate index.

        Returns:
            Trial: The placed configuration and its provenance.

        Raises:
            IndexError: If ``kappa`` is outside ``[1, n_candidates]``.
        """
        index = int(kappa)
        if index < 1 or index > self._total:
            raise IndexError(
                f"kappa must be in [1, {self._total}], got {kappa}."
            )
        position = bisect_right(self._offsets, index - 1) - 1
        component = self._components[position]
        local = index - self._offsets[position]
        i, j, k = _decode(local, component.n_rot, component.n_d)
        return self._build(position, i, j, k, index)

    def iter_component_starts(self) -> Iterator[Trial]:
        """Yield the first trial of every component.

        This gives one representative trial per ``(conformer, site)`` pair,
        which is what a stateful filter needs to prepare per-component
        caches before the parallel candidate loop.

        Yields:
            Trial: The first candidate of each component.
        """
        for offset in self._offsets:
            yield self.trial(offset + 1)

    def generate(
        self,
        start: int = 1,
        stop: int | None = None,
    ) -> Iterator[Trial]:
        """Yield the trials of a one-based index interval.

        Args:
            start: First one-based index (inclusive).
            stop: Last one-based index (inclusive); the end when ``None``.

        Yields:
            Trial: The trials in index order.

        Raises:
            IndexError: If the interval is outside ``[1, n_candidates]``.
            ValueError: If ``start`` is greater than ``stop``.
        """
        first = int(start)
        last = self._total if stop is None else int(stop)
        if first < 1 or last > self._total:
            raise IndexError(
                f"interval must be in [1, {self._total}], got "
                f"[{first}, {last}]."
            )
        if first > last:
            raise ValueError(f"start must not exceed stop, got {start}>{stop}.")
        position = bisect_right(self._offsets, first - 1) - 1
        cursor = first
        while cursor <= last:
            component = self._components[position]
            offset = self._offsets[position]
            local_first = cursor - offset
            local_last = min(component.n_candidates, last - offset)
            for local in range(local_first, local_last + 1):
                i, j, k = _decode(local, component.n_rot, component.n_d)
                yield self._build(position, i, j, k, offset + local)
            position += 1
            if position >= len(self._components):
                break
            cursor = self._offsets[position] + 1

    def factors(self) -> Mapping[str, Any]:
        """Return the resolved sizes of every factor.

        Returns:
            Mapping[str, Any]: Counts of sites, adsorbates, components and
            candidates, plus the realised ``n_oa`` / ``n_rot`` / ``n_d``
            values (one entry per distinct value across the components).
        """
        return {
            "n_sites": len(self.resolved.specs),
            "n_adsorbates": len(self.rigids),
            "n_components": len(self._components),
            "n_candidates": int(self._total),
            "n_oa_realised": sorted({c.n_oa for c in self._components}),
            "n_rot_realised": sorted({c.n_rot for c in self._components}),
            "n_d_realised": sorted({c.n_d for c in self._components}),
        }

    def signature(self) -> Mapping[str, Any]:
        """Return the parameters that identify this generator.

        The ``sampling`` node records the requested protocol; the
        ``components`` node records, per ``(conformer, site)`` pair, the grid
        sizes that actually enter the candidate index.

        Returns:
            Mapping[str, Any]: A JSON-serialisable description.
        """
        return {
            "kind": "adsorption",
            "factor_order": ["conformer", "site", "oa", "ab", "d"],
            "sites": {
                "policy": dict(self.resolved.policy),
                "n": len(self.resolved.specs),
                "digest": self.resolved.digest,
            },
            "adsorbates": {
                "policy": dict(self._adsorbate_source.signature()),
                "n": len(self.rigids),
                "digest": rigid_digest(self.rigids),
            },
            "sampling": dict(self.sampling.signature()),
            "components": [
                {
                    "conformer": int(component.conformer),
                    "site": int(component.site_index),
                    **dict(component.adsorbate.signature()),
                }
                for component in self._components
            ],
            "factors": dict(self.factors()),
            "n_candidates": int(self._total),
        }

    def _single(self) -> _Component:
        """Return the only component, or raise for a multi-component space."""
        if len(self._components) != 1:
            raise AttributeError(
                f"{type(self).__name__} has {len(self._components)} "
                "components; single-site attributes are only defined for a "
                "one-component candidate space. Use factors() or generate()."
            )
        return self._components[0]

    @property
    def site(self) -> SiteGeometry:
        """Return the site of a one-component space."""
        return self._single().site

    @property
    def core(self) -> np.ndarray:
        """Return the core indices of a one-component space."""
        return np.asarray(self._single().site.core_indices, dtype=int)

    @property
    def adsorbate(self) -> Atoms:
        """Return the adsorbate structure of a one-component space."""
        return self._single().adsorbate.rigid.atoms

    @property
    def anchor(self) -> ResolvedAnchor:
        """Return the anchor of a one-component space."""
        return self._single().adsorbate.rigid.anchor

    @property
    def orientation(self) -> RotationSet:
        """Return the rotation set of a one-component space."""
        return self._single().adsorbate.orientation

    @property
    def distances(self) -> np.ndarray:
        """Return the distance array of a one-component space."""
        return self._single().adsorbate.distances

    @property
    def unit(self) -> np.ndarray:
        """Return the approach directions of a one-component space."""
        return self._single().adsorbate.directions

    @property
    def n_oa(self) -> int:
        """Return the number of directions of a one-component space."""
        return self._single().n_oa

    @property
    def n_rot(self) -> int:
        """Return the number of orientations of a one-component space."""
        return self._single().n_rot

    @property
    def n_d(self) -> int:
        """Return the number of distances of a one-component space."""
        return self._single().n_d

    @property
    def site_index(self) -> int:
        """Return the provenance site index of a one-component space."""
        return self._single().site_index

    @property
    def conformer(self) -> int:
        """Return the provenance conformer index of a one-component space."""
        return self._single().conformer
