"""Site sources: explicit cores, a top-layer heuristic, and GraphAtoms.

A site source resolves a substrate into a finite, ordered tuple of
:class:`SiteSpec` objects. The generator consumes that tuple; it never decides
which sites exist. Three sources cover the construction:

* :class:`ExplicitSites` -- the caller declares one core set per site.
* :class:`TopLayerSites` -- every atom of the highest layer is a top site.
* :class:`GraphAtomsSites` -- ``graphatoms`` enumerates 1-, 2- and 3-core
  sites from the substrate bond graph, optionally symmetry-reduced.
* :class:`AutoSites` -- the ``sites: auto`` policy of the campaign runner:
  the symmetry-unique top-surface sites of a periodic slab (top, bridge and
  hollow cores, one representative per local environment), or the unique
  GraphAtoms sites of a cluster.

A site spec may carry its own sampling object so that a campaign can use a
site-specific number of approach directions (the protocol value ``N_OA``).
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np
from ase import Atoms

from adsorption.geometry.mic import (
    displacements_mic,
    is_periodic,
    lattice_shifts,
)
from adsorption.geometry.shell import compact_core_centers
from adsorption.geometry.site import SiteGeometry, build_site

if TYPE_CHECKING:
    from graphatoms.system.system import System


class SamplingLike(Protocol):
    """A per-site sampling object, as seen by the geometric layer.

    The geometric layer only stores such an object and hands it to the
    generator; it never calls it. Any object with a ``bind(rigid, site)``
    method qualifies, e.g. :class:`adsorption.generate.Sampling`. The
    protocol keeps :mod:`adsorption.geometry` free of a dependency on
    :mod:`adsorption.generate`.
    """

    def bind(self, rigid: Any, site: SiteGeometry | None = None) -> Any:
        """Bind the protocol to one rigid adsorbate on one site."""
        ...


__all__ = [
    "AutoSites",
    "ExplicitSites",
    "GraphAtomsSites",
    "ResolvedSites",
    "SiteSelection",
    "SiteSource",
    "SiteSpec",
    "TopLayerSites",
    "WardSiteSelection",
]


@dataclass(frozen=True)
class SiteSpec:
    """One resolved site and its optional sampling override.

    Attributes:
        geometry: The site geometry.
        sampling: Optional per-site sampling object. It must provide a
            ``bind(rigid, site)`` method; the generator uses it instead of the
            global sampling.
        multiplicity: Symmetry orbit multiplicity of this representative site
            (defaults to ``1`` when unreduced or unknown).
    """

    geometry: SiteGeometry
    sampling: SamplingLike | None = None
    multiplicity: int = 1

    def __post_init__(self) -> None:
        """Validate the geometry, multiplicity, and optional sampling."""
        if not isinstance(self.geometry, SiteGeometry):
            raise TypeError(
                f"geometry must be a SiteGeometry, got {type(self.geometry)}."
            )
        if self.sampling is not None and not callable(
            getattr(self.sampling, "bind", None)
        ):
            raise TypeError("sampling must provide a bind(rigid, site) method.")
        if int(self.multiplicity) < 1:
            raise ValueError(
                f"multiplicity must be positive, got {self.multiplicity}."
            )


@dataclass(frozen=True)
class ResolvedSites:
    """The ordered sites of one substrate.

    Attributes:
        specs: One spec per site, in candidate order.
        policy: A JSON-serialisable description of the resolving policy.
        digest: A stable digest of the resolved core sets.
    """

    specs: tuple[SiteSpec, ...]
    policy: Mapping[str, Any] = field(default_factory=dict)
    digest: str = ""

    def __post_init__(self) -> None:
        """Validate the tuple and fill the default digest."""
        specs = tuple(self.specs)
        if len(specs) == 0:
            raise ValueError("A resolved site set must not be empty.")
        object.__setattr__(self, "specs", specs)
        object.__setattr__(self, "policy", dict(self.policy))
        object.__setattr__(
            self,
            "digest",
            self.digest
            or _digest_cores(s.geometry.core_indices for s in specs),
        )


class SiteSource(ABC):
    """A policy that resolves a substrate into an ordered site tuple."""

    @abstractmethod
    def resolve(self, substrate: Atoms) -> ResolvedSites:
        """Resolve the sites of one substrate.

        Args:
            substrate: The substrate structure.

        Returns:
            ResolvedSites: The ordered, non-empty site set.
        """
        raise NotImplementedError


def _digest_cores(cores: Any) -> str:
    """Return a stable digest of the given core sets."""
    payload = json.dumps(
        [[int(index) for index in core] for core in cores],
        separators=(",", ":"),
    )
    return "sha1:" + hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _normalize_cores(
    cores: Sequence[Sequence[int] | int],
) -> list[tuple[int, ...]]:
    """Normalize flat or nested core declarations into one tuple per site."""
    raw = list(cores)
    if len(raw) == 0:
        raise ValueError("cores must not be empty.")
    if all(isinstance(item, (int, np.integer)) for item in raw):
        return [tuple(int(item) for item in raw)]  # type: ignore
    normalized: list[tuple[int, ...]] = []
    for item in raw:
        if isinstance(item, (int, np.integer)):
            normalized.append((int(item),))
        else:
            values = tuple(int(index) for index in item)
            if len(values) == 0:
                raise ValueError("A core set must not be empty.")
            normalized.append(values)
    return normalized


@dataclass(frozen=True)
class ExplicitSites(SiteSource):
    """One caller-declared core set per site.

    A flat sequence of integers is one core set (a top, bridge or hollow
    site); a sequence of sequences declares several sites.

    Attributes:
        cores: The core declaration.
        scale: Direction-sphere scale factor, or ``None`` for the default.
        skin: Steric margin in Angstrom, or ``None`` for the default.
        samplings: Optional per-site sampling overrides, in site order.
    """

    cores: Sequence[Sequence[int] | int]
    scale: float | None = None
    skin: float | None = None
    samplings: Sequence[SamplingLike] | None = None

    def resolve(self, substrate: Atoms) -> ResolvedSites:
        """Build the declared sites.

        Args:
            substrate: The substrate structure.

        Returns:
            ResolvedSites: The ordered site set.

        Raises:
            ValueError: If the declaration or the overrides are inconsistent.
        """
        cores = _normalize_cores(self.cores)
        samplings = None if self.samplings is None else list(self.samplings)
        if samplings is not None and len(samplings) != len(cores):
            raise ValueError(
                "samplings must match the number of sites, got "
                f"{len(samplings)} and {len(cores)}."
            )
        specs = tuple(
            SiteSpec(
                build_site(
                    substrate,
                    core,
                    scale=self.scale,
                    skin=self.skin,
                ),
                sampling=None if samplings is None else samplings[index],
            )
            for index, core in enumerate(cores)
        )
        policy = {
            "kind": "explicit",
            "n": len(specs),
            "scale": self.scale,
            "skin": self.skin,
            "has_sampling_override": samplings is not None,
        }
        return ResolvedSites(specs, policy)


@dataclass(frozen=True)
class TopLayerSites(SiteSource):
    """Every atom of the highest layer is a top site.

    This is the historical ``sites: auto`` heuristic: an atom belongs to the
    top layer when its height is within ``tolerance`` of the maximum height.

    Attributes:
        tolerance: Height tolerance in Angstrom.
        scale: Direction-sphere scale factor, or ``None`` for the default.
        skin: Steric margin in Angstrom, or ``None`` for the default.
        sampling: Optional sampling override applied to every site.
    """

    tolerance: float = 0.5
    scale: float | None = None
    skin: float | None = None
    sampling: SamplingLike | None = None

    def resolve(self, substrate: Atoms) -> ResolvedSites:
        """Select the top-layer atoms.

        Args:
            substrate: The substrate structure.

        Returns:
            ResolvedSites: One top site per selected atom.

        Raises:
            ValueError: If no atom belongs to the top layer.
        """
        heights = np.asarray(substrate.positions[:, 2], dtype=float)
        top = np.flatnonzero(
            np.isclose(heights, heights.max(), atol=float(self.tolerance))
        )
        if top.size == 0:
            raise ValueError("TopLayerSites found no top-layer atom.")
        specs = tuple(
            SiteSpec(
                build_site(
                    substrate,
                    [int(index)],
                    scale=self.scale,
                    skin=self.skin,
                ),
                sampling=self.sampling,
            )
            for index in top
        )
        policy = {
            "kind": "top_layer",
            "n": len(specs),
            "tolerance": float(self.tolerance),
            "scale": self.scale,
            "skin": self.skin,
        }
        return ResolvedSites(specs, policy)


@dataclass(frozen=True)
class SiteSelection:
    """A deterministic selection over GraphAtoms site cores.

    Attributes:
        max_sites: Optional hard cap after the per-core selection.
        per_core: Optional cap per core size, e.g. ``{1: 3, 2: 3, 3: 3}``.
            Core sizes absent from the mapping are dropped.
    """

    max_sites: int | None = None
    per_core: Mapping[int, int] | None = None

    def __post_init__(self) -> None:
        """Normalize the mapping keys and validate the caps."""
        if self.max_sites is not None and int(self.max_sites) < 1:
            raise ValueError(
                f"max_sites must be positive, got {self.max_sites}."
            )
        if self.per_core is not None:
            normalized = {
                int(key): int(value) for key, value in self.per_core.items()
            }
            if any(value < 0 for value in normalized.values()):
                raise ValueError("per_core caps must be non-negative.")
            object.__setattr__(self, "per_core", normalized)
            if self.max_sites is not None:
                object.__setattr__(self, "max_sites", int(self.max_sites))

    def apply(
        self,
        cores: Sequence[tuple[int, ...]],
    ) -> tuple[tuple[int, ...], ...]:
        """Select a deterministic subset of the given cores.

        Args:
            cores: The candidate cores.

        Returns:
            tuple[tuple[int, ...], ...]: The selected cores, ordered by core
            size and then by the sorted index tuple.
        """
        unique = sorted(
            {tuple(sorted(int(index) for index in core)) for core in cores},
            key=lambda core: (len(core), core),
        )
        if self.per_core is not None:
            counts: dict[int, int] = {}
            selected: list[tuple[int, ...]] = []
            for core in unique:
                size = len(core)
                cap = int(self.per_core.get(size, 0))
                if counts.get(size, 0) < cap:
                    selected.append(core)
                    counts[size] = counts.get(size, 0) + 1
            unique = selected
        if self.max_sites is not None:
            unique = unique[: int(self.max_sites)]
        return tuple(unique)

    def apply_entries(
        self,
        entries: Sequence[Any],
        core_fn: Any,
    ) -> list[Any]:
        """Select a deterministic subset of arbitrary site entries.

        Args:
            entries: Candidate site objects/tuples.
            core_fn: Callable returning the core index tuple of an entry.

        Returns:
            list[Any]: Selected entries ordered by ``(len(core), core)``.
        """
        ordered = sorted(
            entries,
            key=lambda entry: (len(core_fn(entry)), core_fn(entry)),
        )
        if self.per_core is not None:
            counts: dict[int, int] = {}
            selected: list[Any] = []
            for entry in ordered:
                size = len(core_fn(entry))
                cap = int(self.per_core.get(size, 0))
                if counts.get(size, 0) < cap:
                    selected.append(entry)
                    counts[size] = counts.get(size, 0) + 1
            ordered = selected
        if self.max_sites is not None:
            ordered = ordered[: int(self.max_sites)]
        return ordered

    def signature(self) -> Mapping[str, Any]:
        """Return a JSON-serialisable description of the selection."""
        return {
            "max_sites": (
                None if self.max_sites is None else int(self.max_sites)
            ),
            "per_core": (
                None
                if self.per_core is None
                else {
                    int(key): int(value) for key, value in self.per_core.items()
                }
            ),
        }


def _graphatoms_system(
    atoms: Atoms,
    *,
    is_adsorbate: np.ndarray | None = None,
) -> Any:
    """Return a GraphAtoms System with the atom tags analysed."""
    from graphatoms.system.system import System  # noqa: PLC0415

    return System.from_ase(
        atoms,
        is_adsorbate=is_adsorbate,
        parse_atoms_is_outer_or_not=True,
    )


_SITE_CORE_SUPPORTS_RESPECT_TAGS: dict[type[Any], bool] = {}


def _supports_respect_tags(system_cls: type[Any]) -> bool:
    """Return whether ``system_cls.get_site_core_idx`` accepts respect_tags."""
    cached = _SITE_CORE_SUPPORTS_RESPECT_TAGS.get(system_cls)
    if cached is not None:
        return cached
    import inspect  # noqa: PLC0415

    try:
        sig = inspect.signature(system_cls.get_site_core_idx)
        supported = "respect_tags" in sig.parameters
    except (AttributeError, TypeError, ValueError):
        supported = False
    _SITE_CORE_SUPPORTS_RESPECT_TAGS[system_cls] = supported
    return supported


def _unique_cores(
    system: System,
    max_ncore: int,
    reduce_method: Literal["wl", "bliss"] = "bliss",
    active: np.ndarray | None = None,
    *,
    exclude_adsorbate_atoms: bool = False,
    respect_tags: bool = False,
) -> tuple[list[tuple[int, ...]], list[int]]:
    """Return symmetry-unique site cores and their orbit multiplicities."""
    call_kwargs: dict[str, Any] = {
        "max_ncore": int(max_ncore),
        "active": active,
        "reduce_method": reduce_method,
        "return_orbits": True,
        "exclude_adsorbate_atoms": bool(exclude_adsorbate_atoms),
    }
    if _supports_respect_tags(type(system)):
        call_kwargs["respect_tags"] = bool(respect_tags)
    get_idx: Any = system.get_site_core_idx
    idx_rows, counts, _ = get_idx(**call_kwargs)
    arr = np.asarray(idx_rows, dtype=int)
    if arr.size == 0:
        return [], []
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    cores: list[tuple[int, ...]] = []
    for row in arr:
        valid = row[row >= 0]
        if valid.size:
            cores.append(tuple(sorted(int(v) for v in valid.tolist())))
    multiplicities = [int(c) for c in np.asarray(counts, dtype=int).ravel()]
    return cores, multiplicities


def _is_valid_cycle_core(
    system: System,
    indices: tuple[int, ...],
) -> bool:
    """Return False for cross-cell collinear/winding pseudo-cycles."""
    pos = np.asarray(system.positions[list(indices)], dtype=float)
    cell = np.asarray(system.ase_cell.array, dtype=float)
    pbc = np.asarray(system.ase_pbc, dtype=bool)
    ctr = compact_core_centers(pos, cell, pbc)[0]
    rel = (
        displacements_mic(pos - ctr, cell, pbc)
        if is_periodic(cell, pbc)
        else pos - ctr
    )
    rel = rel - rel.mean(axis=0)
    sv = np.linalg.svd(rel, compute_uv=False)
    return bool(len(sv) >= 2 and sv[0] > 1e-6 and sv[1] / sv[0] >= 0.15)


def _all_cores(
    system: System,
    max_ncore: int,
    *,
    exclude_adsorbate_atoms: bool = False,
) -> list[tuple[int, ...]]:
    """Return every outer site core via the public ``get_site_core`` API."""
    outer = np.asarray(system.is_outer, dtype=bool).copy()
    if exclude_adsorbate_atoms and system.is_adsorbate is not None:
        outer &= ~np.asarray(system.is_adsorbate, dtype=bool)
    try:
        _, _, orbits = system.get_site_core(
            int(max_ncore),
            exclude_adsorbate_atoms=bool(exclude_adsorbate_atoms),
            active=outer,
            reduce_method="wl",
            return_orbits=True,
        )
        return sorted(
            {
                tuple(sorted(int(i) for i in core))
                for orbit in orbits
                for core in orbit
                if len(core) < 3 or _is_valid_cycle_core(system, core)
            },
            key=lambda core: (len(core), core),
        )
    except AttributeError:
        pass
    cores: set[tuple[int, ...]] = {
        (int(index),) for index in np.flatnonzero(outer)
    }
    if max_ncore >= 2:
        pairs = np.unique(
            np.sort(np.asarray(system.pair, dtype=int), axis=1),
            axis=0,
        )
        for first, second in pairs:
            if outer[first] and outer[second]:
                cores.add(tuple(sorted((int(first), int(second)))))
    if max_ncore >= 3:
        ncore_lit: Literal[3, 4, 5, 6]
        if max_ncore == 3:
            ncore_lit = 3
        elif max_ncore == 4:
            ncore_lit = 4
        elif max_ncore == 5:
            ncore_lit = 5
        else:
            ncore_lit = 6
        cycles = system.get_chordless_cycles(
            batch_nbr_order=0,
            max_ncore=ncore_lit,
            batch=outer,
        )
        for mask in np.atleast_2d(np.asarray(cycles, dtype=bool)):
            indices = tuple(int(index) for index in np.flatnonzero(mask))
            if len(indices) >= 3 and _is_valid_cycle_core(system, indices):
                cores.add(tuple(sorted(indices)))
    return sorted(cores, key=lambda core: (len(core), core))


@dataclass(frozen=True)
class WardSiteSelection:
    """Element-aware hierarchical Ward clustering over candidate sites.

    Groups geometrically and chemically similar adsorption sites on
    amorphous, stepped, or alloyed substrates and keeps one medoid
    representative per cluster while accumulating the merged orbit
    multiplicity onto :attr:`SiteSpec.multiplicity`.

    Attributes:
        n_clusters: Target number of representative sites per partition (or
            overall when ``element_aware=False``). Mutually exclusive with
            ``distance_threshold`` unless both are ``None``.
        distance_threshold: Ward linkage merge threshold on standardized
            local site descriptors.
        per_core: Optional per-core-size target cluster count, e.g.
            ``{1: 4, 2: 6, 3: 6}``.
        element_aware: Partition sites by ``(core_size, core_elements)``
            before clustering so chemically distinct sites never merge.
        max_sites: Optional final cap after clustering.
    """

    n_clusters: int | None = None
    distance_threshold: float | None = None
    per_core: Mapping[int, int] | None = None
    element_aware: bool = True
    max_sites: int | None = None

    def __post_init__(self) -> None:
        """Validate clustering parameters."""
        if self.n_clusters is not None and int(self.n_clusters) < 1:
            raise ValueError(
                f"n_clusters must be positive, got {self.n_clusters}."
            )
        if self.distance_threshold is not None and (
            not np.isfinite(self.distance_threshold)
            or float(self.distance_threshold) < 0.0
        ):
            raise ValueError(
                "distance_threshold must be non-negative, got "
                f"{self.distance_threshold}."
            )
        if self.max_sites is not None and int(self.max_sites) < 1:
            raise ValueError(
                f"max_sites must be positive, got {self.max_sites}."
            )
        if self.per_core is not None:
            norm = {int(k): int(v) for k, v in self.per_core.items()}
            if any(v < 0 for v in norm.values()):
                raise ValueError("per_core caps must be non-negative.")
            object.__setattr__(self, "per_core", norm)

    @staticmethod
    def _site_features(
        specs: Sequence[SiteSpec],
        all_elements: Sequence[int],
    ) -> np.ndarray:
        """Build a standardized local geometric + elemental descriptor."""
        elem_idx = {z: i for i, z in enumerate(all_elements)}
        n_el = len(all_elements)
        rows: list[np.ndarray] = []
        for spec in specs:
            geom = spec.geometry
            core_pos = np.asarray(geom.core_positions, dtype=float)
            nbr_pos = np.asarray(geom.neighbor_positions, dtype=float)
            center = np.asarray(geom.center, dtype=float)
            core_d = np.linalg.norm(
                displacements_mic(core_pos - center, geom.cell, geom.pbc),
                axis=1,
            )
            nbr_d = np.linalg.norm(
                displacements_mic(nbr_pos - center, geom.cell, geom.pbc),
                axis=1,
            )
            core_hist = np.zeros(n_el, dtype=float)
            for z in np.asarray(geom.core_numbers, dtype=int).tolist():
                if z in elem_idx:
                    core_hist[elem_idx[z]] += 1.0
            core_hist /= max(1, len(geom.core_numbers))
            shell_hist = np.zeros(n_el, dtype=float)
            for z in np.asarray(geom.neighbor_numbers, dtype=int).tolist():
                if z in elem_idx:
                    shell_hist[elem_idx[z]] += 1.0
            shell_hist /= max(1, len(geom.neighbor_numbers))
            summary = np.array(
                [
                    float(geom.core_size),
                    float(len(geom.neighbor_indices)),
                    float(core_d.mean()) if core_d.size else 0.0,
                    float(core_d.max()) if core_d.size else 0.0,
                    float(nbr_d.min()) if nbr_d.size else 0.0,
                    float(nbr_d.mean()) if nbr_d.size else 0.0,
                    float(nbr_d.std()) if nbr_d.size else 0.0,
                ],
                dtype=float,
            )
            rows.append(np.concatenate([summary, core_hist, shell_hist]))
        mat = np.vstack(rows)
        scale = mat.std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1.0)
        return (mat - mat.mean(axis=0)) / scale

    def select_specs(
        self,
        specs: Sequence[SiteSpec],
    ) -> tuple[SiteSpec, ...]:
        """Cluster ``specs`` and return medoid representatives with weights."""
        if len(specs) <= 1:
            return tuple(specs)
        from scipy.cluster.hierarchy import fcluster, linkage  # noqa: PLC0415

        all_elements = sorted(
            {
                int(z)
                for spec in specs
                for z in (
                    list(spec.geometry.core_numbers)
                    + list(spec.geometry.neighbor_numbers)
                )
            }
        )
        feats = self._site_features(specs, all_elements)

        buckets: dict[tuple[Any, ...], list[int]] = {}
        for idx, spec in enumerate(specs):
            size = int(spec.geometry.core_size)
            if self.element_aware:
                el_key = tuple(
                    sorted(int(z) for z in spec.geometry.core_numbers)
                )
                bkey: tuple[Any, ...] = (size, el_key)
            else:
                bkey = (size,) if self.per_core is not None else (0,)
            buckets.setdefault(bkey, []).append(idx)

        selected: list[SiteSpec] = []
        for bkey in sorted(buckets):
            members = buckets[bkey]
            core_size = int(specs[members[0]].geometry.core_size)
            if self.per_core is not None:
                cap = int(self.per_core.get(core_size, 0))
                if cap <= 0:
                    continue
                target_k: int | None = cap
            else:
                target_k = self.n_clusters

            if len(members) == 1:
                selected.append(specs[members[0]])
                continue

            sub_feats = feats[members]
            if target_k is not None and len(members) <= target_k:
                selected.extend(specs[i] for i in members)
                continue

            z_mat = linkage(sub_feats, method="ward")
            if self.distance_threshold is not None:
                labels = fcluster(
                    z_mat,
                    t=float(self.distance_threshold),
                    criterion="distance",
                )
            else:
                k = max(1, int(target_k or len(members)))
                labels = fcluster(z_mat, t=k, criterion="maxclust")

            for cid in sorted(set(int(v) for v in labels.tolist())):
                c_local = [
                    pos
                    for pos, lab in enumerate(labels.tolist())
                    if int(lab) == cid
                ]
                c_global = [members[pos] for pos in c_local]
                # Pick medoid closest to cluster centroid in feature space.
                centroid = sub_feats[c_local].mean(axis=0)
                dists = np.linalg.norm(
                    sub_feats[c_local] - centroid[None, :], axis=1
                )
                med_idx = c_global[int(np.argmin(dists))]
                total_mult = sum(int(specs[i].multiplicity) for i in c_global)
                rep = specs[med_idx]
                selected.append(
                    SiteSpec(
                        geometry=rep.geometry,
                        sampling=rep.sampling,
                        multiplicity=total_mult,
                    )
                )

        selected.sort(
            key=lambda s: (
                int(s.geometry.core_size),
                tuple(int(i) for i in s.geometry.core_indices),
            )
        )
        if self.max_sites is not None:
            selected = selected[: int(self.max_sites)]
        return tuple(selected)

    def signature(self) -> Mapping[str, Any]:
        """Return a JSON-serialisable description of the Ward selection."""
        return {
            "kind": "ward",
            "n_clusters": self.n_clusters,
            "distance_threshold": self.distance_threshold,
            "per_core": (
                None
                if self.per_core is None
                else {int(k): int(v) for k, v in self.per_core.items()}
            ),
            "element_aware": bool(self.element_aware),
            "max_sites": self.max_sites,
        }


@dataclass(frozen=True)
class GraphAtomsSites(SiteSource):
    """Enumerate site cores from the substrate bond graph with GraphAtoms.

    With ``unique=True`` the cores are reduced to exact BLISS graph-automorphism
    orbits by default (``reduce_method="bliss"``), or Weisfeiler-Lehman classes
    (``reduce_method="wl"``).  When ``exclude_adsorbate_atoms=True`` and
    adsorbate atoms are flagged (via ``is_adsorbate`` or
    ``substrate.info["n_substrate"]``), pre-adsorbed species break surface
    symmetry while being excluded from candidate site cores.

    Attributes:
        max_ncore: Largest core size to enumerate (1 to 6).
        unique: Whether to keep one representative per symmetry class.
        selection: Deterministic cap per core size and in total, or a
            :class:`WardSiteSelection` clustering selector.
        use_graph_shell: Use the GraphAtoms neighbour lookup for the shell.
        scale: Direction-sphere scale factor, or ``None`` for the default.
        skin: Steric margin in Angstrom, or ``None`` for the default.
        sampling: Optional sampling override applied to every site.
        reduce_method: Symmetry reduction method (``"bliss"`` default or
            ``"wl"``).
        active: Optional per-atom boolean mask restricting candidate cores.
        exclude_adsorbate_atoms: Exclude adsorbate atoms from site cores while
            keeping them in the symmetry-breaking graph.
        respect_tags: Distinguish atoms by GraphAtoms tags during BLISS orbit
            reduction (automatically enabled when ``exclude_adsorbate_atoms``
            is ``True``).
    """

    max_ncore: int = 3
    unique: bool = True
    selection: SiteSelection | WardSiteSelection = field(
        default_factory=SiteSelection
    )
    use_graph_shell: bool = False
    scale: float | None = None
    skin: float | None = None
    sampling: SamplingLike | None = None
    reduce_method: Literal["wl", "bliss"] = "bliss"
    active: tuple[bool, ...] | None = None
    exclude_adsorbate_atoms: bool = False
    respect_tags: bool = False
    is_adsorbate: tuple[bool, ...] | None = None

    def __post_init__(self) -> None:
        """Validate the core size, symmetry reduction, and active mask."""
        if not 1 <= int(self.max_ncore) <= 6:
            raise ValueError(
                f"max_ncore must be in [1, 6], got {self.max_ncore}."
            )
        if self.reduce_method not in ("wl", "bliss"):
            raise ValueError(
                "reduce_method must be 'wl' or 'bliss', got "
                f"{self.reduce_method!r}."
            )
        if self.active is not None:
            object.__setattr__(
                self,
                "active",
                tuple(bool(flag) for flag in self.active),
            )
        if self.is_adsorbate is not None:
            object.__setattr__(
                self,
                "is_adsorbate",
                tuple(bool(flag) for flag in self.is_adsorbate),
            )

    def resolve(self, substrate: Atoms) -> ResolvedSites:
        """Enumerate and select the GraphAtoms sites.

        Args:
            substrate: The substrate structure.

        Returns:
            ResolvedSites: The selected sites.

        Raises:
            ValueError: If the selection removes every site.
        """
        ads_arr: np.ndarray | None = None
        if self.is_adsorbate is not None:
            ads_arr = np.asarray(self.is_adsorbate, dtype=bool)
        elif self.exclude_adsorbate_atoms:
            info_n = substrate.info.get(
                "n_clean_substrate", substrate.info.get("n_substrate")
            )
            if isinstance(info_n, (int, np.integer)) and 0 < int(info_n) < len(
                substrate
            ):
                ads_arr = np.zeros(len(substrate), dtype=bool)
                ads_arr[int(info_n) :] = True
        system = _graphatoms_system(substrate, is_adsorbate=ads_arr)
        active_arr = (
            None
            if self.active is None
            else np.asarray(self.active, dtype=bool)
        )
        eff_respect_tags = bool(
            self.respect_tags
            or (self.exclude_adsorbate_atoms and ads_arr is not None)
        )
        if self.unique:
            cores, mults = _unique_cores(
                system,
                int(self.max_ncore),
                reduce_method=self.reduce_method,
                active=active_arr,
                exclude_adsorbate_atoms=bool(self.exclude_adsorbate_atoms),
                respect_tags=eff_respect_tags,
            )
            mult_by_core = dict(zip(cores, mults, strict=True))
        else:
            cores = _all_cores(
                system,
                int(self.max_ncore),
                exclude_adsorbate_atoms=bool(self.exclude_adsorbate_atoms),
            )
            if active_arr is not None:
                cores = [
                    core
                    for core in cores
                    if all(active_arr[idx] for idx in core)
                ]
            mult_by_core = {}
        if isinstance(self.selection, SiteSelection):
            cores = list(self.selection.apply(cores))
        if len(cores) == 0:
            raise ValueError("SiteSelection removed every GraphAtoms site.")
        origin = system if self.use_graph_shell else None
        specs_tuple: tuple[SiteSpec, ...] = tuple(
            SiteSpec(
                build_site(
                    substrate,
                    core,
                    origin=origin,
                    scale=self.scale,
                    skin=self.skin,
                ),
                sampling=self.sampling,
                multiplicity=mult_by_core.get(core, 1),
            )
            for core in cores
        )
        if isinstance(self.selection, WardSiteSelection):
            specs_tuple = self.selection.select_specs(specs_tuple)
            if len(specs_tuple) == 0:
                raise ValueError(
                    "WardSiteSelection removed every GraphAtoms site."
                )
        policy: dict[str, Any] = {
            "kind": "graphatoms",
            "n": len(specs_tuple),
            "max_ncore": int(self.max_ncore),
            "unique": bool(self.unique),
            "reduce_method": self.reduce_method,
            "use_graph_shell": bool(self.use_graph_shell),
            "selection": dict(self.selection.signature()),
            "scale": self.scale,
            "skin": self.skin,
        }
        if self.exclude_adsorbate_atoms:
            policy["exclude_adsorbate_atoms"] = True
        if eff_respect_tags:
            policy["respect_tags"] = True
        return ResolvedSites(specs_tuple, policy)


def _environment_key(site: SiteGeometry, substrate: Atoms) -> str:
    """Return a key of the local environment of one site.

    The key is the value-sorted bond-list hash of the compact core atoms
    together with all periodic images of their first-neighbour shell within a
    local sphere around the site centre. Replicating periodic images around
    the centre avoids Wigner-Seitz ±0.5 tie-breaking splits on small
    supercells (such as ``2x2`` slabs). Core atoms are tagged by an offset on
    their atomic number so a core and a shell atom of the same element are
    not confused.
    """
    from adsorption.base import canonical_key  # noqa: PLC0415

    center = np.asarray(site.center, dtype=float)
    core = np.asarray(site.core_indices, dtype=int)
    core_pos = np.asarray(substrate.positions[core], dtype=float)
    core_nums = np.asarray(substrate.numbers[core], dtype=int) + 200

    if is_periodic(site.cell, site.pbc):
        assert site.cell is not None
        core_rel = displacements_mic(core_pos - center, site.cell, site.pbc)
        # Replicate all substrate atoms within a local sphere around center
        # so ±L/2 boundary neighbors appear symmetrically on both sides.
        # Choose the cutoff at the midpoint of the largest gap > 0.05 A in
        # [env_radius, env_radius + 0.6] to avoid float-noise shell splits.
        all_pos = np.asarray(substrate.positions, dtype=float)
        all_nums = np.asarray(substrate.numbers, dtype=int)
        base_rel = displacements_mic(all_pos - center, site.cell, site.pbc)
        env_radius = max(
            float(np.linalg.norm(core_rel, axis=1).max()) + 3.2,
            4.0,
        )
        hi_radius = env_radius + 0.6
        shifts = lattice_shifts(site.cell, site.pbc, hi_radius + 0.5)
        img_rel = (base_rel[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        img_nums = np.tile(all_nums, len(shifts))
        img_d = np.linalg.norm(img_rel, axis=1)
        band = np.sort(img_d[(img_d >= env_radius) & (img_d <= hi_radius)])
        cutoff = env_radius
        if band.size >= 2:
            gaps = np.diff(band)
            best_gap = int(np.argmax(gaps))
            if float(gaps[best_gap]) > 0.05:
                cutoff = 0.5 * float(band[best_gap] + band[best_gap + 1])
        in_sphere = img_d <= cutoff
        img_rel = img_rel[in_sphere]
        img_nums = img_nums[in_sphere]
        # Exclude exact positions of the compact core atoms from the shell set.
        d_to_core = np.linalg.norm(
            img_rel[:, None, :] - core_rel[None, :, :], axis=-1
        )
        not_core = d_to_core.min(axis=1) > 1e-4
        pts = np.vstack((core_rel, img_rel[not_core]))
        nums = np.concatenate((core_nums, img_nums[not_core]))
    else:
        shell = np.asarray(site.neighbor_indices, dtype=int)
        shell_pos = np.asarray(substrate.positions[shell], dtype=float)
        shell_nums = np.asarray(substrate.numbers[shell], dtype=int)
        pts = np.vstack((core_pos - center, shell_pos - center))
        nums = np.concatenate((core_nums, shell_nums))
    local = Atoms(numbers=nums, positions=pts)
    return canonical_key(local, cutoff=6.0, resolution=0.05)


@dataclass(frozen=True)
class AutoSites(SiteSource):
    """The default site policy: unique sites of the exposed surface.

    For a periodic substrate every outer 1-, 2- and 3-core site of the bond
    graph is enumerated, restricted to cores whose atoms all belong to the
    top layer (within ``tolerance`` of the highest atom), and reduced to one
    representative per local environment, so a perfect terrace yields one
    top, one bridge and the two hollow sites instead of one site per lattice
    atom. For a non-periodic structure the symmetry-unique GraphAtoms sites
    are used, since a cluster exposes every facet.

    Attributes:
        max_ncore: Largest core size to enumerate.
        tolerance: Height tolerance of the top layer, in Angstrom.
        scale: Direction-sphere scale factor, or ``None`` for the default.
        skin: Steric margin in Angstrom, or ``None`` for the default.
        sampling: Optional sampling override applied to every site.
    """

    max_ncore: int = 3
    tolerance: float = 0.5
    scale: float | None = None
    skin: float | None = None
    sampling: SamplingLike | None = None

    def resolve(self, substrate: Atoms) -> ResolvedSites:
        """Resolve the unique exposed sites of the substrate.

        Args:
            substrate: The substrate structure.

        Returns:
            ResolvedSites: The ordered site set.

        Raises:
            ValueError: If no site survives the top-layer restriction.
        """
        cell = np.asarray(substrate.cell.array, dtype=float)
        pbc = np.asarray(substrate.pbc, dtype=bool)
        if not is_periodic(cell, pbc):
            resolved = GraphAtomsSites(
                max_ncore=int(self.max_ncore),
                unique=True,
                scale=self.scale,
                skin=self.skin,
                sampling=self.sampling,
            ).resolve(substrate)
            policy = dict(resolved.policy)
            policy.update({"kind": "auto", "periodic": False})
            return ResolvedSites(resolved.specs, policy, resolved.digest)
        every = GraphAtomsSites(
            max_ncore=int(self.max_ncore),
            unique=False,
            scale=self.scale,
            skin=self.skin,
            sampling=self.sampling,
        ).resolve(substrate)
        heights = np.asarray(substrate.positions[:, 2], dtype=float)
        top = heights >= heights.max() - float(self.tolerance)
        key_to_idx: dict[str, int] = {}
        specs: list[SiteSpec] = []
        counts: list[int] = []
        for spec in every.specs:
            core_idx = np.asarray(spec.geometry.core_indices, dtype=int)
            if not np.all(top[core_idx]):
                continue
            cand_specs: list[SiteSpec] = [spec]
            if len(core_idx) >= 2:
                alt_centers = compact_core_centers(
                    np.asarray(substrate.positions[core_idx], dtype=float),
                    cell,
                    pbc,
                )
                if len(alt_centers) > 1:
                    cand_specs = [
                        SiteSpec(
                            build_site(
                                substrate,
                                core_idx,
                                scale=self.scale,
                                skin=self.skin,
                                center_hint=ctr,
                            ),
                            sampling=self.sampling,
                            multiplicity=spec.multiplicity,
                        )
                        for ctr in alt_centers
                    ]
            for cand in cand_specs:
                key = _environment_key(cand.geometry, substrate)
                existing = key_to_idx.get(key)
                if existing is not None:
                    counts[existing] += int(cand.multiplicity)
                    continue
                key_to_idx[key] = len(specs)
                specs.append(cand)
                counts.append(int(cand.multiplicity))
        if len(specs) == 0:
            raise ValueError("AutoSites found no top-layer site.")
        specs = [
            replace(spec, multiplicity=count)
            for spec, count in zip(specs, counts, strict=True)
        ]
        policy = {
            "kind": "auto",
            "version": 2,
            "periodic": True,
            "n": len(specs),
            "max_ncore": int(self.max_ncore),
            "tolerance": float(self.tolerance),
            "scale": self.scale,
            "skin": self.skin,
        }
        return ResolvedSites(tuple(specs), policy)
