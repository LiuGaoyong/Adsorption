"""External adsorption site finders (pymatgen and acat) as SiteSources."""

from __future__ import annotations

import contextlib
import importlib.util
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from ase import Atoms

from adsorption.geometry.mic import displacements_mic
from adsorption.geometry.site import build_site
from adsorption.geometry.site_sources import (
    ResolvedSites,
    SiteSelection,
    SiteSource,
    SiteSpec,
)

__all__ = [
    "AcatSites",
    "AdsorptionSite",
    "PymatgenSites",
    "find_sites_acat",
    "find_sites_pymatgen",
]

_PMG_SIZE = {"ontop": 1, "bridge": 2, "hollow": 3}

_ACAT_PATCH_LOCK = threading.Lock()
_ACAT_PATCH_DEPTH = 0
_ACAT_PATCH_ADDED = False


class AdsorptionSite:
    """One adsorption site discovered by an external finder.

    Attributes:
        kind: Site type, e.g. ``"ontop"``, ``"bridge"``, ``"fcc"``.
        position: Cartesian position, shape ``(3,)``.
        indices: Sorted surface atom indices forming the site.
        normal: Unit surface normal, or ``None`` when unknown.
    """

    __slots__ = ("indices", "kind", "normal", "position")

    def __init__(
        self,
        kind: str,
        position: np.ndarray,
        indices: Sequence[int] | np.ndarray,
        normal: np.ndarray | None = None,
    ) -> None:
        """Store site metadata."""
        self.kind = str(kind)
        self.position = np.asarray(position, dtype=float).reshape(3)
        self.indices = np.sort(np.asarray(indices, dtype=int).ravel())
        self.normal = (
            None
            if normal is None
            else np.asarray(normal, dtype=float).reshape(3)
        )

    def __repr__(self) -> str:
        """Return a compact representation."""
        return (
            f"AdsorptionSite(kind={self.kind!r}, "
            f"indices={self.indices.tolist()}, "
            f"position={np.round(self.position, 3).tolist()})"
        )


def _as_atoms(obj: Any) -> Atoms:
    if isinstance(obj, Atoms):
        return obj.copy()
    if hasattr(obj, "to_ase"):
        return obj.to_ase()
    raise TypeError(f"Expected ase.Atoms or object with to_ase(), got {obj!r}.")


def find_sites_pymatgen(
    obj: Any,
    *,
    distance: float = 0.0,
    symm_reduce: float = 0.0,
    near_reduce: float = 0.01,
    positions: Sequence[str] = ("ontop", "bridge", "hollow"),
    no_obtuse_hollow: bool = True,
) -> list[AdsorptionSite]:
    """Enumerate adsorption sites of a periodic slab using pymatgen.

    Args:
        obj: Periodic slab (``ase.Atoms`` or ``GraphAtoms`` object).
        distance: Height above surface plane in Angstrom.
        symm_reduce: Symmetry tolerance; ``0`` keeps every site.
        near_reduce: Merge sites closer than this distance.
        positions: Site kinds to search.
        no_obtuse_hollow: Drop hollows of obtuse surface triangles.

    Returns:
        list[AdsorptionSite]: Discovered sites in pymatgen order.
    """
    try:
        from pymatgen.analysis.adsorption import AdsorbateSiteFinder
        from pymatgen.io.ase import AseAtomsAdaptor
    except ImportError as exc:
        raise ImportError(
            "pymatgen site finding needs `pip install 'adsorption[pymatgen]'`."
        ) from exc

    atoms = _as_atoms(obj)
    if not atoms.pbc[:2].all():
        raise ValueError("pymatgen site finding needs a slab periodic in a, b.")
    atoms.pbc = True
    finder = AdsorbateSiteFinder(
        AseAtomsAdaptor.get_structure(atoms)  # type: ignore[arg-type]
    )
    found = finder.find_adsorption_sites(
        distance=distance,
        symm_reduce=symm_reduce,
        near_reduce=near_reduce,
        positions=list(positions),
        no_obtuse_hollow=no_obtuse_hollow,
    )
    props = finder.slab.site_properties["surface_properties"]
    surface = np.flatnonzero(np.asarray(props) == "surface")
    normal = np.asarray(finder.mvec, dtype=float)
    raw_sites: list[tuple[str, np.ndarray, int | None]] = []
    for kind in positions:
        k = _PMG_SIZE.get(kind)
        for pos in found.get(kind, []):
            raw_sites.append((kind, np.asarray(pos, dtype=float), k))

    indices_list: list[np.ndarray] = [np.empty(0, dtype=int) for _ in raw_sites]
    if len(surface) and raw_sites:
        site_pos = np.vstack([p for _, p, _ in raw_sites])
        surf_pos = np.asarray(atoms.positions[surface], dtype=float)
        diff = surf_pos[None, :, :] - site_pos[:, None, :]
        mic_diff = displacements_mic(
            diff,
            atoms.cell.array,
            np.asarray(atoms.pbc, dtype=bool),
        )
        dists = np.linalg.norm(mic_diff, axis=-1)
        for row_idx, (_, _, k) in enumerate(raw_sites):
            if k is None:
                continue
            row_d = dists[row_idx]
            order = np.argsort(row_d)
            if k >= 2 and len(order) >= k:
                # Include all equidistant nearest surface atoms so 4-fold
                # hollows (which pymatgen labels as diagonal "bridge" or
                # "hollow" sites on fcc(100)) retain all 4 core atoms.
                d_min = float(row_d[order[0]])
                equidistant = order[row_d[order] <= d_min + 0.15]
                chosen = equidistant if len(equidistant) >= k else order[:k]
                indices_list[row_idx] = surface[chosen]
            else:
                indices_list[row_idx] = surface[order[:k]]
    return [
        AdsorptionSite(kind, pos, idxs, normal)
        for (kind, pos, _), idxs in zip(raw_sites, indices_list, strict=True)
    ]


@contextlib.contextmanager
def _numpy2_compat_for_acat() -> Iterator[None]:
    """Provide ``np.in1d`` (removed in NumPy 2) while acat runs."""
    global _ACAT_PATCH_DEPTH, _ACAT_PATCH_ADDED
    with _ACAT_PATCH_LOCK:
        if not _ACAT_PATCH_ADDED and "in1d" not in np.__dict__:
            np.in1d = np.isin  # type: ignore[attr-defined]
            _ACAT_PATCH_ADDED = True
        _ACAT_PATCH_DEPTH += 1
    try:
        yield
    finally:
        with _ACAT_PATCH_LOCK:
            _ACAT_PATCH_DEPTH -= 1
            if _ACAT_PATCH_DEPTH == 0 and _ACAT_PATCH_ADDED:
                with contextlib.suppress(AttributeError):
                    del np.in1d  # type: ignore[attr-defined]
                _ACAT_PATCH_ADDED = False


def find_sites_acat(
    obj: Any,
    *,
    kind: Literal["slab", "cluster"] = "slab",
    surface: str | None = None,
    **kwargs: Any,
) -> list[AdsorptionSite]:
    """Enumerate adsorption sites with acat.

    Args:
        obj: Periodic slab or nanoparticle (``ase.Atoms`` or ``GraphAtoms``).
        kind: ``"slab"`` or ``"cluster"``.
        surface: Slab facet such as ``"fcc111"`` (required for slabs).
        **kwargs: Forwarded to ``SlabAdsorptionSites`` or
            ``ClusterAdsorptionSites``.

    Returns:
        list[AdsorptionSite]: Discovered sites.
    """
    try:
        import acat  # type: ignore[import-not-found] # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "acat site finding needs `pip install 'adsorption[acat]'`."
        ) from exc
    atoms = _as_atoms(obj)
    with _numpy2_compat_for_acat():
        from acat.adsorption_sites import (  # type: ignore[import-not-found]
            ClusterAdsorptionSites,
            SlabAdsorptionSites,
        )

        if kind == "slab":
            if surface is None:
                raise ValueError("acat slabs need `surface`, e.g. 'fcc111'.")
            finder = SlabAdsorptionSites(atoms, surface=surface, **kwargs)
        elif kind == "cluster":
            if importlib.util.find_spec("asap3") is None:
                raise ImportError(
                    "acat ClusterAdsorptionSites needs `asap3`, which is not "
                    "installed."
                )
            finder = ClusterAdsorptionSites(atoms, **kwargs)
        else:
            raise ValueError(f"kind must be 'slab' or 'cluster', got {kind!r}.")
        raw = finder.get_sites()
    return [
        AdsorptionSite(s["site"], s["position"], s["indices"], s.get("normal"))
        for s in raw
    ]


@dataclass(frozen=True)
class PymatgenSites(SiteSource):
    """Enumerate periodic slab sites via pymatgen ``AdsorbateSiteFinder``."""

    symm_reduce: float = 0.01
    near_reduce: float = 0.01
    positions: tuple[str, ...] = ("ontop", "bridge", "hollow")
    no_obtuse_hollow: bool = True
    selection: SiteSelection = field(default_factory=SiteSelection)
    scale: float | None = None
    skin: float | None = None
    sampling: Any = None

    def resolve(self, substrate: Atoms) -> ResolvedSites:
        """Resolve pymatgen adsorption sites into :class:`ResolvedSites`."""
        found = find_sites_pymatgen(
            substrate,
            distance=0.0,
            symm_reduce=float(self.symm_reduce),
            near_reduce=float(self.near_reduce),
            positions=self.positions,
            no_obtuse_hollow=bool(self.no_obtuse_hollow),
        )
        cell = np.asarray(substrate.cell.array, dtype=float)
        pbc = np.asarray(substrate.pbc, dtype=bool)
        entries: list[tuple[tuple[int, ...], np.ndarray]] = []
        for site in found:
            if len(site.indices) == 0:
                continue
            core = tuple(sorted(int(i) for i in site.indices))
            pos = np.asarray(site.position, dtype=float).reshape(3)
            # Keep distinct periodic realizations of identical core tuples
            # (e.g. fcc vs hcp hollows on a 2x2 close-packed slab).
            is_dup = any(
                prev_core == core
                and float(
                    np.linalg.norm(displacements_mic(pos - prev_pos, cell, pbc))
                )
                <= 1e-3
                for prev_core, prev_pos in entries
            )
            if not is_dup:
                entries.append((core, pos))
        entries = self.selection.apply_entries(
            entries, core_fn=lambda item: item[0]
        )
        if not entries:
            raise ValueError("SiteSelection removed every pymatgen site.")
        specs = tuple(
            SiteSpec(
                build_site(
                    substrate,
                    core,
                    scale=self.scale,
                    skin=self.skin,
                    max_core_size=max(4, len(core)),
                    center_hint=pos,
                ),
                sampling=self.sampling,
            )
            for core, pos in entries
        )
        return ResolvedSites(specs, policy=dict(self.signature()))

    def signature(self) -> Mapping[str, Any]:
        """Return a JSON-serializable signature."""
        return {
            "kind": "pymatgen",
            "symm_reduce": float(self.symm_reduce),
            "near_reduce": float(self.near_reduce),
            "positions": list(self.positions),
            "no_obtuse_hollow": bool(self.no_obtuse_hollow),
            "selection": dict(self.selection.signature()),
        }


@dataclass(frozen=True)
class AcatSites(SiteSource):
    """Enumerate slab or cluster adsorption sites via ``acat``."""

    kind: Literal["slab", "cluster"] = "slab"
    surface: str | None = None
    selection: SiteSelection = field(default_factory=SiteSelection)
    scale: float | None = None
    skin: float | None = None
    sampling: Any = None

    def resolve(self, substrate: Atoms) -> ResolvedSites:
        """Resolve acat adsorption sites into :class:`ResolvedSites`."""
        found = find_sites_acat(
            substrate, kind=self.kind, surface=self.surface
        )
        cell = np.asarray(substrate.cell.array, dtype=float)
        pbc = np.asarray(substrate.pbc, dtype=bool)
        entries: list[tuple[tuple[int, ...], np.ndarray]] = []
        for site in found:
            if len(site.indices) == 0:
                continue
            core = tuple(sorted(int(i) for i in site.indices))
            pos = np.asarray(site.position, dtype=float).reshape(3)
            # Keep distinct periodic realizations of identical core tuples
            # (e.g. fcc vs hcp hollows on a 2x2 close-packed slab).
            is_dup = any(
                prev_core == core
                and float(
                    np.linalg.norm(displacements_mic(pos - prev_pos, cell, pbc))
                )
                <= 1e-3
                for prev_core, prev_pos in entries
            )
            if not is_dup:
                entries.append((core, pos))
        selected = self.selection.apply_entries(
            entries, core_fn=lambda item: item[0]
        )
        if not selected:
            raise ValueError("SiteSelection removed every acat site.")
        specs = tuple(
            SiteSpec(
                build_site(
                    substrate,
                    core,
                    scale=self.scale,
                    skin=self.skin,
                    max_core_size=max(4, len(core)),
                    center_hint=pos,
                ),
                sampling=self.sampling,
            )
            for core, pos in selected
        )
        return ResolvedSites(specs, policy=dict(self.signature()))

    def signature(self) -> Mapping[str, Any]:
        """Return a JSON-serializable signature."""
        return {
            "kind": "acat",
            "acat_kind": self.kind,
            "surface": self.surface,
            "selection": dict(self.selection.signature()),
        }
