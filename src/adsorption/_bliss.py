"""Fast bliss key that matches the graphatoms one byte for byte.

:func:`adsorption.dedup.bliss_key` used to build a full
:class:`graphatoms.system.System` twice per structure; the pydantic
validation of those objects cost more than the canonical labelling itself.
This module runs the same steps on plain arrays:

1. bonds by one of the rules of
   :func:`graphatoms.geometry.bond_list.bond_list` (see :class:`BondRule`):
   the "raw" covalent-radius rule or a pymatgen ``NearNeighbors`` strategy;
2. one row per bond, ``(min, max)``, sorted;
3. vertex colours ``CN * 200 + Z``;
4. the bliss canonical form hashed by graphatoms itself;
5. optionally the per-atom bond-length signature of
   :meth:`graphatoms.system.graph.SysGraph.get_distance_signature`.

``src/tests/test_bliss_key.py`` checks the result against graphatoms.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from arrayff.neighbors import neighbor_list
from ase import Atoms
from ase.data import covalent_radii
from ase.geometry import find_mic

__all__ = ["BondRule", "fast_bliss_key"]

_SELF_LOOP = (
    "The `pair` should not contain self-loop bonds. It is typically caused "
    "by the structure is periodic and contains too less atoms "
    "(bulk? surface? etc). "
)
"""The graphatoms error text, kept so both paths fail the same way."""

# pymatgen strategies that graphatoms refuses, by periodicity.
_NOT_FOR_MOLECULES = (
    "VoronoiNN",
    "IsayevNN",
    "CrystalNN",
    "MinimumVIRENN",
    "BrunnerNNReal",
    "BrunnerNNRelative",
    "BrunnerNNReciprocal",
)
_NOT_FOR_CRYSTALS = ("CovalentBondNN", "OpenBabelNN")


@dataclass(frozen=True)
class BondRule:
    """How bonds are perceived, mirroring graphatoms' ``parse_bonds``.

    Attributes:
        method: ``"raw"`` bonds a pair when
            ``1e-3 < d < (r_i + r_j) * multiply_factor + plus_factor`` with
            ASE covalent radii; ``"pymatgen"`` asks a pymatgen
            ``NearNeighbors`` strategy.
        plus_factor: Additive tolerance of the raw rule in Angstrom.
        multiply_factor: Multiplicative tolerance of the raw rule.
        strategy: The pymatgen ``NearNeighbors`` instance.
        config: JSON-safe description used in filter signatures.
    """

    method: Literal["raw", "pymatgen"] = "raw"
    plus_factor: float = 0.3
    multiply_factor: float = 1.0
    strategy: Any = field(default=None, compare=False)
    config: Mapping[str, Any] = field(default_factory=dict, compare=False)

    @classmethod
    def from_config(
        cls, bonds: BondRule | Mapping[str, Any] | None
    ) -> BondRule:
        """Build a rule from a graphatoms-style ``parse_bonds`` mapping.

        Args:
            bonds: ``None`` for the graphatoms default (``raw``, 0.3, 1.0),
                a rule, or a mapping ``{"method": ..., "cfg": ...}``. For
                ``"raw"`` the ``cfg`` keys are ``plus_factor`` and
                ``multiply_factor``. For ``"pymatgen"`` the ``cfg`` is a
                ``NearNeighbors`` instance (what Hydra builds from a nested
                ``_target_``) or a mapping with ``_target_`` and the
                strategy arguments.

        Returns:
            BondRule: The rule.

        Raises:
            ValueError: If the method or a ``cfg`` key is unknown.
            TypeError: If the pymatgen ``cfg`` does not build a
                ``NearNeighbors``.
        """
        if bonds is None:
            return cls(config={"method": "raw"})
        if isinstance(bonds, BondRule):
            return bonds
        if not isinstance(bonds, Mapping):
            raise TypeError(f"bonds must be a mapping, got {type(bonds)}.")
        method = str(bonds.get("method", "raw")).strip().lower()
        unknown = set(bonds) - {"method", "cfg"}
        if unknown:
            raise ValueError(f"Unknown bonds keys: {sorted(unknown)}.")
        cfg = bonds.get("cfg")
        if method == "raw":
            cfg = _plain(cfg) if cfg is not None else {}
            if not isinstance(cfg, Mapping):
                raise TypeError("The raw bonds cfg must be a mapping.")
            extra = set(cfg) - {"plus_factor", "multiply_factor"}
            if extra:
                raise ValueError(
                    f"Unknown raw bonds cfg keys: {sorted(extra)}."
                )
            plus = float(cfg.get("plus_factor", 0.3))
            multiply = float(cfg.get("multiply_factor", 1.0))
            return cls(
                "raw",
                plus,
                multiply,
                config={
                    "method": "raw",
                    "plus_factor": plus,
                    "multiply_factor": multiply,
                },
            )
        if method == "pymatgen":
            strategy, description = _pymatgen_strategy(cfg)
            return cls(
                "pymatgen",
                strategy=strategy,
                config={"method": "pymatgen", "cfg": description},
            )
        raise ValueError(
            f"The method of `{method}` is not supported. "
            "Please use `raw` or `pymatgen`."
        )

    @property
    def is_default(self) -> bool:
        """Return whether this is graphatoms' default raw rule."""
        return (
            self.method == "raw"
            and self.plus_factor == 0.3
            and self.multiply_factor == 1.0
        )

    def reach(self, numbers: np.ndarray) -> float:
        """Return the neighbour-search radius of the raw rule."""
        max_cov = float(np.max(covalent_radii[numbers]))
        reach = 2 * max_cov * self.multiply_factor + self.plus_factor + 1e-6
        if not np.isfinite(reach):
            reach = 2 * max_cov + 5  # graphatoms' fallback radius
        return max(reach, 1e-3)

    def bond_length(self, r_i: np.ndarray, r_j: np.ndarray) -> np.ndarray:
        """Return the raw-rule bond threshold of radius pairs."""
        return (r_i + r_j) * self.multiply_factor + self.plus_factor


def _plain(value: Any) -> Any:
    """Return a plain container for an OmegaConf node, else the value."""
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf  # noqa: PLC0415
    except ImportError:  # pragma: no cover - hydra-core is a dependency
        return value
    if isinstance(value, DictConfig | ListConfig):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _describe(strategy: Any) -> dict[str, Any]:
    """Return a ``_target_`` mapping that rebuilds a strategy instance.

    Hydra builds the nested ``_target_`` before the filter sees it, so the
    arguments are read back from the instance: every constructor argument
    that the strategy stores under the same attribute name and that is
    JSON-safe. A filter signature then tells two tolerances apart.
    """
    import inspect  # noqa: PLC0415
    import json  # noqa: PLC0415

    kind = type(strategy)
    description: dict[str, Any] = {
        "_target_": f"{kind.__module__}.{kind.__qualname__}"
    }
    try:
        names = list(inspect.signature(kind.__init__).parameters)[1:]
    except (TypeError, ValueError):
        return description
    for name in names:
        if not hasattr(strategy, name):
            continue
        value = getattr(strategy, name)
        if isinstance(value, tuple):
            value = list(value)
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        description[name] = value
    return description


def _pymatgen_strategy(cfg: Any) -> tuple[Any, dict[str, Any]]:
    """Return the ``NearNeighbors`` instance and a JSON description."""
    try:
        from pymatgen.analysis.local_env import NearNeighbors  # noqa: PLC0415
    except ImportError:  # moved in newer pymatgen, as in graphatoms
        from pymatgen.core.local_env import NearNeighbors  # noqa: PLC0415
    cfg = _plain(cfg)
    if isinstance(cfg, Mapping):
        if "_target_" not in cfg:
            raise ValueError("The pymatgen bonds cfg must declare '_target_'.")
        from hydra.utils import instantiate  # noqa: PLC0415

        strategy = instantiate(dict(cfg))
        description = dict(cfg)
    else:
        strategy = cfg
        description = _describe(strategy)
    if not isinstance(strategy, NearNeighbors):
        raise TypeError(
            "The pymatgen bonds cfg must build a pymatgen NearNeighbors, "
            f"got {type(strategy).__name__}."
        )
    if type(strategy).__name__ == "CutOffDictNN":
        raise RuntimeError(
            "The pymatgen.core.local_env.CutOffDictNN is not supported."
        )
    return strategy, description


def _periodic(atoms: Atoms) -> tuple[np.ndarray | None, np.ndarray]:
    """Return the cell and pbc mask the way graphatoms stores them."""
    cell = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    has_vector = np.linalg.norm(cell, axis=1) > 1e-6
    if not np.any(has_vector & pbc):
        return None, np.zeros(3, dtype=bool)
    return cell, pbc


def _rows(pair: np.ndarray) -> np.ndarray:
    """Return bond rows as ``(min, max)``, unique and sorted."""
    pair = np.asarray(pair, dtype=np.int64).reshape(-1, 2)
    if np.any(pair[:, 0] == pair[:, 1]):
        raise RuntimeError(_SELF_LOOP)
    if len(pair) == 0:
        return pair
    return np.unique(np.sort(pair, axis=1), axis=0)


def _view(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray | None,
    pbc: np.ndarray,
) -> Atoms:
    """Return the ASE structure graphatoms hands to its bond perception."""
    return Atoms(
        numbers=numbers,
        positions=positions,
        cell=np.zeros((3, 3)) if cell is None else cell,
        pbc=pbc,
    )


def _pymatgen_bonds(view: Atoms, rule: BondRule) -> np.ndarray:
    """Return the bonds of a pymatgen strategy, as graphatoms finds them."""
    from pymatgen.io.ase import AseAtomsAdaptor  # noqa: PLC0415

    try:
        from pymatgen.analysis.graphs import (  # noqa: PLC0415
            MoleculeGraph,
            StructureGraph,
        )
    except ImportError:  # moved in newer pymatgen, as in graphatoms
        from pymatgen.core.graphs import (  # noqa: PLC0415
            MoleculeGraph,
            StructureGraph,
        )

    molecule = np.sum(view.cell.array.any(1) & view.pbc) == 0
    name = type(rule.strategy).__name__
    if (molecule and name in _NOT_FOR_MOLECULES) or (
        not molecule and name in _NOT_FOR_CRYSTALS
    ):
        raise RuntimeError(
            f"The pymatgen of `{name}` is not supported for "
            f"{'non' if molecule else ''}periodic system."
        )
    from pymatgen.core.structure import Molecule, Structure  # noqa: PLC0415

    obj = AseAtomsAdaptor.get_structure(
        atoms=view, cls=Molecule if molecule else Structure
    )
    graph_cls = MoleculeGraph if molecule else StructureGraph
    graph = graph_cls.from_local_env_strategy(obj, rule.strategy)
    edges = np.asarray(list(graph.graph.edges(data=False)), dtype=np.int64)
    return edges.reshape(-1, 2)


def _bonds(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray | None,
    pbc: np.ndarray,
    rule: BondRule,
) -> np.ndarray:
    """Return the ``(nbonds, 2)`` bond rows, ``i < j`` and sorted."""
    n = len(numbers)
    if n == 0 or (n == 1 and cell is None):
        return np.zeros((0, 2), dtype=np.int64)
    view = _view(numbers, positions, cell, pbc)
    if rule.method == "pymatgen":
        return _rows(_pymatgen_bonds(view, rule))
    i, j, d = neighbor_list(
        "ijd", view, rule.reach(numbers), self_interaction=False, bothways=False
    )
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    d = np.asarray(d, dtype=float)
    radii = covalent_radii[numbers]
    mask = (d > 1e-3) & (d < rule.bond_length(radii[i], radii[j]))
    return _rows(np.column_stack([i[mask], j[mask]]))


def _distance_signature(
    pair: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray | None,
    pbc: np.ndarray,
    numbers: np.ndarray,
    coordination: np.ndarray,
    digits: int,
) -> str:
    """Return graphatoms' permutation-invariant bond-length signature."""
    from graphatoms.utils.bytestool import hash_string  # noqa: PLC0415

    source, target = pair[:, 0], pair[:, 1]
    delta = positions[target] - positions[source]
    if cell is not None:
        delta, _ = find_mic(delta, cell, pbc=pbc)
    # graphatoms stores the lengths as float32 before rounding them.
    lengths = np.linalg.norm(delta, axis=1).astype("float32")
    quantized = np.round(lengths.astype("float64"), digits)
    # The text of every bond and line is the one graphatoms builds with
    # np.char (codepoint order of the colour strings, "%08.<d>f" lengths);
    # plain Python strings produce the same bytes several times faster.
    colour = [
        f"{z}-{c}-"
        for z, c in zip(numbers.tolist(), coordination.tolist(), strict=True)
    ]
    form = f"{{:08.{digits}f}}"
    per_atom: list[list[str]] = [[] for _ in colour]
    rows = zip(
        source.tolist(), target.tolist(), quantized.tolist(), strict=True
    )
    for i, j, d in rows:
        ci, cj = colour[i], colour[j]
        head = f"{cj}~{ci}:" if ci > cj else f"{ci}~{cj}:"
        text = head + form.format(d)
        per_atom[i].append(text)
        per_atom[j].append(text)
    lines = [
        f"{colour[k]}#" + "|".join(sorted(texts))
        for k, texts in enumerate(per_atom)
    ]
    return hash_string("\n".join(sorted(lines)))


class _SubstrateBonds:
    """Cached substrate bonds and an image tree for the cross bonds.

    The substrate is rigid across the trials of one campaign, so its own bonds
    are found once. A trial then only searches the bonds that involve an
    adsorbate atom: the wrapped adsorbate is queried against a KD-tree of the
    periodic images of the wrapped substrate, and the adsorbate-adsorbate
    pairs are enumerated over the same lattice translations. Any image within
    the bond length makes a bond, which is the set semantics of graphatoms.
    """

    def __init__(
        self,
        substrate: Atoms,
        cell: np.ndarray | None,
        pbc: np.ndarray,
        reach: float,
        rule: BondRule,
    ) -> None:
        from scipy.spatial import cKDTree  # noqa: PLC0415

        numbers = np.asarray(substrate.numbers, dtype=np.int64)
        positions = np.asarray(substrate.positions, dtype=float)
        self.n = len(numbers)
        self.rule = rule
        self.radii = covalent_radii[numbers]
        self.pair = _bonds(numbers, positions, cell, pbc, rule)
        self.reach = float(reach)
        self.pbc = pbc
        if cell is None:
            self.cell = None
            self.inverse = None
            self.shifts = np.zeros((1, 3))
            wrapped = positions
        else:
            self.cell = cell
            self.inverse = np.linalg.inv(cell)
            spacing = 1.0 / np.linalg.norm(self.inverse.T, axis=1)
            steps = np.where(pbc, 1 + np.ceil(reach / spacing), 0).astype(int)
            grid = np.array(
                np.meshgrid(
                    *[np.arange(-s, s + 1) for s in steps], indexing="ij"
                )
            ).reshape(3, -1).T
            self.shifts = grid @ cell
            wrapped = self.wrap(positions)
        images = wrapped[None, :, :] + self.shifts[:, None, :]
        self.owner = np.tile(np.arange(self.n), len(self.shifts))
        self.tree = cKDTree(images.reshape(-1, 3))

    def wrap(self, positions: np.ndarray) -> np.ndarray:
        """Wrap positions into the cell along the periodic axes."""
        if self.inverse is None:
            return positions
        frac = positions @ self.inverse
        frac[:, self.pbc] -= np.floor(frac[:, self.pbc])
        return frac @ self.cell

    def bonds(self, numbers: np.ndarray, adsorbate: np.ndarray) -> np.ndarray:
        """Return every bond of the structure, ``(min, max)`` and sorted."""
        n_ads = len(adsorbate)
        r_ads = covalent_radii[numbers[self.n :]]
        points = self.wrap(adsorbate)
        # Substrate-adsorbate bonds.
        found = self.tree.query_ball_point(points, self.reach)
        counts = np.fromiter(
            (len(f) for f in found), dtype=int, count=n_ads
        )
        rows = [self.pair]
        if counts.sum():
            image = np.concatenate([np.asarray(f, dtype=int) for f in found])
            ads = np.repeat(np.arange(n_ads), counts)
            sub = self.owner[image]
            d = np.linalg.norm(points[ads] - self.tree.data[image], axis=1)
            limit = self.rule.bond_length(self.radii[sub], r_ads[ads])
            mask = (d > 1e-3) & (d < limit)
            rows.append(np.column_stack([sub[mask], self.n + ads[mask]]))
        # Adsorbate-adsorbate bonds over every lattice translation.
        delta = points[None, :, :] - points[:, None, :]
        vectors = delta[None, :, :, :] + self.shifts[:, None, None, :]
        d = np.linalg.norm(vectors, axis=-1)
        bond = self.rule.bond_length(r_ads[:, None], r_ads[None, :])
        mask = (d > 1e-3) & (d < bond[None, :, :])
        _, i, j = np.nonzero(mask)
        rows.append(np.column_stack([self.n + i, self.n + j]))
        return _rows(np.concatenate(rows))


_BLOCKS: dict[tuple, _SubstrateBonds] = {}
_SEEN: set[tuple] = set()
_CACHE_LIMIT = 16


def _substrate_bonds(
    atoms: Atoms,
    n_substrate: int,
    cell: np.ndarray | None,
    pbc: np.ndarray,
    rule: BondRule,
) -> _SubstrateBonds | None:
    """Return the cached substrate block, or ``None`` when it cannot apply.

    Only the raw rule is pairwise: whether two atoms bond depends on those
    two atoms alone, so the substrate bonds stay valid next to any
    adsorbate. pymatgen strategies judge every neighbour relative to the
    whole environment (Voronoi faces, nearest-neighbour ratios), so an
    adsorbate can change the substrate bonds and the block never applies.
    """
    if rule.method != "raw":
        return None
    if cell is not None and abs(np.linalg.det(cell)) <= 1e-12:
        return None  # a periodic cell with a zero vector cannot be wrapped
    reach = rule.reach(np.asarray(atoms.numbers, dtype=np.int64))
    key = (
        np.ascontiguousarray(atoms.positions[:n_substrate]).tobytes(),
        np.asarray(atoms.numbers[:n_substrate], dtype=np.int64).tobytes(),
        None if cell is None else cell.tobytes(),
        pbc.tobytes(),
        reach,
        rule.plus_factor,
        rule.multiply_factor,
    )
    block = _BLOCKS.get(key)
    if block is None:
        # Build the block on the second sighting only: a substrate that moves
        # in every structure (a relaxed one) then never pays for a tree.
        if key not in _SEEN:
            if len(_SEEN) >= 4 * _CACHE_LIMIT:
                _SEEN.clear()
            _SEEN.add(key)
            return None
        if len(_BLOCKS) >= _CACHE_LIMIT:
            _BLOCKS.clear()
        block = _SubstrateBonds(atoms[:n_substrate], cell, pbc, reach, rule)
        _BLOCKS[key] = block
    return block


def fast_bliss_key(
    atoms: Atoms,
    digits: int | None = None,
    *,
    n_substrate: int | None = None,
    bonds: BondRule | Mapping[str, Any] | None = None,
) -> str:
    """Return ``System.from_ase(atoms)`` bliss key without building it.

    Args:
        atoms: The structure.
        digits: Decimal places of the bond-length signature, or ``None`` for
            the purely topological key. A structure without bonds always
            gets the topological key.
        n_substrate: Number of leading substrate atoms, when known. With the
            raw rule their bonds are then taken from a per-substrate cache;
            the key does not change. Ignored for pymatgen strategies.
        bonds: The bond rule, as graphatoms' ``parse_bonds``; ``None`` is
            the default raw rule. See :meth:`BondRule.from_config`.

    Returns:
        str: The same string as
        ``System.from_ase(atoms, parse_bonds=bonds).get_canonical_key(
        "bliss", digits)`` (with the bond lengths filled in when ``digits``
        is given).

    Raises:
        RuntimeError: If an atom bonds to its own periodic image, or the
            pymatgen strategy does not support the periodicity.
    """
    from graphatoms.system.bonds import (  # noqa: PLC0415
        _hash_canonical_form,
    )
    from graphatoms.utils.bytestool import hash_string  # noqa: PLC0415
    from igraph import Graph  # noqa: PLC0415

    numbers = np.asarray(atoms.numbers, dtype=np.int64)
    positions = np.asarray(atoms.positions, dtype=float)
    rule = BondRule.from_config(bonds)
    cell, pbc = _periodic(atoms)
    block = None
    if n_substrate is not None and 0 < n_substrate < len(numbers):
        block = _substrate_bonds(atoms, int(n_substrate), cell, pbc, rule)
    if block is None:
        pair = _bonds(numbers, positions, cell, pbc, rule)
    else:
        pair = block.bonds(numbers, positions[block.n :])
    n = len(numbers)
    coordination = np.bincount(pair.ravel(), minlength=n).astype(np.int64)
    colors = coordination * 200 + numbers
    graph = Graph(n=n, edges=pair.tolist(), directed=True).as_undirected()
    perm = np.asarray(graph.canonical_permutation(color=colors.tolist()))
    canonical = graph.permute_vertices(perm.tolist())
    edges = np.asarray(canonical.get_edgelist(), dtype=np.int64)
    key = _hash_canonical_form(edges.reshape(-1, 2), n, colors[perm])
    if digits is None or len(pair) == 0:
        return key
    signature = _distance_signature(
        pair, positions, cell, pbc, numbers, coordination, int(digits)
    )
    return hash_string(key + signature)
