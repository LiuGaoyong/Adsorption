"""Fast bliss key backed by GraphAtoms v4.1.0 array and reference kernels.

``BondRule`` mirrors graphatoms' ``parse_bonds`` configuration (the raw
covalent-radius rule or a pymatgen ``NearNeighbors`` strategy) and produces
a JSON-safe description for filter signatures.  When a rigid ``n_substrate``
is seen more than once under the raw rule, a lightweight
:class:`graphatoms.SubstrateReference` is cached so
:func:`graphatoms.rigid_substrate_bliss_key` skips recomputing substrate
bonds on every trial; otherwise :meth:`graphatoms.System.from_ase` computes
the bonds and distances in one pass.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from ase import Atoms
from ase.data import covalent_radii

__all__ = ["BondRule", "fast_bliss_key"]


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

    def to_parse_bonds(self) -> dict[str, Any]:
        """Convert this rule into graphatoms' ``parse_bonds`` mapping."""
        if self.is_default:
            return {"method": "raw"}
        if self.method == "raw":
            return {
                "method": "raw",
                "cfg": {
                    "plus_factor": self.plus_factor,
                    "multiply_factor": self.multiply_factor,
                },
            }
        return {"method": "pymatgen", "cfg": dict(self.config["cfg"])}

    def reach(self, numbers: np.ndarray) -> float:
        """Return the neighbour-search radius of the raw rule."""
        max_cov = float(np.max(covalent_radii[numbers]))
        reach = 2 * max_cov * self.multiply_factor + self.plus_factor + 1e-6
        if not np.isfinite(reach):
            reach = 2 * max_cov + 5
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
    """Return a ``_target_`` mapping that rebuilds a strategy instance."""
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


_REFS: dict[tuple[Any, ...], Any] = {}
_SEEN: set[tuple[Any, ...]] = set()
_CACHE_LIMIT = 16


def _substrate_ref(
    atoms: Atoms,
    n_substrate: int,
    rule: BondRule,
) -> Any | None:
    """Return a cached ``SubstrateReference`` on the second rigid sighting."""
    if rule.method != "raw":
        return None
    cell = np.asarray(atoms.cell.array, dtype=float)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    if np.any(pbc) and abs(float(np.linalg.det(cell))) <= 1e-12:
        return None
    sub_pos = np.ascontiguousarray(atoms.positions[:n_substrate], dtype=float)
    key = (
        sub_pos.tobytes(),
        np.asarray(atoms.numbers[:n_substrate], dtype=np.int64).tobytes(),
        cell.tobytes(),
        pbc.tobytes(),
        rule.plus_factor,
        rule.multiply_factor,
    )
    ref = _REFS.get(key)
    if ref is not None:
        return ref
    if key not in _SEEN:
        if len(_SEEN) >= 4 * _CACHE_LIMIT:
            _SEEN.clear()
        _SEEN.add(key)
        return None
    from graphatoms import SubstrateReference  # noqa: PLC0415

    if len(_REFS) >= _CACHE_LIMIT:
        _REFS.clear()
    ref = SubstrateReference.from_substrate(
        atoms[:n_substrate], parse_bonds=rule.to_parse_bonds()
    )
    _REFS[key] = ref
    return ref


def fast_bliss_key(
    atoms: Atoms,
    digits: int | None = None,
    *,
    n_substrate: int | None = None,
    bonds: BondRule | Mapping[str, Any] | None = None,
    distance_mode: Literal["star", "edge"] = "star",
    method: Literal["bliss", "bliss_sparse", "nauty"] = "bliss",
) -> str:
    """Return the graphatoms bliss key of ``atoms`` via v4.2+ fast kernels.

    Args:
        atoms: The structure.
        digits: Decimal places of the bond-length signature, or ``None`` for
            the purely topological key. A structure without bonds always
            gets the topological key.
        n_substrate: Number of leading substrate atoms, when known. With the
            raw rule a :class:`graphatoms.SubstrateReference` is cached on
            repeated sightings of the same rigid substrate so substrate-
            substrate bonds are not recomputed.
        bonds: The bond rule, as graphatoms' ``parse_bonds``; ``None`` is
            the default raw rule. See :meth:`BondRule.from_config`.
        distance_mode: ``"star"`` (default) or ``"edge"`` distance hashing.
        method: ``"bliss"`` (default), ``"bliss_sparse"``, or ``"nauty"``.

    Returns:
        str: Canonical BLISS key matching ``graphatoms``.

    Raises:
        RuntimeError: If an atom bonds to its own periodic image, or the
            pymatgen strategy does not support the periodicity.
    """
    rule = BondRule.from_config(bonds)
    parse_bonds = rule.to_parse_bonds()
    dist_digits = None if digits is None else int(digits)
    if (
        n_substrate is not None
        and 0 < int(n_substrate) < len(atoms)
        and rule.method == "raw"
    ):
        ref = _substrate_ref(atoms, int(n_substrate), rule)
        if ref is not None:
            from graphatoms import rigid_substrate_bliss_key  # noqa: PLC0415

            return rigid_substrate_bliss_key(
                atoms,
                reference=ref,
                is_adsorbate=int(n_substrate),
                distance_digits=dist_digits,
                distance_mode=distance_mode,
                parse_bonds=parse_bonds,
                method=method,
            )

    from graphatoms import System  # noqa: PLC0415

    system = System.from_ase(
        atoms,
        parse_bonds=parse_bonds,
        parse_bond_distance=dist_digits is not None,
    )
    if dist_digits is None or system.pair is None or len(system.pair) == 0:
        return system.get_canonical_key(method)
    return system.get_canonical_key(
        method, distance_digits=dist_digits, distance_mode=distance_mode
    )
