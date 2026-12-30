"""Process A and process B from a campaign configuration.

:func:`build_generator` builds the generator (substrate, site source,
adsorbate source, sampling); :func:`_build_filters` builds the filter chain.
Split out of :mod:`adsorption.runner._run`, which re-exports every name.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np

from adsorption.base import FilterStage
from adsorption.generate import (
    AdsorptionConfigurationGenerator,
    RandomConfigurationGenerator,
    Sampling,
)
from adsorption.generate.adsorbate import (
    AdsorbateSource,
    ETKDGEnsemble,
    RotamerEnsemble,
    SingleAdsorbate,
)
from adsorption.geometry import (
    AutoSites,
    ExplicitSites,
    GraphAtomsSites,
    SiteSelection,
    TopLayerSites,
    WardSiteSelection,
)
from adsorption.runner.config import _instantiate
from adsorption.utils.rdutils import (
    atoms_from_smiles,
    rdkit_graph,
)

__all__ = ["build_generator"]

# The logger keeps the name of the original module, so log filters and
# handlers configured for ``adsorption.runner._run`` keep working.
_LOG = logging.getLogger("adsorption.runner._run")

def _adsorbate_parts(
    cfg: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split the adsorbate node into target and runner settings.

    Args:
        cfg: The campaign configuration.

    Returns:
        tuple[dict[str, Any], dict[str, Any]]: The target node and settings.
    """
    node = dict(cfg["adsorbate"])
    settings = {
        "smiles": node.pop("smiles", None),
        "conformers": node.pop("conformers", "auto"),
        "n_conformers": node.pop("n_conformers", 10),
        "conformer_seed": node.pop("conformer_seed", 20261030),
        "prune_rmsd": node.pop("prune_rmsd", 0.5),
        "charge": node.pop("charge", 0),
        "dihedrals": node.pop("dihedrals", "auto"),
        "max_rotamers": node.pop("max_rotamers", 64),
        "filter_clashes": node.pop("filter_clashes", False),
        "clash_scale": node.pop("clash_scale", 0.65),
        "include_polar_xh": node.pop("include_polar_xh", True),
        "preserve_chirality": node.pop("preserve_chirality", False),
    }
    return node, settings


def _build_adsorbate_source(
    node: Mapping[str, Any],
    settings: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> tuple[AdsorbateSource, int]:
    """Build the adsorbate source and its detected rotatable-bond count.

    Args:
        node: The ``_target_`` node of the adsorbate structure.
        settings: The runner-only adsorbate settings.
        protocol: The generation protocol, which carries the anchor.

    Returns:
        tuple[AdsorbateSource, int]: The source and the rotatable-bond count.

    Raises:
        ValueError: If no adsorbate source is declared or a mode is unknown.
        RuntimeError: If an explicitly requested conformer generation fails.
    """
    smiles = None if settings["smiles"] is None else str(settings["smiles"])
    seed = int(settings["conformer_seed"])
    adsorbate = _instantiate(node, "adsorbate") if node else None
    if adsorbate is None and smiles is None:
        raise ValueError("adsorbate must set '_target_' or 'smiles'.")
    if adsorbate is None:
        assert smiles is not None
        adsorbate = atoms_from_smiles(smiles, seed)
    anchor = protocol.get("anchor", "com")

    mol: Any | None = None
    n_rotatable = 0
    try:
        mol, n_rotatable = rdkit_graph(
            adsorbate,
            smiles,
            int(settings["charge"]),
            include_polar_xh=bool(settings["include_polar_xh"]),
        )
    except Exception as error:  # noqa: BLE001 - best-effort detection
        _LOG.warning("Could not determine rotatable bonds: %s", error)

    mode = str(settings["conformers"]).strip().lower()
    if mode in {"none", "false", "off", "rigid"}:
        return SingleAdsorbate(adsorbate, anchor=anchor), n_rotatable
    if mode in {"rotamer", "rotamers"}:
        source: Any = smiles if smiles is not None else adsorbate
        return (
            RotamerEnsemble(
                source,
                dihedrals=settings["dihedrals"],
                max_rotamers=int(settings["max_rotamers"]),
                filter_clashes=bool(settings["filter_clashes"]),
                clash_scale=float(settings["clash_scale"]),
                seed=int(settings["conformer_seed"]),
                anchor=anchor,
                charge=int(settings["charge"]),
                label_prefix=adsorbate.get_chemical_formula(),
                include_polar_xh=bool(settings["include_polar_xh"]),
                preserve_chirality=bool(settings["preserve_chirality"]),
            ),
            n_rotatable,
        )
    if mode not in {"auto", "true", "yes", "all", "generate"}:
        raise ValueError(
            f"Unknown conformers mode: {settings['conformers']!r}."
        )

    n_conformers = int(settings["n_conformers"])
    if n_conformers < 1:
        raise ValueError(f"n_conformers must be positive, got {n_conformers}.")
    generate = mode != "auto" or n_rotatable > 0
    if not generate or n_conformers == 1:
        return SingleAdsorbate(adsorbate, anchor=anchor), n_rotatable
    if mol is None:
        if mode == "auto":
            _LOG.warning("RDKit graph perception failed; using one adsorbate.")
            return SingleAdsorbate(adsorbate, anchor=anchor), n_rotatable
        raise RuntimeError("Conformer generation requires RDKit.")

    if smiles is not None:
        source: Any = smiles
    else:
        # Preserve the exact atom ordering of the instantiated Atoms object
        # so integer anchor indices stay aligned instead of SMILES-reordered.
        source = mol
    return (
        ETKDGEnsemble(
            source,
            n_conformers=n_conformers,
            seed=seed,
            prune_rmsd=float(settings["prune_rmsd"]),
            anchor=anchor,
            label_prefix=adsorbate.get_chemical_formula(),
        ),
        n_rotatable,
    )


def _build_site_source(
    raw: Any,
    protocol: Mapping[str, Any],
) -> Any:
    """Resolve the ``sites`` declaration into a site source.

    Args:
        raw: The ``sites`` configuration value.
        protocol: The generation protocol, which may carry ``scale``/``skin``.

    Returns:
        Any: A site source.

    Raises:
        ValueError: If the declaration is empty or unknown.
    """
    scale = protocol.get("scale")
    skin = protocol.get("skin")
    if raw is None or (isinstance(raw, str) and raw.strip().lower() == "auto"):
        return AutoSites(scale=scale, skin=skin)
    if isinstance(raw, str) and raw.strip().lower() == "top_layer":
        return TopLayerSites(scale=scale, skin=skin)
    if isinstance(raw, Mapping):
        if "_target_" in raw:
            return _instantiate(raw, "sites")
        kind = str(raw.get("kind", "explicit")).strip().lower()
        if kind == "auto":
            return AutoSites(
                max_ncore=int(raw.get("max_ncore", 3)),
                tolerance=float(raw.get("tolerance", 0.5)),
                scale=scale,
                skin=skin,
            )
        if kind == "top_layer":
            return TopLayerSites(
                tolerance=float(raw.get("tolerance", 0.5)),
                scale=scale,
                skin=skin,
            )
        if kind == "explicit":
            return ExplicitSites(
                raw.get("cores", []),
                scale=scale,
                skin=skin,
            )
        if kind in {"graphatoms", "graph"}:
            selection = raw.get("selection", {}) or {}
            sel_kind = str(selection.get("kind", "cap")).strip().lower()
            if sel_kind == "ward":
                selector: SiteSelection | WardSiteSelection = WardSiteSelection(
                    n_clusters=(
                        None
                        if selection.get("n_clusters") is None
                        else int(selection["n_clusters"])
                    ),
                    distance_threshold=(
                        None
                        if selection.get("distance_threshold") is None
                        else float(selection["distance_threshold"])
                    ),
                    per_core=selection.get("per_core"),
                    element_aware=bool(selection.get("element_aware", True)),
                    max_sites=(
                        None
                        if selection.get("max_sites") is None
                        else int(selection["max_sites"])
                    ),
                )
            else:
                selector = SiteSelection(
                    max_sites=(
                        None
                        if selection.get("max_sites") is None
                        else int(selection["max_sites"])
                    ),
                    per_core=selection.get("per_core"),
                )
            return GraphAtomsSites(
                max_ncore=int(raw.get("max_ncore", 3)),
                unique=bool(raw.get("unique", True)),
                selection=selector,
                reduce_method=str(raw.get("reduce_method", "bliss")),  # type: ignore[arg-type]
                exclude_adsorbate_atoms=bool(
                    raw.get("exclude_adsorbate_atoms", False)
                ),
                respect_tags=bool(raw.get("respect_tags", False)),
                use_graph_shell=bool(raw.get("use_graph_shell", False)),
                scale=scale,
                skin=skin,
            )
        raise ValueError(f"Unknown sites kind: {kind!r}.")
    if isinstance(raw, (int, np.integer)):
        return ExplicitSites([[int(raw)]], scale=scale, skin=skin)
    sequence = list(raw)
    if len(sequence) == 0:
        raise ValueError("sites must not be empty.")
    if all(isinstance(item, (int, np.integer)) for item in sequence):
        return ExplicitSites([sequence], scale=scale, skin=skin)  # type: ignore
    return ExplicitSites(sequence, scale=scale, skin=skin)  # type: ignore


def _build_sampling(protocol: Mapping[str, Any]) -> Sampling:
    """Build the sampling protocol from the ``protocol`` node.

    Args:
        protocol: The generation protocol.

    Returns:
        Sampling: The sampling protocol.
    """
    grid_node = protocol.get("grid")
    grid = (
        None if grid_node is None else _instantiate(grid_node, "protocol.grid")
    )
    d_min_node = protocol.get("d_min")
    if isinstance(d_min_node, str) and d_min_node.strip().lower() in {
        "contact",
        "auto",
    }:
        d_min_node = None
    d_step_node = protocol.get("d_step")
    d_step = None if d_step_node is None else float(d_step_node)
    ladder = protocol.get("ladder", protocol.get("theta_cov"))
    if ladder is not None:
        return Sampling.from_ladder(
            ladder,
            hemisphere=bool(protocol.get("hemisphere", True)),
            include_normal=bool(protocol.get("include_normal", True)),
            d_mode=str(protocol.get("d_mode", "array")),  # type: ignore[arg-type]
            d_min=None if d_min_node is None else float(d_min_node),
            d_max=float(protocol.get("d_max", 3.0)),
            d_min_radius_scale=float(protocol.get("d_min_radius_scale", 0.0)),
            d_max_radius_scale=float(protocol.get("d_max_radius_scale", 0.0)),
            d_step=d_step,
            d_floor=float(protocol.get("d_floor", 0.5)),
            d_pad=float(protocol.get("d_pad", 3.0)),
            d_contact_scale=float(protocol.get("d_contact_scale", 1.0)),
            orientation_kind=protocol.get("orientation_kind", "auto"),
            grid=grid,
        )
    return Sampling(
        n_oa=int(protocol.get("n_oa", 200)),
        n_rot=int(protocol.get("n_rot", 200)),
        n_d=int(protocol.get("n_d", 12)),
        d_step=d_step,
        d_min=None if d_min_node is None else float(d_min_node),
        d_max=float(protocol.get("d_max", 3.0)),
        d_min_radius_scale=float(protocol.get("d_min_radius_scale", 0.0)),
        d_max_radius_scale=float(protocol.get("d_max_radius_scale", 0.0)),
        d_contact_scale=float(protocol.get("d_contact_scale", 1.0)),
        hemisphere=bool(protocol.get("hemisphere", False)),
        include_normal=bool(protocol.get("include_normal", False)),
        d_mode=str(protocol.get("d_mode", "array")),  # type: ignore[arg-type]
        d_floor=float(protocol.get("d_floor", 0.5)),
        d_pad=float(protocol.get("d_pad", 3.0)),
        orientation_kind=protocol.get("orientation_kind", "auto"),
        grid=grid,
    )


def build_generator(
    cfg: Mapping[str, Any],
) -> tuple[Any, dict[str, int]]:
    """Build the process-A generator.

    Args:
        cfg: The campaign configuration.

    Returns:
        tuple[Any, dict[str, int]]: The generator and its resolved counts.
    """
    substrate = _instantiate(cfg["substrate"], "substrate")
    node, settings = _adsorbate_parts(cfg)
    protocol = cfg.get("protocol", {})
    source, n_rotatable = _build_adsorbate_source(node, settings, protocol)
    site_source = _build_site_source(cfg.get("sites", "auto"), protocol)
    kind = str(protocol.get("kind", "product")).strip().lower()
    if kind == "product":
        generator = AdsorptionConfigurationGenerator(
            substrate,
            site_source,
            source,
            sampling=_build_sampling(protocol),
        )
    elif kind == "random":
        generator = RandomConfigurationGenerator(
            substrate,
            site_source,
            source,
            sampling=_build_sampling(protocol),
            seed=int(protocol.get("seed", 0)),
        )
    else:
        raise ValueError(
            f"Unknown protocol.kind: {kind!r}; expected 'product' or 'random'."
        )
    info = {
        "n_sites": len(generator.resolved.specs),
        "n_conformers": len(generator.rigids),
        "n_rotatable_bonds": int(n_rotatable),
    }
    return generator, info


_build_generator = build_generator
"""Former private name of :func:`build_generator`, kept as an alias."""


def _build_filters(
    cfg: Mapping[str, Any],
) -> list[FilterStage]:
    """Build the process-B filter chain.

    Args:
        cfg: The campaign configuration.

    Returns:
        list[FilterStage]: The stages, in declared order.
    """
    nodes = cfg.get("filters", [])
    if isinstance(nodes, Mapping):
        nodes = [nodes]
    filters: list[FilterStage] = []
    for index, node in enumerate(nodes):
        filt = _instantiate(node, f"filters[{index}]")
        if not isinstance(filt, FilterStage):
            raise TypeError(
                f"filters[{index}] must implement the evaluate() stage "
                f"protocol, got {type(filt)}."
            )
        filters.append(filt)
    return filters
