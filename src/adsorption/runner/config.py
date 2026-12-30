"""Campaign configuration: loading, ``_target_`` nodes and the summary.

Split out of :mod:`adsorption.runner._run`, which re-exports every name.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from hydra.utils import instantiate

_ADSORBATE_KEYS = (
    "smiles",
    "conformers",
    "n_conformers",
    "conformer_seed",
    "prune_rmsd",
    "charge",
    "dihedrals",
    "max_rotamers",
    "filter_clashes",
    "clash_scale",
    "include_polar_xh",
    "preserve_chirality",
)

@dataclass(frozen=True)
class RunSummary:
    """Aggregate result of one campaign.

    Attributes:
        total: Number of candidates evaluated.
        accepted: Number of candidates that passed every filter.
        rejected: Number of candidates rejected by some filter.
        first_failed: Rejection counts keyed by the first failing filter.
        records_path: Path of the merged ``records.jsonl`` sidecar.
        accepted_path: Path of the merged accepted-structure database.
        summary_path: Path of the ``summary.json`` sidecar.
        seconds: Wall-clock duration of the campaign.
        signature: The generator signature.
        n_sites: Number of resolved adsorption sites.
        n_conformers: Number of adsorbate conformers.
        n_rotatable_bonds: Detected rotatable-bond count.
        engine: Resolved parallel engine: ``"serial"``, ``"joblib"`` or
            ``"ray"``.
        n_actors: Number of Ray filter actors; ``0`` for the other engines.
    """

    total: int
    accepted: int
    rejected: int
    first_failed: Mapping[str, int]
    records_path: Path
    accepted_path: Path
    summary_path: Path
    seconds: float
    signature: Mapping[str, Any]
    n_sites: int
    n_conformers: int
    n_rotatable_bonds: int
    engine: str = "serial"
    n_actors: int = 0

def load_config(config: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    """Load one campaign configuration.

    Args:
        config: A mapping, or the path of a single YAML file.

    Returns:
        dict[str, Any]: The configuration.

    Raises:
        TypeError: If the YAML root is not a mapping.
    """
    if isinstance(config, Mapping):
        return dict(config)
    data = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(
            f"The configuration root must be a mapping, got {type(data)}."
        )
    return data

def _instantiate(node: Mapping[str, Any], what: str) -> Any:
    """Instantiate one ``_target_`` node.

    Args:
        node: The configuration node.
        what: A human-readable name for error messages.

    Returns:
        Any: The instantiated object.

    Raises:
        TypeError: If the node is not a mapping.
        ValueError: If the node has no ``_target_``.
    """
    if not isinstance(node, Mapping):
        raise TypeError(f"{what} must be a mapping, got {type(node)}.")
    if "_target_" not in node:
        raise ValueError(f"{what} must declare '_target_'.")
    return instantiate(dict(node))
