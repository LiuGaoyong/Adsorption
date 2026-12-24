"""Analysis of placements and of relaxed structures.

Nothing in this package evaluates an energy.

:mod:`adsorption.analysis.light`
    Geometry-only diagnostics of the placement layer: resolution of the
    direction and orientation sets, the share of a budget that survives the
    geometric floor, the unique-placement count against the hash settings,
    the bijection of the candidate index and the generation throughput.
:mod:`adsorption.analysis.labels`
    The label of a relaxed structure: intact, dissociated, desorbed or
    reconstructed.
:mod:`adsorption.analysis.basins`
    Which relaxed structures are the same minimum (tolerance-based distance
    fingerprint).
:mod:`adsorption.analysis.criteria`
    Geometric criteria that identify a published configuration (contacts,
    site kind, azimuth).
:mod:`adsorption.analysis.recall`
    Basin recall of relaxation runs and recovery of published
    configurations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from adsorption.analysis.basins import (
        classify_motifs_and_basins,
        cluster_minima,
        fingerprint,
    )
    from adsorption.analysis.criteria import (
        adsorbate_azimuth,
        adsorbate_tilt,
        matches_reference,
        nearest_site,
    )
    from adsorption.analysis.ensemble import (
        BoltzmannEnsembleResult,
        boltzmann_ensemble,
        ensemble_from_structures,
    )
    from adsorption.analysis.labels import (
        LabelThresholds,
        adsorbate_bonds,
        label_structure,
    )
    from adsorption.analysis.light import (
        budget_report,
        covering_radius,
        dedup_report,
        direction_grid_report,
        height_uniformity,
        index_report,
        largest_neighbor_angle,
        load_config,
        main,
        run_suite,
        so3_covering_radius,
        so3_quaternions,
        throughput_report,
    )
    from adsorption.analysis.recall import (
        analyse_runs,
        load_run,
        write_report,
    )

__all__ = [
    "BoltzmannEnsembleResult",
    "LabelThresholds",
    "adsorbate_azimuth",
    "adsorbate_tilt",
    "adsorbate_bonds",
    "analyse_runs",
    "boltzmann_ensemble",
    "budget_report",
    "classify_motifs_and_basins",
    "cluster_minima",
    "covering_radius",
    "dedup_report",
    "direction_grid_report",
    "ensemble_from_structures",
    "fingerprint",
    "height_uniformity",
    "index_report",
    "label_structure",
    "largest_neighbor_angle",
    "load_config",
    "load_run",
    "main",
    "matches_reference",
    "nearest_site",
    "run_suite",
    "so3_covering_radius",
    "so3_quaternions",
    "throughput_report",
    "write_report",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "BoltzmannEnsembleResult": (
        "adsorption.analysis.ensemble",
        "BoltzmannEnsembleResult",
    ),
    "LabelThresholds": ("adsorption.analysis.labels", "LabelThresholds"),
    "adsorbate_azimuth": (
        "adsorption.analysis.criteria",
        "adsorbate_azimuth",
    ),
    "adsorbate_bonds": ("adsorption.analysis.labels", "adsorbate_bonds"),
    "adsorbate_tilt": ("adsorption.analysis.criteria", "adsorbate_tilt"),
    "analyse_runs": ("adsorption.analysis.recall", "analyse_runs"),
    "boltzmann_ensemble": (
        "adsorption.analysis.ensemble",
        "boltzmann_ensemble",
    ),
    "budget_report": ("adsorption.analysis.light", "budget_report"),
    "classify_motifs_and_basins": (
        "adsorption.analysis.basins",
        "classify_motifs_and_basins",
    ),
    "cluster_minima": ("adsorption.analysis.basins", "cluster_minima"),
    "covering_radius": ("adsorption.analysis.light", "covering_radius"),
    "dedup_report": ("adsorption.analysis.light", "dedup_report"),
    "direction_grid_report": (
        "adsorption.analysis.light",
        "direction_grid_report",
    ),
    "ensemble_from_structures": (
        "adsorption.analysis.ensemble",
        "ensemble_from_structures",
    ),
    "fingerprint": ("adsorption.analysis.basins", "fingerprint"),
    "height_uniformity": (
        "adsorption.analysis.light",
        "height_uniformity",
    ),
    "index_report": ("adsorption.analysis.light", "index_report"),
    "label_structure": ("adsorption.analysis.labels", "label_structure"),
    "largest_neighbor_angle": (
        "adsorption.analysis.light",
        "largest_neighbor_angle",
    ),
    "load_config": ("adsorption.analysis.light", "load_config"),
    "load_run": ("adsorption.analysis.recall", "load_run"),
    "main": ("adsorption.analysis.light", "main"),
    "matches_reference": (
        "adsorption.analysis.criteria",
        "matches_reference",
    ),
    "nearest_site": ("adsorption.analysis.criteria", "nearest_site"),
    "run_suite": ("adsorption.analysis.light", "run_suite"),
    "so3_covering_radius": (
        "adsorption.analysis.light",
        "so3_covering_radius",
    ),
    "so3_quaternions": ("adsorption.analysis.light", "so3_quaternions"),
    "throughput_report": (
        "adsorption.analysis.light",
        "throughput_report",
    ),
    "write_report": ("adsorption.analysis.recall", "write_report"),
}


def __getattr__(name: str) -> Any:
    """Import exported analysis helpers lazily."""
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(
            f"module 'adsorption.analysis' has no attribute {name!r}"
        )
    module_name, attribute = target
    module = __import__(module_name, fromlist=[attribute])
    value = getattr(module, attribute)
    globals()[name] = value
    return value
