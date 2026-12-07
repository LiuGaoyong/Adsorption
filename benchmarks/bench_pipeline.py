"""Stage timings and equivalence fingerprints of the screening pipeline.

Run ``uv run python benchmarks/bench_pipeline.py --out baseline.json`` before
an optimisation and ``--compare baseline.json`` after it. The fingerprints
hash every per-trial outcome (geometry verdict, LJ energy, canonical key), so
a change that alters a single decision shows up as a mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from adsorption.filters import GeometryFilter
from adsorption.filters.lennardjones import LennardJonesScreenFilter
from adsorption.runner import build_generator as _build_generator

CASES: dict[str, dict[str, Any]] = {
    "cu111-orthogonal": {"orthogonal": True, "smiles": "CO"},
    "cu111-oblique": {"orthogonal": False, "smiles": "CO"},
    "cu111-oblique-ethanol": {"orthogonal": False, "smiles": "CCO"},
}


def _config(case: dict[str, Any], size: int) -> dict[str, Any]:
    return {
        "substrate": {
            "_target_": "ase.build.fcc111",
            "symbol": "Cu",
            "size": [size, size, 4],
            "vacuum": 8.0,
            "orthogonal": case["orthogonal"],
            "periodic": True,
        },
        "adsorbate": {"smiles": case["smiles"], "conformers": "none"},
        "sites": "auto",
        "protocol": {
            "kind": "product",
            "n_oa": 8,
            "n_rot": 8,
            "n_d": 6,
            "d_min": None,
            "d_max": 3.0,
        },
    }


def _digest(items: list[Any]) -> str:
    text = json.dumps(items, separators=(",", ":"))
    return hashlib.sha1(text.encode()).hexdigest()


def _timed(func: Callable[[], Any]) -> tuple[Any, float]:
    begin = time.perf_counter()
    value = func()
    return value, time.perf_counter() - begin


def run_case(name: str, size: int, n_trials: int) -> dict[str, Any]:
    """Time every stage of one case and fingerprint its outcomes."""
    generator, info = _build_generator(_config(CASES[name], size))
    stop = min(n_trials, generator.n_candidates)
    trials, t_gen = _timed(lambda: list(generator.generate(1, stop)))

    geometry = GeometryFilter(scale=1.0)
    verdicts, t_geo = _timed(lambda: [geometry.evaluate(t) for t in trials])
    passed = [t for t, v in zip(trials, verdicts, strict=True) if v.accepted]

    keys, t_key = _timed(lambda: [t.get_canonical_key() for t in passed])

    screen = LennardJonesScreenFilter()
    subset = passed[: min(len(passed), 300)]
    energies, t_lj = _timed(lambda: [screen.evaluate(t) for t in subset])

    return {
        "case": name,
        "n_atoms": len(trials[0].atoms) if trials else 0,
        "n_sites": info["n_sites"],
        "n_trials": len(trials),
        "n_geometry_pass": len(passed),
        "n_lj": len(subset),
        "seconds": {
            "generate": t_gen,
            "geometry_filter": t_geo,
            "canonical_key": t_key,
            "lj_screen": t_lj,
        },
        "per_trial_ms": {
            "generate": 1e3 * t_gen / max(len(trials), 1),
            "geometry_filter": 1e3 * t_geo / max(len(trials), 1),
            "canonical_key": 1e3 * t_key / max(len(passed), 1),
            "lj_screen": 1e3 * t_lj / max(len(subset), 1),
        },
        "fingerprint": {
            "positions": _digest(
                [np.round(t.atoms.positions, 8).tolist() for t in trials[:50]]
            ),
            "geometry": _digest(
                [
                    [
                        bool(v.accepted),
                        None if v.value is None else round(v.value, 8),
                    ]
                    for v in verdicts
                ]
            ),
            "keys": _digest(keys),
            "lj": _digest(
                [
                    [
                        bool(v.accepted),
                        None if v.value is None else round(v.value, 6),
                    ]
                    for v in energies
                ]
            ),
        },
    }


def main() -> None:
    """Parse arguments, run the cases and write or compare the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=4)
    parser.add_argument("--n-trials", type=int, default=3000)
    parser.add_argument("--cases", nargs="*", default=list(CASES))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()

    report = [run_case(c, args.size, args.n_trials) for c in args.cases]
    baseline = {}
    if args.compare is not None:
        old = json.loads(args.compare.read_text())
        baseline = {row["case"]: row for row in old}
    for row in report:
        print(
            f"[{row['case']}] atoms={row['n_atoms']} trials={row['n_trials']}"
            f" pass={row['n_geometry_pass']}"
        )
        old = baseline.get(row["case"])
        for stage, ms in row["per_trial_ms"].items():
            line = f"  {stage:16s} {ms:9.4f} ms/trial"
            if old is not None:
                ratio = old["per_trial_ms"][stage] / max(ms, 1e-12)
                line += f"  (x{ratio:5.2f} vs baseline)"
            print(line)
        if old is not None:
            for part, digest in row["fingerprint"].items():
                same = old["fingerprint"][part] == digest
                print(f"  fingerprint {part:10s} {'same' if same else 'DIFF'}")
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
