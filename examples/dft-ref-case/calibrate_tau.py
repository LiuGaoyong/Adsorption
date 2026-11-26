#!/usr/bin/env python3
# ruff: noqa: E501
"""Calibrate the basin tolerances tau_f and tau_e on the relaxed structures.

Two structures are one minimum when their distance fingerprints agree within
``tau_f`` and their energies within ``tau_e`` (``adsorption.analysis.basins``).
The manuscript asks that the tolerances be calibrated so that repeats of one
start from perturbed coordinates merge and known distinct minima do not.
Three commands do that::

    python calibrate_tau.py perturb     # write <case>/calib/perturbed.xyz
    # relax them on the cluster: calib.sbatch (one job for every case)
    python calibrate_tau.py merge       # distances parent <-> re-relaxed
    python calibrate_tau.py scan        # the sweep pool at several tau_f

``perturb`` takes the relaxed hand-placed starts and a sample of the relaxed
placements of the deterministic g01000 campaign, displaces every free atom
by a Gaussian of ``sigma`` Angstrom and writes the copies with the frame of
their parent in ``info["parent"]``. ``merge`` reads the re-relaxed copies and
reports the fingerprint distance and the energy difference to the parent:
``tau_f`` must be at least the upper tail of that distribution. ``scan``
repeats the recall analysis at several ``tau_f`` with the fingerprints
computed once, and reports the size of the reference set, the coverage, the
first-passage budgets and whether two published configurations share one
minimum, which bounds ``tau_f`` from above.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ase import Atoms
from ase.io import read, write

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_refs  # noqa: E402

from adsorption.analysis import recall as recall_module  # noqa: E402
from adsorption.analysis.basins import fingerprint  # noqa: E402
from adsorption.analysis.recall import ENERGY_KEY, analyse_runs, load_run, write_report  # noqa: E402
from adsorption.relax.relax import RelaxSettings, fixed_substrate_indices  # noqa: E402

CASES = list(build_refs.CASES)
SAMPLE_RUN = ("deterministic", "g01000")


def _settings(case: str) -> RelaxSettings:
    """Return the relaxation settings of a case (for the free layers)."""
    options = yaml.safe_load((HERE / case / "relax.yaml").read_text())
    return RelaxSettings(
        calculator="emt", free_layers=options.get("free_layers")
    )


def _usable(atoms: Atoms) -> bool:
    """Return whether a relaxed structure is a valid, converged minimum."""
    return (
        bool(atoms.info.get("converged", False))
        and str(atoms.info.get("label")) in recall_module.VALID_LABELS
        and ENERGY_KEY in atoms.info
    )


def perturb(args: argparse.Namespace) -> None:
    """Write the perturbed copies of the relaxed starts of every case."""
    rng = np.random.default_rng(int(args.seed))
    sigmas = [float(value) for value in args.sigma]
    for case in CASES:
        folder = HERE / case
        parents: list[Atoms] = []
        manual = folder / "manual-relaxed" / "relaxed.xyz"
        if manual.exists():
            parents += [atoms for atoms in read(str(manual), index=":") if _usable(atoms)]
        sample = folder / "runs" / build_refs.ARMS[SAMPLE_RUN[0]]["path"] / SAMPLE_RUN[1] / "relaxed" / "relaxed.xyz"
        if sample.exists():
            pool = [atoms for atoms in read(str(sample), index=":") if _usable(atoms)]
            pick = rng.choice(len(pool), size=min(int(args.sample), len(pool)), replace=False)
            parents += [pool[int(index)] for index in sorted(pick)]
        if not parents:
            print(f"{case}: nothing to perturb")
            continue
        settings = _settings(case)
        frames: list[Atoms] = []
        for parent_index, parent in enumerate(parents):
            n_substrate = int(parent.info["n_substrate"])
            fixed = set(fixed_substrate_indices(parent, n_substrate, settings).tolist())
            free = np.array([index not in fixed for index in range(len(parent))])
            for repeat, sigma in enumerate(sigmas):
                copy = parent.copy()
                copy.calc = None
                copy.constraints = []
                shift = rng.normal(0.0, sigma, size=(len(copy), 3))
                shift[~free] = 0.0
                copy.positions = copy.positions + shift
                copy.info = {
                    "n_substrate": n_substrate,
                    "parent": parent_index,
                    "parent_energy": float(parent.info[ENERGY_KEY]),
                    "parent_source": str(parent.info.get("source", "")),
                    "parent_frame": int(parent.info.get("frame", -1)),
                    "sigma": sigma,
                    "repeat": repeat,
                    "index": len(frames) + 1,
                }
                frames.append(copy)
        out = folder / "calib"
        out.mkdir(exist_ok=True)
        write(str(out / "perturbed.xyz"), frames, format="extxyz")
        write(str(out / "parents.xyz"), parents, format="extxyz")
        options = yaml.safe_load((folder / "relax.yaml").read_text())
        options["reference"] = False
        (out / "relax.yaml").write_text(
            "# Settings of the case without the reference relaxations.\n"
            + yaml.safe_dump(options, sort_keys=False)
        )
        print(f"{case}: {len(parents)} parents, {len(frames)} perturbed copies")


def merge(args: argparse.Namespace) -> None:
    """Report the distance between every re-relaxed copy and its parent."""
    table: dict[str, Any] = {}
    print(f"{'case':<24}{'pairs':>6}{'df p50':>8}{'df p95':>8}{'df max':>8}{'dE p95':>8}{'dE max':>8}{'moved':>7}")
    for case in CASES:
        folder = HERE / case / "calib"
        relaxed = folder / "relaxed" / "relaxed.xyz"
        if not relaxed.exists():
            continue
        parents = read(str(folder / "parents.xyz"), index=":")
        prints = {}
        rows = []
        for atoms in read(str(relaxed), index=":"):
            if not _usable(atoms):
                rows.append({"parent": int(atoms.info["parent"]), "df": None, "de": None, "label": atoms.info.get("label")})
                continue
            parent_index = int(atoms.info["parent"])
            n_substrate = int(atoms.info["n_substrate"])
            if parent_index not in prints:
                prints[parent_index] = fingerprint(parents[parent_index], n_substrate)
            df = float(np.abs(fingerprint(atoms, n_substrate) - prints[parent_index]).max())
            de = float(abs(atoms.info[ENERGY_KEY] - float(atoms.info["parent_energy"])))
            rows.append({"parent": parent_index, "sigma": float(atoms.info["sigma"]), "df": df, "de": de, "label": atoms.info.get("label")})
        df = np.array([row["df"] for row in rows if row["df"] is not None])
        de = np.array([row["de"] for row in rows if row["de"] is not None])
        # A copy that left its basin (a different minimum) is told by a
        # large energy difference; it is not a failure of the tolerance.
        moved = int((de > float(args.escape)).sum())
        keep = de <= float(args.escape)
        table[case] = {
            "n_pairs": len(df),
            "n_moved": moved,
            "n_unusable": sum(1 for row in rows if row["df"] is None),
            "df_p50": float(np.percentile(df[keep], 50)),
            "df_p95": float(np.percentile(df[keep], 95)),
            "df_max": float(df[keep].max()),
            "de_p95": float(np.percentile(de[keep], 95)),
            "de_max": float(de[keep].max()),
            "pairs": rows,
        }
        t = table[case]
        print(f"{case:<24}{t['n_pairs']:>6}{t['df_p50']:>8.3f}{t['df_p95']:>8.3f}{t['df_max']:>8.3f}{t['de_p95']:>8.3f}{t['de_max']:>8.3f}{moved:>7}")
    (HERE / "calib-merge.json").write_text(json.dumps(table, indent=1))
    print("df: max-norm fingerprint distance (A), dE: |energy difference| (eV), between a re-relaxed copy and its parent;")
    print(f"moved: copies whose energy differs by more than {args.escape} eV (left the basin), excluded from the percentiles.")


def _runs_of(case: str, lj: bool = False) -> dict[str, list[Atoms]]:
    """Return the runs of a case as recall.sh names them.

    With ``lj`` the runs of the Lennard-Jones ablation (``relaxed-lj``) are
    added as the arms ``deterministic-lj`` and ``random-lj``.
    """
    folder = HERE / case
    runs: dict[str, list[Atoms]] = {}
    variants = [("", "relaxed")] + ([("-lj", "relaxed-lj")] if lj else [])
    for rung in build_refs.TARGETS:
        for suffix, leaf in variants:
            path = folder / "runs" / "deterministic" / rung / leaf
            if (path / "relaxed.xyz").exists():
                runs[f"deterministic{suffix}/{rung}"] = load_run(path)
            for seed in build_refs.SEEDS:
                path = folder / "runs" / "random" / f"s{seed}" / rung / leaf
                if (path / "relaxed.xyz").exists():
                    runs[f"random{suffix}/{rung}@{seed}"] = load_run(path)
    manual = folder / "manual-relaxed"
    if (manual / "relaxed.xyz").exists():
        runs["manual/paper"] = load_run(manual)
    return runs


def scan(args: argparse.Namespace) -> None:
    """Repeat the recall analysis of every case at several tolerances."""
    cases = args.case or CASES
    taus = [float(value) for value in args.tau_f]
    results: dict[str, Any] = {}
    for case in cases:
        runs = _runs_of(case, lj=bool(args.lj))
        if not runs:
            continue
        references = yaml.safe_load((HERE / case / "reference.yaml").read_text()).get("references") or ()
        original_f, original_m = recall_module.fingerprint, recall_module.matches_reference
        # Fingerprints and criterion matches depend on the structures only,
        # so they are computed once per case and kept on disk; a scan over
        # the tolerances is then a matter of seconds.
        where: dict[int, tuple[str, int]] = {}
        for name, frames in runs.items():
            for position, atoms in enumerate(frames):
                where[id(atoms)] = (name, position)
        cache_path = HERE / case / "calib" / "cache.npz"
        store: dict[str, np.ndarray] = dict(np.load(cache_path, allow_pickle=False)) if cache_path.exists() else {}
        dirty = False

        def cached_fingerprint(atoms, size, **kw):
            nonlocal dirty
            name, position = where[id(atoms)]
            key = f"f|{name}"
            if key not in store:
                store[key] = np.array([original_f(item, int(item.info["n_substrate"]), **kw) for item in runs[name]])
                dirty = True
            return store[key][position]

        def cached_match(atoms, size, entry):
            nonlocal dirty
            name, position = where[id(atoms)]
            key = f"m|{entry['name']}|{name}"
            if key not in store:
                store[key] = np.array([original_m(item, int(item.info["n_substrate"]), entry) for item in runs[name]], dtype=bool)
                dirty = True
            return bool(store[key][position])

        recall_module.fingerprint = cached_fingerprint
        recall_module.matches_reference = cached_match
        try:
            rows = []
            grid = [(f, e) for f in taus for e in [float(v) for v in args.tau_e]]
            for tau, tau_e in grid:
                report = analyse_runs(runs, window=float(args.window), tau_f=tau, tau_e=tau_e, references=references,
                                      valid_labels=args.valid_labels or recall_module.VALID_LABELS)
                if dirty:
                    cache_path.parent.mkdir(exist_ok=True)
                    np.savez(cache_path, **store)
                    dirty = False
                if args.write_analysis and len(grid) == 1:
                    path = write_report(report, HERE / case / args.write_analysis)
                    print(f"{case}: wrote {path}")
                ref = report["reference"]
                arms = report["arms"]
                shared = {}
                for name, entry in report["literature"].items():
                    for mid in entry["minimum_ids"]:
                        shared.setdefault(mid, []).append(name)
                conflicts = sorted({tuple(v) for v in shared.values() if len(v) > 1})
                det = arms.get("deterministic", {})
                rnd = arms.get("random", {})
                row = {
                    "tau_f": tau,
                    "tau_e": tau_e,
                    "n_minima_all": ref["n_minima_all"],
                    "K_W": ref["n_minima"],
                    "coverage": ref["coverage"],
                    "chao1": ref["chao1"],
                    "f1": ref["f1"],
                    "conflicts": [list(c) for c in conflicts],
                    "fp_det": det.get("first_passage_budget"),
                    "fp_rnd": rnd.get("first_passage_budget"),
                    "fp_rnd_by_seed": rnd.get("first_passage_by_seed"),
                    "det": {r: v["recall_median"] for r, v in det.get("rungs", {}).items()},
                    "rnd": {r: (v["recall_min"], v["recall_median"], v["recall_max"]) for r, v in rnd.get("rungs", {}).items()},
                    "manual": arms.get("manual", {}).get("rungs", {}).get("paper", {}).get("recall_median"),
                    "literature": {k: {"found": v["found"], "minimum_ids": v["minimum_ids"], "e_lowest": v["e_lowest"]} for k, v in report["literature"].items()},
                    "minima": ref["minima"],
                    "e_lowest": ref["e_lowest"],
                }
                rows.append(row)
                print(f"{case:<24} tau_f={tau:<5} tau_e={tau_e:<5} K_W={row['K_W']:>4} all={row['n_minima_all']:>5} cov={row['coverage']:.3f} chao1={row['chao1']:>7.1f} "
                      f"det@g10k={row['det'].get('g10000', float('nan')):.3f} rnd@g10k={row['rnd'].get('g10000', (0, float('nan'), 0))[1]:.3f} "
                      f"fp={row['fp_det']}/{row['fp_rnd']} conflicts={len(conflicts)}", flush=True)
        finally:
            recall_module.fingerprint, recall_module.matches_reference = original_f, original_m
        results[case] = rows
        out = HERE / case / "calib"
        out.mkdir(exist_ok=True)
        (out / "scan.json").write_text(json.dumps(results[case], indent=1))
    if not args.case:
        (HERE / "calib-scan.json").write_text(json.dumps(results, indent=1))


def main(argv=None) -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("perturb")
    p.add_argument("--sigma", nargs="+", default=["0.02", "0.02", "0.05"], help="one copy per value, Angstrom")
    p.add_argument("--sample", type=int, default=40, help="relaxed placements of deterministic g01000 to add")
    p.add_argument("--seed", type=int, default=20261121)
    p.set_defaults(func=perturb)
    m = sub.add_parser("merge")
    m.add_argument("--escape", type=float, default=0.05, help="eV; a larger energy change means the copy left its basin")
    m.set_defaults(func=merge)
    s = sub.add_parser("scan")
    s.add_argument("--case", action="append")
    s.add_argument("--tau-f", nargs="+", default=["0.1", "0.15", "0.2", "0.25", "0.3", "0.5"])
    s.add_argument("--tau-e", nargs="+", default=["0.02", "0.05"])
    s.add_argument("--window", type=float, default=0.3)
    s.add_argument("--lj", action="store_true", help="add the relaxed-lj runs as arms deterministic-lj and random-lj")
    s.add_argument("--valid-labels", nargs="+", help="labels that count as minima (default: intact dissociated reconstructed)")
    s.add_argument("--write-analysis", metavar="DIR", help="with one tolerance pair: write summary.json and recall.csv to <case>/DIR")
    s.set_defaults(func=scan)
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
