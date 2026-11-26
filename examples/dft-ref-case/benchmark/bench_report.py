#!/usr/bin/env python3
# ruff: noqa: E501
"""Summarise the parallel benchmark written by bench.sbatch.

Every configuration ``results/<engine>-c<threads>/`` holds the output of one
``adsorption-relax run``: ``relax_summary.json`` (wall time of the relaxation
loop, which includes the start of Ray or loky and the loading of the model),
``relax.jsonl`` (per frame: seconds, steps, energy, label) and ``run.log``.
``timeline.tsv`` adds the wall time of the whole process.

Per configuration the report gives

* ``wall``: seconds of the relaxation loop; ``total``: of the whole process;
* ``frames/h``: throughput, the number that matters for a campaign;
* ``s/frame`` and ``s/step``: mean cost of one frame inside its worker, with
  the thread budget of that configuration;
* ``speedup``: ``s/step`` at one thread over ``s/step`` here, same engine, i.e.
  how much the Torch threads buy for a single structure;
* ``util``: fraction of the node's CPU time spent inside relaxations,
  ``sum(seconds) * threads / (wall * cpus)``;
* ``overhead``: ``wall - sum(seconds) * threads / cpus``, the seconds lost to
  startup, scheduling and load imbalance;
* ``unconv``: frames that did not reach fmax.

The energies of every frame are compared across the configurations: the
relaxations are the same, so the energies should agree to numerical noise.

    python bench_report.py                 # results/ -> results/REPORT.md
    python bench_report.py --results results-smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

NAME = re.compile(r"^(?P<engine>[a-z]+)-c(?P<threads>\d+)$")


def load(folder: Path) -> dict[str, Any] | None:
    """Read one configuration, or return ``None`` if it did not finish."""
    summary_path = folder / "relax_summary.json"
    match = NAME.match(folder.name)
    if match is None or not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text())
    records = []
    with (folder / "relax.jsonl").open() as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
    seconds = np.array([r.get("seconds", np.nan) for r in records], float)
    steps = np.array([r.get("n_steps", np.nan) for r in records], float)
    return {
        "config": folder.name,
        "engine": match["engine"],
        "threads": int(match["threads"]),
        "n_jobs": int(summary["n_jobs"]),
        "n_actors": summary.get("n_actors"),
        "n_frames": len(records),
        "wall": float(summary["seconds"]),
        "sum_seconds": float(np.nansum(seconds)),
        "s_per_frame": float(np.nanmean(seconds)) if len(seconds) else np.nan,
        "s_per_step": float(np.nansum(seconds) / max(np.nansum(steps), 1.0)),
        "steps": float(np.nanmean(steps)) if len(steps) else np.nan,
        "unconverged": int(sum(not r.get("converged", False) for r in records)),
        "failed": int(sum(r.get("label") == "failed" for r in records)),
        "energies": {
            int(r["frame"]): r["energy"]
            for r in records
            if r.get("energy") is not None
        },
        "labels": {int(r["frame"]): r.get("label") for r in records},
    }


def read_timeline(path: Path) -> dict[str, dict[str, Any]]:
    """Return the process wall time of every configuration, by name."""
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            rows[row["config"]] = {
                "total": int(row["end"]) - int(row["start"]),
                "exit": int(row["exit"]),
            }
    return rows


def fmt(value: Any, digits: int = 1) -> str:
    """Format a number for the table."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main(argv: list[str] | None = None) -> int:
    """Write summary.csv and REPORT.md of one results directory."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default="results", type=Path)
    parser.add_argument("--out", type=Path, help="report directory")
    args = parser.parse_args(argv)
    results: Path = args.results
    out: Path = args.out or results
    node = {}
    if (results / "node.json").exists():
        node = json.loads((results / "node.json").read_text())
    cpus = int(node.get("cpus", 128))
    timeline = read_timeline(results / "timeline.tsv")

    rows = [
        item
        for item in (load(folder) for folder in sorted(results.iterdir()))
        if item is not None
    ]
    if not rows:
        raise SystemExit(f"no finished configuration under {results}")
    rows.sort(key=lambda r: (r["engine"], r["threads"]))
    base = {
        r["engine"]: r["s_per_step"] for r in rows if r["threads"] == 1
    }
    for row in rows:
        row["frames_per_hour"] = 3600.0 * row["n_frames"] / row["wall"]
        row["util"] = row["sum_seconds"] * row["threads"] / (row["wall"] * cpus)
        row["overhead"] = row["wall"] - row["sum_seconds"] * row["threads"] / cpus
        one = base.get(row["engine"])
        row["speedup"] = one / row["s_per_step"] if one else np.nan
        extra = timeline.get(row["config"], {})
        row["total"] = extra.get("total")
        row["exit"] = extra.get("exit")

    # Energy agreement over the frames every configuration relaxed.
    common = set.intersection(*(set(r["energies"]) for r in rows))
    reference = rows[0]
    for row in rows:
        if not common:
            row["max_de"] = np.nan
            row["label_agree"] = np.nan
            continue
        de = [
            abs(row["energies"][f] - reference["energies"][f]) for f in common
        ]
        agree = [row["labels"][f] == reference["labels"][f] for f in common]
        row["max_de"] = float(max(de))
        row["label_agree"] = float(np.mean(agree))

    columns = [
        "config", "engine", "threads", "n_jobs", "n_frames", "wall", "total",
        "frames_per_hour", "s_per_frame", "s_per_step", "steps", "speedup",
        "util", "overhead", "unconverged", "failed", "max_de", "label_agree",
        "exit",
    ]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in columns})

    best = max(rows, key=lambda r: r["frames_per_hour"])
    lines = [
        "# Parallel benchmark of `adsorption-relax run`",
        "",
        f"Node: {node.get('host', '?')}, {cpus} CPUs, job {node.get('job', '?')}. "
        f"Input: `{node.get('xyz', '?')}`"
        + (f", first {node['stop']} frames" if node.get("stop") else "")
        + f". Energies compared against `{reference['config']}` over "
        f"{len(common)} common frames.",
        "",
        "| config | n_jobs x threads | frames | wall s | total s | frames/h | "
        "s/frame | s/step | steps | speedup | util | overhead s | unconv | "
        "max dE eV | labels |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['config']} | {r['n_jobs']} x {r['threads']} | {r['n_frames']} "
            f"| {fmt(r['wall'])} | {fmt(r['total'])} | {fmt(r['frames_per_hour'], 0)} "
            f"| {fmt(r['s_per_frame'], 2)} | {fmt(r['s_per_step'], 3)} "
            f"| {fmt(r['steps'])} | {fmt(r['speedup'], 2)} | {fmt(r['util'], 2)} "
            f"| {fmt(r['overhead'], 0)} | {r['unconverged']} "
            f"| {fmt(r['max_de'], 4)} | {fmt(r['label_agree'], 3)} |"
        )
    lines += [
        "",
        f"Fastest: `{best['config']}` at {best['frames_per_hour']:.0f} frames/h "
        f"(util {best['util']:.2f}).",
        "",
        "wall: relaxation loop including Ray/loky start-up and model loading; "
        "total: the whole process. speedup: s/step at one thread of the same "
        "engine over s/step here. util: sum(seconds) x threads / (wall x cpus). "
        "overhead: wall - sum(seconds) x threads / cpus.",
    ]
    mem = results / "mem.log"
    if mem.exists():
        used = [
            float(line.split("\t")[1])
            for line in mem.read_text().splitlines()[1:]
            if line.split("\t")[1].replace(".", "").isdigit()
        ]
        if used:
            lines += ["", f"Peak memory used on the node: {max(used) / 1024:.1f} GB."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out / 'summary.csv'}, {out / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
