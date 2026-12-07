#!/usr/bin/env python
"""Draw the site images of one example family.

Shared by the ``plot_sites.py`` of ``examples/0-SingleSite``,
``examples/1-MultiSite`` and ``examples/2-FlexibleAdsorbate``.

For every ``<family>/<folder>/`` the script reads a representative adsorbate
config (``CO/run.yaml``, else the first ``*/run.yaml``), rebuilds the
substrate and highlights site cores with the shared four-view
:func:`adsorption.utils.plot.plot` helper.

``--layout single`` (0-SingleSite): one centred image per site core,
``<site>/site.png`` (``site_<i>.png`` when a folder declares several cores).
``--layout multi`` (1-MultiSite, 2-FlexibleAdsorbate): every core of the
system highlighted in one image, ``<system>/sites.png``.

    python examples/_shared/plot_sites.py examples/1-MultiSite --layout multi
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml
from ase import Atoms
from hydra.utils import instantiate

from adsorption.geometry import build_site
from adsorption.utils.plot import plot

LAYOUTS = ("single", "multi")


@contextmanager
def _chdir(path: Path) -> Iterator[None]:
    """Temporarily change the working directory."""
    current = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(current)


def _site_cores(raw: object) -> list[list[int]]:
    """Normalize a ``sites`` declaration into core sets."""
    if isinstance(raw, int):
        return [[int(raw)]]
    sequence = list(raw)  # type: ignore[arg-type]
    if not sequence:
        raise ValueError("sites must not be empty.")
    if all(isinstance(item, (int, np.integer)) for item in sequence):
        return [[int(item) for item in sequence]]
    return [[int(item) for item in core] for core in sequence]


def _centered_view(substrate: Atoms, core: Sequence[int]) -> Atoms:
    """Return the substrate view centred on one site, its core highlighted."""
    site = build_site(substrate, list(core))
    show = substrate.copy()
    if any(show.pbc):
        shift = np.asarray(show.cell.array, dtype=float).sum(axis=0) / 2.0
        shift = shift - np.asarray(site.center, dtype=float)
        show.translate(shift)
        show.wrap(pbc=True)
    show.numbers[site.core_indices] = 79
    return show


def _config_path(folder: Path) -> Path | None:
    """Return the representative run.yaml of one folder, if any."""
    config_path = folder / "CO" / "run.yaml"
    if config_path.is_file():
        return config_path
    candidates = sorted(folder.glob("*/run.yaml"))
    return candidates[0] if candidates else None


def _draw_single(folder: Path, config_path: Path) -> int:
    """Write one centred image per site core; return the image count."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    substrate = instantiate(dict(config["substrate"]))
    cores = _site_cores(config.get("sites", [0]))
    for index, core in enumerate(cores):
        show = _centered_view(substrate, core)
        name = "site.png" if len(cores) == 1 else f"site_{index}.png"
        path = plot(show, folder / name)
        print(f"wrote {path}")
    return len(cores)


def _draw_multi(folder: Path, config_path: Path) -> int:
    """Write one image with every site core highlighted; return 1."""
    with _chdir(config_path.parent):
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        substrate = instantiate(dict(config["substrate"]))
    sites = [
        [int(index) for index in core] for core in config.get("sites", [])
    ]
    view = substrate.copy()
    for core in sites:
        site = build_site(substrate, core)
        view.numbers[site.core_indices] = 79
    path = plot(view, folder / "sites.png")
    print(f"wrote {path}")
    return 1


def main(
    argv: list[str] | None = None,
    *,
    base: Path | None = None,
    layout: str | None = None,
    description: str | None = None,
) -> int:
    """Draw the site images of one family.

    Args:
        argv: Optional command-line arguments.
        base: Family directory; when omitted it is the first positional
            argument.
        layout: ``single`` or ``multi``; when omitted it comes from
            ``--layout``.
        description: Help text of the command line.

    Returns:
        int: Process exit code.
    """
    parser = argparse.ArgumentParser(
        description=description or "Draw the site images of one family."
    )
    if base is None:
        parser.add_argument("family", help="Example family directory.")
    if layout is None:
        parser.add_argument("--layout", choices=LAYOUTS, default="multi")
    folder_kind = "site" if layout == "single" else "system"
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        help=f"Restrict to one {folder_kind} folder (repeatable).",
    )
    args = parser.parse_args(argv)
    family = Path(args.family).resolve() if base is None else base
    kind = args.layout if layout is None else layout
    if kind not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {kind!r}.")
    draw = _draw_single if kind == "single" else _draw_multi

    written = 0
    for folder in sorted(path for path in family.iterdir() if path.is_dir()):
        if args.only and folder.name not in set(args.only):
            continue
        config_path = _config_path(folder)
        if config_path is None:
            continue
        written += draw(folder, config_path)
    noun = "site" if kind == "single" else "system"
    print(f"done: {written} {noun} image(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
