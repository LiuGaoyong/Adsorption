#!/usr/bin/env python
"""Draw one site-geometry image per site folder of examples/0-SingleSite.

Thin wrapper of ../_shared/plot_sites.py (layout ``single``)::

    python examples/0-SingleSite/plot_sites.py [--only FOLDER ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "_shared"))

from plot_sites import main as _main  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Draw the site images of this family."""
    return _main(
        argv,
        base=BASE,
        layout="single",
        description=__doc__.splitlines()[0],
    )


if __name__ == "__main__":
    raise SystemExit(main())
