#!/usr/bin/env python
"""Draw one flexible-adsorbate overview per system of 2-FlexibleAdsorbate.

Thin wrapper of ../_shared/plot_sites.py (layout ``multi``)::

    python examples/2-FlexibleAdsorbate/plot_sites.py [--only FOLDER ...]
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
        layout="multi",
        description=__doc__.splitlines()[0],
    )


if __name__ == "__main__":
    raise SystemExit(main())
