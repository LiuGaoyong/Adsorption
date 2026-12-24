# API Overview

The `adsorption` public API is organized into modular subpackages mirroring the
two-process architecture (generation, filtering/deduplication, co-adsorption,
relaxation, analysis, and GCMC bridging):

| Reference Page | Modules Covered |
| --- | --- |
| [Generation & Geometry](generate-and-geometry.md) | `adsorption.generate`, `adsorption.generate.adsorbate`, `adsorption.generate.ladder`, `adsorption.geometry` |
| [Pipeline, Filters & Deduplication](filters-and-dedup.md) | `adsorption.base`, `adsorption.base.pipeline`, `adsorption.filters`, `adsorption.dedup` |
| [Co-Adsorption, Analysis, Relaxation & GCMC](coadsorption-analysis-and-mc.md) | `adsorption.coadsorption`, `adsorption.analysis.*`, `adsorption.relax.relax`, `adsorption.runner`, `adsorption.mc_bridge` |

Top-level convenience imports (`from adsorption import ...`) lazily expose the
most common classes while keeping cold-start imports fast (`~5 ms`, no eager
`torch`/`ray`/`pymatgen` imports).
