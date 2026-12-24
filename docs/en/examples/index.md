# Examples Overview

The `examples/` directory in the `Adsorption` repository contains curated
benchmark galleries and reproducible DFT reference workflows spanning four
families:

<div class="grid cards" markdown>

-   :material-atom:{ .lg .middle } **`examples/0-SingleSite/`**

    ---

    96 single-site benchmark combinations across diverse substrate cores and
    adsorbates, rendered from a shared manifest and template.

-   :material-grid:{ .lg .middle } **`examples/1-MultiSite/`**

    ---

    Six multi-site periodic surface and nanoparticle systems demonstrating
    symmetry-reduced site enumeration and global deduplication.

-   :material-molecule:{ .lg .middle } **`examples/2-FlexibleAdsorbate/`**

    ---

    Flexible hydrocarbon galleries (`n`-hexane and 1,5-hexadiene) showcasing
    rotamer / ETKDG conformer ensembles and strain screening.

-   :material-flask-outline:{ .lg .middle } **`examples/dft-ref-case/`**

    ---

    Seven published DFT adsorption benchmark studies comparing deterministic
    vs. random placement at equal candidate budgets, with basin calibration
    and recall reporting.

</div>

See [Gallery & DFT Reference Workflows](workflows.md) for rendering overlays,
density tiers, `BATCH_DRIVER=1` execution, and cluster setup.
