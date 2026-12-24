# Adsorption

**Deterministic adsorption configuration enumeration, zero-`Atoms` batch
screening, exchange-symmetric deduplication, sequential co-adsorption,
Boltzmann ensemble thermodynamics, and scalable MLIP relaxation on top of
ASE.**

`adsorption` separates placement and screening (**Process A & B**) from
expensive machine-learned or DFT relaxation (`adsorption-relax`), linking the
two stages through self-contained extended-XYZ trajectories. Built directly on
the independent foundation packages
[`ArrayFF`](https://liugaoyong.github.io/ArrayFF/) (`>=0.4.1`, interatomic
potentials, MIC neighbor lists, batched L-BFGS/BFGS, and HPC parallelism) and
[`GraphAtoms`](https://liugaoyong.github.io/GraphAtoms/) (`>=4.2.0`, chemical
bond graphs, exact BLISS site orbits, and local adsorption motifs), it scales
from single-atom probes on laptops to flexible co-adsorbed ensembles on
multi-node Slurm clusters.

<div class="grid cards" markdown>

-   :material-compass-outline:{ .lg .middle } **Sites, Orientations & Sampling Ladder**

    ---

    Exact BLISS symmetry-reduced sites (`GraphAtomsSites`), spherical Fibonacci
    approach grids, Super-Fibonacci $SO(3)$ rotations, hybridization-aware
    `RotamerEnsemble`, and the five-tier equal-angle covering ladder
    (`L1`–`L5`).

    [:octicons-arrow-right-24: Sites, Orientations & Sampling Ladder](user-guide/generation-and-sites.md)

-   :material-filter-check-outline:{ .lg .middle } **Zero-Atoms Screening & Deduplication**

    ---

    Vectorized `GeometryFilter.evaluate_batch`, `AdsorbateStrainFilter`,
    `ArrayFF` `PowerRepulsion`/`Mie`/LJ batched pre-relaxation, and
    `bondlist`, `bliss`, and `local_bliss` exchange-symmetric deduplication.

    [:octicons-arrow-right-24: Screening, Strain & Deduplication](user-guide/filtering-and-dedup.md)

-   :material-layers-triple-outline:{ .lg .middle } **Co-Adsorption, Ensembles & GCMC**

    ---

    Beam-pruned `SequentialAdsorptionRunner` for finite-coverage and mixed
    co-adsorption, degeneracy-aware Boltzmann conformational free energies
    ($F_{\mathrm{conf}}, S_{\mathrm{conf}}, n_{\mathrm{eff}}$), and
    `AdsorptionPoseProposal` for detailed-balance `ArrayFF.mc` GCMC.

    [:octicons-arrow-right-24: Co-Adsorption, Ensembles & GCMC](user-guide/coadsorption-and-ensemble.md)

-   :material-server-network:{ .lg .middle } **MLIP Relaxation, Analysis & HPC**

    ---

    Batch MLIP relaxation (`adsorption-relax run`), chemical integrity labeling
    (`intact`/`dissociated`/`desorbed`/`reconstructed`), basin recall analysis,
    and unified `joblib`, `multiprocessing`, `ray`, `dask`, `dask-mpi`, and
    native `mpi` execution.

    [:octicons-arrow-right-24: MLIP Relaxation, Analysis & HPC](user-guide/relaxation-and-hpc.md)

</div>

## Quick Install

```bash
pip install adsorption                    # Core placement, screening & analysis
pip install "adsorption[ray]"             # Optional Ray distributed engine
pip install "adsorption[dask-mpi]"        # Multi-node Slurm Dask-MPI backend
pip install "adsorption[mpi]"             # Native RDMA MPI (mpi4py) backend
pip install "adsorption[nequip]"          # NequIP MLIP relaxation backend
```

## Ecosystem Role

`Adsorption` consumes the two independent foundation libraries
[`ArrayFF`](https://liugaoyong.github.io/ArrayFF/) and
[`GraphAtoms`](https://liugaoyong.github.io/GraphAtoms/), and in turn powers
automated adsorption/desorption pose generation inside
[`RxNetGen`](https://liugaoyong.github.io/RxNetGen/):

```mermaid
flowchart LR
    A["ArrayFF (Potentials · MIC · Batched Opt · Parallel)"] --> AD["Adsorption (Enumeration · Screening · Co-Adsorption · Relax)"]
    G["GraphAtoms (Bond Graphs · BLISS Orbits · Local Keys)"] --> AD
    AD --> R["RxNetGen (Reaction Network · OTF-KMC)"]
    A --> R
    G --> R
```
