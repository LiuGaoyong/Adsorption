# MLIP Relaxation, Analysis & HPC

Once Process A & B produce a deduplicated `accepted.xyz` set, downstream
relaxation, integrity classification, and basin recall analysis are handled by
`adsorption.relax` and `adsorption.analysis`.

## Batch Relaxation (`adsorption-relax run`)

`adsorption.relax.relax.run_relax` (and `adsorption-relax run`) relaxes every
frame in `accepted.xyz` using NequIP (`--calculator nequip`), EMT, or any
importable ASE calculator factory (`module:factory`), writing `relaxed.xyz` and
`relax.jsonl`.

- **Surface layer constraints**: `--free-layers N` fixes lower substrate layers
  while allowing the top $N$ layers and adsorbate to relax (`fix_substrate=True`
  holds the entire slab rigid).
- **Optional LJ pre-relaxation**: `--lj-prerelax` runs a fast rigid-body
  Lennard-Jones minimization before MLIP relaxation, preventing unphysical
  initial forces from causing MLIP extrapolations or spurious dissociation.
- **Restartability**: slicing via `--start`/`--stop` and automatic resumption
  from `relax.jsonl` support wall-time-bounded Slurm jobs.

## Chemical Integrity Labeling & Basin Recall

Every relaxed frame is automatically classified by
`adsorption.analysis.labels.label_structure` into one of four chemical
outcomes (convergence is tracked orthogonally):

- `intact`: adsorbate internal bond graph preserved and bound to the substrate.
- `dissociated`: adsorbate intramolecular bond(s) broken or rearranged.
- `desorbed`: adsorbate drifted beyond the substrate binding cutoff.
- `reconstructed`: substrate surface topology changed beyond thresholds.

`adsorption.analysis.basins` (`fingerprint`, `cluster_minima`,
`classify_motifs_and_basins`) groups relaxed frames into unique local minima
using tolerance-based interatomic distance fingerprints and two-level local
BLISS motifs. `adsorption.analysis.recall` (`analyse_runs`, `write_report`)
pools multiple campaigns to report basin recall curves and recovery against
published DFT reference criteria.

## Parallel Backends & Multi-Node Slurm HPC

Both `adsorption-run` and `adsorption-relax run` share the unified engine layer
(`adsorption._engines` backed by `arrayff.parallel`):

| Engine | Best Use Case | Key Flags |
| --- | --- | --- |
| `serial` (`n_jobs=1`) | Fast screening runs finishing in `< 2 s` | `parallel.n_jobs=1` |
| `joblib` / `multiprocessing` | Single-node CPU screening & EMT/LJ relaxation | `parallel.engine=joblib`, `parallel.threads_per_worker=1` |
| `ray` | Multi-case `BATCH_DRIVER=1` campaigns or GPU MLIP actors | `--engine ray --cpus-per-actor 4 --gpus-per-actor 1` |
| `mpi` (`MPISession`) | Static multi-node CPU screening & uniform batch relaxation (lowest latency) | `mpirun -np $SLURM_NTASKS ... parallel.engine=mpi parallel.n_jobs=-1` |
| `dask-mpi` / `dask` | Heterogeneous/straggler-heavy MLIP relaxations across Slurm nodes | `--engine dask-mpi --n-jobs -1 --interface <ib_or_roce_iface>` |

### Slurm Multi-Node Launch Template

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Native RDMA MPI screening (lowest latency, bit-for-bit identical output)
mpirun -np "$SLURM_NTASKS" adsorption-run \
    parallel.engine=mpi parallel.n_jobs=-1 parallel.threads_per_worker=1

# Dynamic load-balanced Dask-MPI batch relaxation
mpirun -np "$SLURM_NTASKS" adsorption-relax run runs/demo/accepted.xyz \
    --out runs/demo/relaxed --engine dask-mpi --n-jobs -1 \
    --cpus-per-actor 1 --interface ib0
```

!!! tip "Measured multi-node scaling"
    On dual-socket 128-core NUMA Slurm nodes (`Cu(111) 4×4×4 + CO`), native
    `mpi` reaches **44.9×** speedup (2 nodes, 128 ranks, `1.61 s` vs `72.13 s`
    serial, `159.3 frames/s`) on 256 EMT relaxations and **10.1×** on 2,304
    rigid-slab LJ optimization trials, with 100% bit-for-bit record parity
    across all engines.
