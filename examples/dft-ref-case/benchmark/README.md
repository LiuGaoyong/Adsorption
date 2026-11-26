# Parallel benchmark of the relaxation step

Which engine of `adsorption-relax run` and which thread budget per worker
relax the most frames per node-hour on SCNetHPC-HF (128 CPUs per node, no
GPU, NequIP-OAM-S on CPU)? The 134 000 relaxations of the reference cases
are run with the answer.

Input: the 2566 accepted placements of `Cu211__CO` deterministic `g10000`
(62 atoms, nine free layers), relaxed once per configuration with the
settings of that case ([`relax.yaml`](relax.yaml), without the reference
relaxations). Ten configurations share one exclusive node and run one after
the other:

| engine | threads per worker | workers |
|:--|--:|--:|
| ray (actors, `--cpus-per-actor`) | 1, 2, 4, 8, 16 | 128 / threads |
| joblib (loky, `--threads-per-worker`) | 1, 2, 4, 8, 16 | 128 / threads |

```bash
./sync.sh push                                             # inputs + this directory
ssh SCNetHPC-HF 'cd ~/Adsorption/examples/dft-ref-case/benchmark &&
    MATRIX="ray:1 joblib:1" STOP=128 RESULTS=results-smoke sbatch bench.sbatch'  # smoke
ssh SCNetHPC-HF 'cd ~/Adsorption/examples/dft-ref-case/benchmark && sbatch bench.sbatch'
./sync.sh status
./sync.sh pull && python bench_report.py                   # results/REPORT.md
```

`bench.sbatch` takes `MATRIX`, `STOP`, `RESULTS`, `XYZ`, `CPUS` and `FORCE`
from the environment; `bench_report.py` reads `results/<engine>-c<threads>/`
and writes `summary.csv` and `REPORT.md` with throughput, CPU utilisation,
start-up and scheduling overhead, the single-structure speedup of the Torch
threads, and the agreement of the energies across the configurations.
`results*/` is not tracked by git. `bench.sbatch` puts `~/Adsorption/src`
(pushed by `sync.sh`) on `PYTHONPATH`, so the checkout is measured rather
than the package installed in the pixi environment.

## Results (2026-11-18, node5, AMD EPYC 7702, job 29470985)

| config | workers x threads | loop s | frames/h | s/step | thread speedup | util | overhead s |
|:--|--:|--:|--:|--:|--:|--:|--:|
| ray-c1 | 128 x 1 | 415 | 22 200 | 0.105 | 1.0 | 0.33 | 279 |
| **ray-c2** | 64 x 2 | **177** | **52 200** | 0.047 | 2.2 | 0.70 | 53 |
| ray-c4 | 32 x 4 | 188 | 49 200 | 0.030 | 3.5 | 0.83 | 32 |
| ray-c8 | 16 x 8 | 263 | 35 100 | 0.023 | 4.6 | 0.91 | 25 |
| ray-c16 | 8 x 16 | 436 | 21 200 | 0.020 | 5.3 | 0.95 | 22 |
| joblib-c1 | 128 x 1 | 236 | 39 100 | 0.094 | 1.0 | 0.52 | 114 |
| joblib-c2 | 64 x 2 | 199 | 46 400 | 0.043 | 2.2 | 0.57 | 86 |
| joblib-c4 | 32 x 4 | 238 | 38 800 | 0.028 | 3.4 | 0.62 | 90 |
| joblib-c8 | 16 x 8 | 317 | 29 200 | 0.021 | 4.5 | 0.69 | 97 |
| joblib-c16 | 8 x 16 | 526 | 17 600 | 0.019 | 5.0 | 0.75 | 131 |

2566 frames, 65 LBFGS steps per frame on average, peak 87 GB of memory
(128 single-thread workers). The "loop" is the relaxation loop including
the start of the engine and the loading of the model in every worker.

- **Ray with 2 to 4 CPUs per actor is the fastest: 49 000 to 52 000 frames
  per node-hour**, 1.3 times joblib at its best. Its overhead falls from
  279 s with 128 actors (128 processes importing Torch and loading the model
  from the shared file system at once) to 22 s with 8 actors; joblib's loky
  pool keeps 86 to 131 s of overhead at every width, because `_iter_joblib`
  waits for each batch of `4 * n_jobs` frames before it submits the next.
- Torch threads pay less and less: a second thread halves the time per step
  (2.2x, superlinear because 128 single-thread processes contend for memory
  bandwidth), 4 threads give 3.5x, 16 threads only 5.3x. For the full
  reference sweep, whose campaigns range from 20 to 4000 frames, `--engine
  ray --cpus-per-actor 4 --n-jobs 32` is the better default: nearly the same
  throughput as 64 x 2 on a large campaign and 20 s less start-up on each of
  the many small ones.
- Before this benchmark `_iter_ray` used `ActorPool.map`, which returns an
  actor to service only when the result of its frame is consumed in order;
  one long relaxation idled every actor that finished after it. On the same
  input that version made 4 300 frames/h with 128 actors (1424 frames in 20
  minutes, load 30 to 50 on 128 CPUs) against 22 200 frames/h now.
- The thread count changes the floating-point reduction order, so about
  0.5 % of the frames end in a different minimum (energies up to 2 eV
  apart, label agreement 99.3 to 99.6 %); the same thread count gives
  identical energies with both engines. A campaign should therefore be run
  with one thread budget throughout.
