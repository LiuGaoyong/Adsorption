# 机器学习势弛豫、分析与 HPC 并行

当 Process A 与 Process B 生成去重后的 `accepted.xyz` 后，下游的批量结构弛豫、化学完整性标注与势阱召回率评估由 `adsorption.relax` 与 `adsorption.analysis` 接管。

## 批量结构弛豫（`adsorption-relax run`）

`adsorption.relax.relax.run_relax`（以及 CLI `adsorption-relax run`）使用 NequIP（`--calculator nequip`）、EMT 或任意可导入的 ASE 计算器工厂（`module:factory`）弛豫 `accepted.xyz` 中的每一帧，并输出 `relaxed.xyz` 与 `relax.jsonl`。

- **表层约束**：`--free-layers N` 固定底部底物原子，仅放开最表层 $N$ 层与吸附质自由优化（`fix_substrate=True` 则固定全部底物原子）。
- **可选 LJ 预弛豫**：启用 `--lj-prerelax` 后先对每帧执行快速的固定底物刚体 Lennard-Jones 预优化，避免初始受力过大导致机器学习势外推崩溃或非物理裂解。
- **分段与断点续算**：通过 `--start`/`--stop` 切分大型轨迹并读取已有 `relax.jsonl` 自动续算，适配限时 Slurm 作业。

## 化学完整性标注与势阱召回分析

`adsorption.analysis.labels.label_structure` 会对每个弛豫结构自动判定化学状态（优化收敛与否单独记录）：

- `intact`：吸附质内部化学键图完整保留且与底物保持成键；
- `dissociated`：吸附质内部发生断键或骨架重排；
- `desorbed`：吸附质脱离底物键合截断距离；
- `reconstructed`：底物表层键合拓扑发生超阈值重构。

`adsorption.analysis.basins`（`fingerprint`、`cluster_minima`、`classify_motifs_and_basins`）基于容差距离指纹与两级局域 BLISS 基元将弛豫结果聚类为唯一局域极小；`adsorption.analysis.recall`（`analyse_runs`、`write_report`）用于合并多组运行结果，输出势阱召回曲线及对文献参考构型的覆盖情况。

## 统一并行后端与多节点 Slurm HPC

`adsorption-run` 与 `adsorption-relax run` 共用基于 `arrayff.parallel` 的引擎调度层（`adsorption._engines`）：

| 并行引擎 | 最佳适用场景 | 关键参数 |
| --- | --- | --- |
| `serial`（`n_jobs=1`） | 耗时 `< 2 s` 的轻量几何筛选任务 | `parallel.n_jobs=1` |
| `joblib` / `multiprocessing` | 单节点多核 CPU 筛选与 EMT/LJ 弛豫 | `parallel.engine=joblib`, `parallel.threads_per_worker=1` |
| `ray` | 多算例 `BATCH_DRIVER=1` 批处理或 GPU MLIP Actor 弛豫 | `--engine ray --cpus-per-actor 4 --gpus-per-actor 1` |
| `mpi`（`MPISession`） | 多节点静态 CPU 筛选与均衡批量弛豫（通信延迟最低） | `mpirun -np $SLURM_NTASKS ... parallel.engine=mpi parallel.n_jobs=-1` |
| `dask-mpi` / `dask` | 耗时不均、存在长尾慢帧的多节点 MLIP 弛豫 | `--engine dask-mpi --n-jobs -1 --interface <ib_or_roce_iface>` |

### Slurm 多节点启动模板

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# 原生 RDMA MPI 批量筛选（延迟最低，结果逐位一致）
mpirun -np "$SLURM_NTASKS" adsorption-run \
    parallel.engine=mpi parallel.n_jobs=-1 parallel.threads_per_worker=1

# 动态负载均衡 Dask-MPI 批量弛豫
mpirun -np "$SLURM_NTASKS" adsorption-relax run runs/demo/accepted.xyz \
    --out runs/demo/relaxed --engine dask-mpi --n-jobs -1 \
    --cpus-per-actor 1 --interface ib0
```

!!! tip "实测多节点扩展性能"
    在双路 128 核 NUMA Slurm 节点上（`Cu(111) 4×4×4 + CO`），原生 `mpi` 在 256 帧 EMT 批量弛豫中取得 **44.9×** 加速比（2 节点 128 进程，`1.61 s` vs 串行 `72.13 s`，`159.3 frames/s`），在 2,304 候选刚性底物 LJ 优化筛选中取得 **10.1×** 加速比，且跨所有引擎保持 100% 逐位一致的记录校验和。
