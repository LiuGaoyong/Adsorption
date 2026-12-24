# Adsorption 中文文档

**基于 ASE 的表面与团簇确定性吸附构型枚举、零 `Atoms` 批量筛选、交换对称去重、顺序共吸附、Boltzmann 系综热力学与可扩展机器学习势弛豫工具库。**

`adsorption` 将吸附构型放置与快速预筛（**Process A 与 Process B**）同昂贵的机器学习势或 DFT 弛豫（`adsorption-relax`）解耦，两者仅通过自包含的扩展 XYZ 轨迹文件衔接，可在不同计算节点间独立运行。本库直接构建于两大独立基础库之上——[`ArrayFF`](https://liugaoyong.github.io/ArrayFF/)（`>=0.4.1`，势函数、MIC 近邻、批量 L-BFGS/BFGS 与 HPC 并行引擎）与 [`GraphAtoms`](https://liugaoyong.github.io/GraphAtoms/)（`>=4.2.0`，化学键图、精确 BLISS 位点轨道与局域吸附基元），覆盖从笔记本上的单原子探针到多节点 Slurm 集群上的柔性多分子共吸附系综。

<div class="grid cards" markdown>

-   :material-compass-outline:{ .lg .middle } **位点、取向与采样阶梯**

    ---

    基于精确 BLISS 的对称约化位点（`GraphAtomsSites`）、球面 Fibonacci 逼近网格、Super-Fibonacci $SO(3)$ 旋转、杂化感知 `RotamerEnsemble` 与五级等角覆盖半径采样阶梯（`L1`–`L5`）。

    [:octicons-arrow-right-24: 位点、取向与采样阶梯](user-guide/generation-and-sites.md)

-   :material-filter-check-outline:{ .lg .middle } **零 `Atoms` 批量筛选与去重**

    ---

    向量化 `GeometryFilter.evaluate_batch`、`AdsorbateStrainFilter`、`ArrayFF` `PowerRepulsion`/`Mie`/LJ 批量预弛豫，以及 `bondlist`、`bliss` 与 `local_bliss` 交换对称去重。

    [:octicons-arrow-right-24: 批量筛选、应变过滤与去重](user-guide/filtering-and-dedup.md)

-   :material-layers-triple-outline:{ .lg .middle } **顺序共吸附、系综热力学与 GCMC**

    ---

    束搜索剪枝的 `SequentialAdsorptionRunner` 支持高覆盖度与多组分共吸附，配合简并度感知 Boltzmann 构象自由能（$F_{\mathrm{conf}}, S_{\mathrm{conf}}, n_{\mathrm{eff}}$）与严格细致平衡的 `AdsorptionPoseProposal` GCMC 桥接器。

    [:octicons-arrow-right-24: 顺序共吸附、系综热力学与 GCMC](user-guide/coadsorption-and-ensemble.md)

-   :material-server-network:{ .lg .middle } **机器学习势弛豫、分析与 HPC 并行**

    ---

    批量 MLIP 弛豫（`adsorption-relax run`）、四态化学完整性自动标注（`intact`/`dissociated`/`desorbed`/`reconstructed`）、势阱召回率评估，以及统一的 `joblib`、`multiprocessing`、`ray`、`dask`、`dask-mpi` 与原生 `mpi` 并行引擎。

    [:octicons-arrow-right-24: 机器学习势弛豫、分析与 HPC 并行](user-guide/relaxation-and-hpc.md)

</div>

## 快速安装

```bash
pip install adsorption                    # 核心构型生成、筛选与分析
pip install "adsorption[ray]"             # 可选 Ray 分布式引擎
pip install "adsorption[dask-mpi]"        # 多节点 Slurm Dask-MPI 后端
pip install "adsorption[mpi]"             # 原生 RDMA MPI (mpi4py) 后端
pip install "adsorption[nequip]"          # NequIP 机器学习势弛豫后端
```

## 催化计算生态定位

`Adsorption` 直接依托 [`ArrayFF`](https://liugaoyong.github.io/ArrayFF/) 与 [`GraphAtoms`](https://liugaoyong.github.io/GraphAtoms/) 两大独立底层库，并向上为 [`RxNetGen`](https://liugaoyong.github.io/RxNetGen/) 提供统一的吸附位点枚举与分子位姿生成能力：

```mermaid
flowchart LR
    A["ArrayFF（势函数 · MIC · 批量优化 · 并行引擎）"] --> AD["Adsorption（构型枚举 · 筛选 · 共吸附 · 弛豫）"]
    G["GraphAtoms（化学键图 · BLISS 轨道 · 局域键）"] --> AD
    AD --> R["RxNetGen（反应网络自动探索 · OTF-KMC）"]
    A --> R
    G --> R
```
