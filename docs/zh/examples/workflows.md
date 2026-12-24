# 案例库与 DFT 基准工作流

## 共享案例库驱动（`0-SingleSite`、`1-MultiSite`、`2-FlexibleAdsorbate`）

三组案例库复用 `examples/_shared/` 与 `examples/build_cases.py` 中的共享脚本：

- 每个目录维护一份 `manifest.yaml` 与 `run.template.yaml`；
- `examples/build_cases.py` 按“清单 → 模板 → 可选覆写层”顺序深度合并，为每个算例渲染出独立的 `run.yaml`（已被 `.gitignore` 忽略）；
- `examples/density-tiers/run.tier{1..5}.yaml` 提供五档采样密度覆写（每组位点与构象从 600 至 200,000 候选不等）。

```bash
# 在单个 Python 进程内以 tier2 密度运行全部 96 个单一位点算例
BATCH_DRIVER=1 OVERLAY=$PWD/examples/density-tiers/run.tier2.yaml \
    N_JOBS=8 examples/0-SingleSite/run_all.sh

# 为单个多位点体系绘制四视图诊断图
python examples/1-MultiSite/plot_sites.py --only S2-Cu111
```

使用共享弛豫配置 `examples/relax.yaml` 弛豫任意算例输出：

```bash
adsorption-relax run examples/1-MultiSite/S2-Cu111/results/accepted.xyz \
    --config examples/relax.yaml
```

## 文献 DFT 基准套件（`examples/dft-ref-case/`）

`examples/dft-ref-case/` 复现 7 组已发表 DFT 吸附体系：

- `CaO(001)` 上的甲酸（`HCOOH`）与甲酸乙酯；
- `Pt(111)`、`Pd(111)` 与 `Cu(111)` 上的苯（`C6H6`）；
- `Pd(111)` 上的 1-己烯；
- 台阶面 `Cu(211)` 上的 `CO`。

标准工作流：

1. 本地运行 `python examples/dft-ref-case/build_refs.py build` 生成等预算的确定性与随机候选构型；
2. 依据目标集群修改 `examples/dft-ref-case/cluster.env` 并同步更新 `#SBATCH` 指令头，随后上传并提交 `relax.sbatch`；
3. 如需标定势阱指纹与能量容差（`tau_f`、`tau_e`），运行 `calibrate_tau.py perturb | merge | scan`；
4. 通过各算例目录下的 `recall.sh`（调用 `adsorption-relax recall`）汇总势阱召回率与文献构型恢复结果。

!!! note "集群脚本面向 HPC 环境"
    `examples/dft-ref-case/` 中的默认 Slurm 脚本面向独占 128 核 HPC 分区；在其它集群提交前请先适配 `cluster.env` 与 `#SBATCH` 配置。
