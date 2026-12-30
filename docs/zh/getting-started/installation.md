# 安装指南

`adsorption` 要求 **Python 3.12–3.13**，直接依赖 `arrayff>=0.4.1`、`graphatoms>=4.2.0`、`ase`、`numpy`、`scipy`、`scikit-learn`、`rdkit>=2025`、`hydra-core`、`joblib` 与 `pyyaml`。

## 通过 PyPI 安装

```bash
pip install adsorption
```

按需安装分布式 HPC 并行、第三方位点识别、机器学习势弛豫或本地文档构建扩展：

| 可选扩展 | 依赖包 | 适用场景 |
| --- | --- | --- |
| `adsorption[nequip]` | `nequip>=0.17.0` | 在 `adsorption-relax` 中调用 NequIP 机器学习势 |
| `adsorption[ray]` | `ray>=2.50` | 单节点或多节点 Ray Actor 并行 |
| `adsorption[mpi]` | `mpi4py>=3.1` | 原生 RDMA SPMD MPI 并行（`parallel.engine=mpi`） |
| `adsorption[dask]` | `dask`, `distributed` | 独立 Dask 调度器并行 |
| `adsorption[dask-mpi]` | `dask-mpi`, `mpi4py`, `dask`, `distributed` | 多节点 Slurm 集群 Dask-MPI 并行 |
| `adsorption[pymatgen]` | `pymatgen>=2023.6` | `PymatgenSites`（`AdsorbateSiteFinder`）适配 |
| `adsorption[acat]` | `acat>=2.0` | `AcatSites` 适配 |
| `adsorption[docs]` | `mkdocs`, `mkdocs-material`, `mkdocs-static-i18n`, `mkdocstrings[python]`, `python-docx` | 本地构建中英双语文档站点 |

## 源码开发安装（`uv`）

开发环境统一使用 `uv` 管理：

```bash
git clone https://github.com/LiuGaoyong/Adsorption.git
cd Adsorption
uv sync --all-groups
uv run pytest -n auto
```

!!! note "固定官方 PyPI 源"
    `pyproject.toml` 与 `uv.lock` 固定指向官方 PyPI（`https://pypi.org/simple`）。如需在本地使用国内镜像，请通过环境变量 `UV_DEFAULT_INDEX` 或 `~/.config/uv/uv.toml` 配置，切勿写入 `pyproject.toml`。

## 版本兼容性矩阵

| `adsorption` | Python | `graphatoms` | `arrayff` | 主要变化 |
| --- | --- | --- | --- | --- |
| `0.4.1` | `3.12–3.13` | `>=4.2.0` | `>=0.4.1` | 参差 `adsorbate_groups` extxyz 安全往返、MPI 单会话与续算修复、统一 `O(m^2)` `unwrap_mst`、公开位点 API、`include_polar_xh=True` 默认值、`pre_relax_dedup` 与小晶胞缓存 |
| `0.4.0` | `3.12–3.13` | `>=4.2.0` | `>=0.4.1` | `L1`–`L5` 采样阶梯、`RotamerEnsemble`、零 `Atoms` 批量筛选、`SequentialAdsorptionRunner`、Boltzmann 系综与 GCMC 桥接 |
| `0.3.3` | `3.12–3.13` | `4.1.0` | `0.2.0–0.3.0` | 刚性底物 BLISS 与局域 BLISS 去重 |
| `0.3.2` | `3.12–3.13` | `4.0.0` | `0.2.0–0.3.0` | 适配 `graphatoms 4.0` 与 `arrayff>=0.2` |
