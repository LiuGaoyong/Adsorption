# Installation

`adsorption` requires **Python 3.12–3.13** and depends directly on
`arrayff>=0.4.1`, `graphatoms>=4.2.0`, `ase`, `numpy`, `scipy`, `scikit-learn`,
`rdkit>=2025`, `hydra-core`, `joblib`, and `pyyaml`.

## From PyPI

```bash
pip install adsorption
```

Install optional extras for distributed HPC execution, alternative site
finders, MLIP relaxation, or documentation builds:

| Extra | Packages | Use Case |
| --- | --- | --- |
| `adsorption[nequip]` | `nequip>=0.17.0` | NequIP MLIP relaxation in `adsorption-relax` |
| `adsorption[ray]` | `ray>=2.50` | Ray actor execution on single or multi-node clusters |
| `adsorption[mpi]` | `mpi4py>=3.1` | Native RDMA SPMD MPI execution (`parallel.engine=mpi`) |
| `adsorption[dask]` | `dask`, `distributed` | Standalone Dask scheduler execution |
| `adsorption[dask-mpi]` | `dask-mpi`, `mpi4py`, `dask`, `distributed` | Multi-node Slurm Dask-MPI execution |
| `adsorption[pymatgen]` | `pymatgen>=2023.6` | `PymatgenSites` (`AdsorbateSiteFinder`) adapter |
| `adsorption[acat]` | `acat>=2.0` | `AcatSites` adapter |
| `adsorption[docs]` | `mkdocs`, `mkdocs-material`, `mkdocs-static-i18n`, `mkdocstrings[python]`, `python-docx` | Local bilingual documentation builds |

## From Source (`uv`)

Development environments are managed with `uv`:

```bash
git clone https://github.com/LiuGaoyong/Adsorption.git
cd Adsorption
uv sync --all-groups
uv run pytest -n auto
```

!!! note "Official PyPI pinning"
    `pyproject.toml` and `uv.lock` are pinned to official PyPI
    (`https://pypi.org/simple`). If you use a local PyPI mirror, configure
    `UV_DEFAULT_INDEX` or `~/.config/uv/uv.toml` locally rather than editing
    `pyproject.toml`.

## Version Compatibility

| `adsorption` | Python | `graphatoms` | `arrayff` | Notes |
| --- | --- | --- | --- | --- |
| `0.4.1` | `3.12–3.13` | `>=4.2.0` | `>=0.4.1` | Ragged `adsorbate_groups` extxyz safety, MPI session & resume fixes, unified `O(m^2)` `unwrap_mst`, public site API, `include_polar_xh=True` default, `pre_relax_dedup`, cached small-cell screening |
| `0.4.0` | `3.12–3.13` | `>=4.2.0` | `>=0.4.1` | Sampling ladder `L1`–`L5`, `RotamerEnsemble`, zero-`Atoms` screening, `SequentialAdsorptionRunner`, Boltzmann ensemble & GCMC bridge |
| `0.3.3` | `3.12–3.13` | `4.1.0` | `0.2.0–0.3.0` | Rigid-substrate BLISS & local BLISS deduplication |
| `0.3.2` | `3.12–3.13` | `4.0.0` | `0.2.0–0.3.0` | Adapted to `graphatoms 4.0` and `arrayff>=0.2` |
