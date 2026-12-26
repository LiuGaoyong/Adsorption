# Release & GitHub Pages Guide

This guide documents local bilingual documentation builds, GitHub Pages
activation, the three-workflow CI/CD trigger matrix, and the release checklist
for `Adsorption`.

## Local Preview & Strict Build

Install the documentation extra (`adsorption[docs]`) and run a strict build or
live preview server:

```bash
uv sync --extra docs --no-dev --no-install-project
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs build --strict
NO_MKDOCS_2_WARNING=1 uv run --no-sync mkdocs serve
```

To verify a strict build without modifying your active `.venv`:

```bash
NO_MKDOCS_2_WARNING=1 uv run --isolated --frozen --extra docs --no-dev mkdocs build --strict
```

Generated output layout:

- Default English site: `site/index.html`
- Simplified Chinese site: `site/zh/index.html`

!!! tip "Keep English and Chinese documentation symmetric"
    Whenever you add or rename a page under `docs/en/`, create the matching
    Simplified Chinese page under `docs/zh/` and update
    `plugins.i18n.languages[zh].nav_translations` in `mkdocs.yml`.

## Enabling GitHub Pages (One-Time Setup)

1. Open `LiuGaoyong/Adsorption` on GitHub and navigate to **Settings → Pages**.
2. Under **Build and deployment → Source**, select **GitHub Actions**.
3. Trigger **Actions → Docs → Run workflow** for the initial deployment (or
   push a `docs/**` update to `main` / push a `vX.Y.Z` tag).

The live documentation publishes to
<https://liugaoyong.github.io/Adsorption/>.

## Automated CI/CD Trigger Matrix

`Adsorption` separates code quality gates, bilingual documentation publishing,
and package releases into three non-overlapping workflows:

- **Code Quality & Tests (`pytest.yml`)**:
  - Runs on pushes to `main` and pull requests (automatically skipping
    doc-only changes via `paths-ignore`: `docs/**`, `mkdocs.yml`,
    `.github/workflows/docs.yml`, `**/*.md`), on manual `workflow_dispatch`,
    and via `workflow_call` when invoked as a release gate from `wheel.yml`.
  - Runs 4 parallel jobs: `lint` (`ruff check src benchmarks`, `uv lock --check`),
    `typecheck` (`pyright`), `test` (Ubuntu × Python 3.12/3.13, plus optional
    `test_macos` on manual `workflow_dispatch`), and
    `minimal` (hard dependencies only, verifying optional extras skip cleanly).
- **Bilingual Documentation (`docs.yml`)**:
  - Runs strict `mkdocs build --strict` plus rendered-HTML icon/math/directive
    verification on PRs touching `docs/**`, `mkdocs.yml`,
    `src/adsorption/**/*.py`, `pyproject.toml`, or `.github/workflows/docs.yml`
    (build only, no deploy).
  - Automatically builds and deploys GitHub Pages on `main` pushes matching
    those paths, any `v*` tag push, GitHub Release publication, or manual
    `workflow_dispatch`.
- **Build & Release (`wheel.yml`)**:
  - Triggered only on `v*` tag pushes and manual `workflow_dispatch` dry-run
    builds.
  - Gates tag releases on the full `pytest.yml` suite and `check_tag`
    (verifying tag `vX.Y.Z` matches `[project].version`), builds wheel/sdist
    (`uv build`) and conda packages (`pixi publish`), publishes to PyPI via
    Trusted Publishing, and creates/updates the GitHub Release via native
    `gh release`.

## Release Checklist

1. Update `[project].version` in `pyproject.toml`.
2. Refresh both lockfiles pinned strictly to official PyPI:
   ```bash
   UV_NO_CONFIG=1 uv lock --default-index https://pypi.org/simple
   pixi lock
   UV_NO_CONFIG=1 uv lock --check --default-index https://pypi.org/simple
   pixi lock --check
   ```
3. Verify released PyPI versions (`https://pypi.org/pypi/adsorption/json`) and
   finalize `CHANGELOG.md` headings, dates, and PyPI links.
4. Run full local verification:
   ```bash
   uv run ruff check src benchmarks
   uv run pyright
   uv run pytest -n auto
   NO_MKDOCS_2_WARNING=1 uv run --isolated --frozen --extra docs --no-dev mkdocs build --strict
   ```
5. Push tag `vX.Y.Z`: `wheel.yml` runs the `pytest.yml` gate and publishes
   PyPI + conda + GitHub Release artifacts, while `docs.yml` refreshes
   <https://liugaoyong.github.io/Adsorption/>.
