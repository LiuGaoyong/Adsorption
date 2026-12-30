# Sites, Orientations & Sampling Ladder

Process A constructs deterministic adsorption trial geometries as a Cartesian
product over **sites**, **adsorbate conformers**, **approach directions** on
$S^2$, **molecular orientations** on $SO(3)$, and **radial anchor distances**
$d$.

## Site Sources

All site sources implement the `SiteSource` interface in `adsorption.geometry`
and produce `ResolvedSites` containing each site's `core` atom indices,
outward normal, and local `SiteFrame`:

| Site Source | Behavior |
| --- | --- |
| `GraphAtomsSites` | Uses `graphatoms.system.adsorption` to enumerate exposed top, bridge, and hollow sites up to `max_ncore`, reducing symmetry-equivalent cores via exact BLISS (`reduce_method="bliss"`) or WL orbits. Supports `exclude_adsorbate_atoms=True` and `respect_tags=True` to distinguish symmetry-broken sites on partially covered surfaces. |
| `AutoSites` | Convenience default choosing symmetry-unique exposed sites on slabs and clusters. |
| `TopLayerSites` | Selects every exposed top-layer atom without symmetry reduction. |
| `ExplicitSites` | Accepts user-specified atom indices (`[0]` or `[[0], [0, 1], [0, 1, 2]]`). |
| `PymatgenSites` | Optional adapter over `pymatgen.analysis.adsorption.AdsorbateSiteFinder` (`adsorption[pymatgen]`). |
| `AcatSites` | Optional adapter over `acat` (`adsorption[acat]`). |
| `WardSiteSelection` | Hierarchical Ward clustering over local environment descriptors for sub-selecting representative sites on disordered or amorphous nanoparticles. |

## Orientation Grids & Shape Detection

`build_orientation("auto", adsorbate, n=n_rot)` inspects the molecular inertia
tensor via `detect_shape` and selects the minimal non-redundant rotational
manifold:

- **Monatomic** (`"atom"`): trivial identity rotation (`n_rot = 1`).
- **Linear** (`"linear"`): unit sphere $S^2$ (e.g., `ShortestArcSet`), avoiding
  degenerate spin rolls around the molecular axis.
- **Planar / 3D** (`"nonlinear"`): full $SO(3)$ sampled deterministically with
  **Super-Fibonacci quaternions** (`SuperFibonacciSO3`), which provide
  near-optimal dispersion on $SO(3)$ without Euler-angle gimbal clustering.

Approach vectors $\widehat{OA}$ are placed on a **spherical Fibonacci grid**
(`FibonacciGrid`). With `hemisphere=True` (default), only outward-facing
directions relative to the local surface normal are retained.

## Equal-Angle Covering Ladder (`L1`–`L5`)

Instead of tuning `n_oa`, `n_rot`, and `d_step` independently, `adsorption 0.4`
provides five standardized rungs (`LADDER_RUNGS` / `Sampling.from_ladder`)
matched by exact convex-hull angular covering radius $\theta_{\mathrm{cov}}$
(within $0.2^\circ$ between $S^2$ spherical Fibonacci directions and
$\mathrm{SO}(3)$ Super-Fibonacci rotations), plus analytical inversion via
`coverage_radius_to_grid` for arbitrary custom angles:

| Rung | `n_oa` | `n_rot` | $\theta_{\mathrm{cov}}$ (deg) | `d_step` (Å) |
| --- | ---: | ---: | ---: | ---: |
| `L1` | 7 | 71 | 58.6 | 0.50 |
| `L2` | 12 | 141 | 45.1 | 0.35 |
| `L3` | 25 | 438 | 31.3 | 0.25 |
| `L4` | 50 | 1116 | 22.2 | 0.20 |
| `L5` | 100 | 3200 | 15.6 | 0.15 |

For custom target angles in `coverage_radius_to_grid`:

- On $S^2$, spherical caps of angular radius $\theta$ cover area
  $2\pi(1 - \cos\theta)$, determining $N_{OA}(\theta)$.
- On $SO(3)$ (volume $\pi^2$ in $\mathbb{R}P^3$ half-angle coordinates
  $r = \theta/2$), exact unit-$S^3$ geodesic balls of volume
  $2\pi\left(r - \frac{1}{2}\sin(2r)\right)$ (approaching
  $\frac{4}{3}\pi r^3$ at small angles) determine $N_{\mathrm{rot}}(\theta)$.
- Radial step size `d_step` scales proportionally with $\theta_{\mathrm{cov}}$
  ($0.25\,\text{\AA}$ at $20^\circ$).

```python
from adsorption.generate import Sampling, ladder_rung, coverage_radius_to_grid

rung = ladder_rung("L3")
print(rung.theta_cov_deg, rung.n_oa, rung.n_rot, rung.d_step)

sampling = Sampling.from_ladder("L3", hemisphere=True)
custom_rung = coverage_radius_to_grid(18.0)
```

## Flexible Adsorbates: `RotamerEnsemble` & `ETKDGEnsemble`

Flexible adsorbates with rotatable bonds are represented as ensembles of rigid
conformers (`AdsorbateSource`):

- `SingleAdsorbate`: one rigid conformer.
- `ExplicitEnsemble`: user-supplied list of `Atoms` conformers.
- `ETKDGEnsemble`: RDKit ETKDGv3 conformer generation with RMSD pruning.
- `RotamerEnsemble`: hybridization-aware systematic dihedral enumeration
  (`dihedrals="auto"` detects $sp^3$–$sp^3$, $sp^3$–$sp^2$, and conjugated
  torsions via RDKit), intramolecular clash filtering, energy pruning
  (`prune_by_energy`), and symmetry-aware deduplication (`deduplicate_rigids`).

## Adaptive Anchor Distance Bounds

When `d_min=None` (default), `adaptive_bounds` / `adaptive_contact` computes
the hard-sphere contact distance between the site core atoms and the adsorbate
from KIM Lennard-Jones $\sigma$ radii so candidates never start buried inside
the repulsive wall, while remaining bounded above by `d_max`.
