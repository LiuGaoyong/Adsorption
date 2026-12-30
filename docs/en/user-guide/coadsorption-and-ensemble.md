# Co-Adsorption, Ensembles & GCMC

At realistic catalytic coverages, lateral adsorbate–adsorbate interactions and
co-adsorbed spectator species break surface symmetry, alter site preferences,
and populate multiple thermally competing basins. `adsorption 0.4.1` provides
three tightly coupled tools to address finite-coverage surfaces.

## Sequential Multi-Adsorbate / Co-Adsorption (`SequentialAdsorptionRunner`)

`SequentialAdsorptionRunner` builds homogeneous high-coverage overlayers
(e.g., `[CO, CO, CO]`) or heterogeneous co-adsorption complexes (e.g.,
`[HCOOH, H2O]`) stage by stage via beam-pruned search:

1. **Symmetry-broken vacant site discovery**: on every retained parent from
   stage $k - 1$, `GraphAtomsSites(exclude_adsorbate_atoms=True,
   respect_tags=True, reduce_method="bliss")` discovers all exposed substrate
   sites that remain distinct in the presence of existing adsorbates.
2. **Three-role candidate generation**: places species $k$ while explicitly
   tracking `n_clean_substrate` and `adsorbate_groups` so identical species
   remain exchange-symmetric during deduplication.
3. **Zero-`Atoms` screening & relaxation**: applies `GeometryFilter`, optional
   `AdsorbateStrainFilter`, deduplication, and relaxation with any ASE/MLIP
   calculator.
4. **Two-level motif + basin pruning**: clusters relaxed structures via
   `classify_motifs_and_basins(distinguish_inter_adsorbate_hbond=True)`,
   retains the top `beam_width` parents within `energy_window`, and evaluates
   stage-wise Boltzmann thermodynamics.

```python
from ase.build import fcc111, molecule
from ase.calculators.emt import EMT

from adsorption.coadsorption import SequentialAdsorptionRunner
from adsorption.generate import Sampling
from adsorption.relax.relax import RelaxSettings

slab = fcc111("Cu", size=(3, 3, 3), vacuum=10.0, orthogonal=True)
runner = SequentialAdsorptionRunner(
    slab,
    sampling=Sampling.from_ladder("L1"),
    calculator=EMT(),
    beam_width=4,
    energy_window=0.5,
    temperature=500.0,
    relax_settings=RelaxSettings(fmax=0.05, max_steps=80, fix_substrate=True),
)
result = runner.run([molecule("CO"), molecule("CO")])
print(result.final_stage.n_unique_basins, result.final_stage.ensemble.f_conf)
```

## Boltzmann Conformational Ensemble Thermodynamics

Instead of relying solely on the 0 K global minimum $E_0$,
`adsorption.analysis.ensemble` (`boltzmann_ensemble` and
`ensemble_from_structures`) computes finite-temperature partition statistics
over all discovered basins $\{E_i\}$ with orbit/symmetry multiplicities
$\{g_i\}$:

$$
F_{\mathrm{conf}}(T) = E_0 - k_B T \ln \left( \sum_{i} g_i \exp\!\left( -\frac{E_i - E_0}{k_B T} \right) \right)
$$

$$
p_i = \frac{g_i e^{-(E_i - E_0)/(k_B T)}}{\sum_j g_j e^{-(E_j - E_0)/(k_B T)}}, \qquad
S_{\mathrm{conf}}(T) = \frac{\langle E \rangle - F_{\mathrm{conf}}(T)}{T}, \qquad
n_{\mathrm{eff}}(T) = \exp\!\left(\frac{S_{\mathrm{conf}}(T)}{k_B}\right)
$$

`BoltzmannEnsembleResult` reports **both** multiplicity-weighted values
(`f_conf`, `s_conf`, `n_eff` — the effective microstate count including basin
orbit multiplicities `g_i`), the basin-level Shannon effective count
(`n_eff_basins` $= \exp(-\sum_i p_i \ln p_i)$), and degeneracy-removed lower
bounds (`g_i = 1`: `f_conf_unique`, `s_conf_unique`, `n_eff_unique`), making it
straightforward to quantify how conformational entropy shifts adsorption free
energies as coverage and temperature rise.

## Site-Aware GCMC Bridge (`AdsorptionPoseProposal`)

`adsorption.mc_bridge.AdsorptionPoseProposal` connects clean-substrate site
centers (from any non-symmetry-reduced site source, `unique=False`) with
`arrayff.mc.MoleculeInsertDeleteMove`:

- **Insertion (`proposal_sampler`)**: samples molecular center-of-mass
  positions from a periodic isotropic Gaussian mixture ($\sigma_{\mathrm{pos}}$,
  truncated cleanly to `z_bounds` when specified) centered on vacant
  clean-substrate sites, mixed with a uniform exchange-box floor
  (`uniform_weight`, defaulting to `0.05`) and Haar-uniform molecular
  orientations on $SO(3)$. If every site is sterically blocked, proposals fall
  back seamlessly to the uniform component.
- **Deletion (`reverse_log_q`)**: evaluates the exact matching log-density
  $\log q(\mathbf{R})$ (with MST periodic unwrapping and upper-tail
  truncated-normal precision) so Metropolis–Hastings detailed balance holds
  rigorously during grand-canonical Monte Carlo coverage equilibration.
