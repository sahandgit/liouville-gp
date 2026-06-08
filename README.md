# Quartic Density Pipeline

A modular research pipeline for **scalar phase-space density evolution** in a one-dimensional quartic/double-well model using Gaussian-process surrogate models.

The model Hamiltonian is

```text
H(R, P) = P^2/(2M) + R^4/4 - lambda R^2/2.
```

The code propagates particles under the bare Hamiltonian

```text
H0(R, P) = P^2/(2M) + R^4/4
```

and evolves the density correction associated with the perturbation

```text
H1(R) = -lambda R^2/2.
```

This is a **scalar Liouville-density / QCLE-inspired benchmark pipeline**. It is not a full mapping-basis QCLE package: there are no electronic mapping variables, no density matrix, and no subsystem-bath operator structure in this repository.

---

## Main features

- Modular package structure suitable for GitHub and extension.
- Two GP backends with a shared interface:
  - `sparse_variational_gp`, a sparse variational approximate GP using inducing points and a variational ELBO.
  - `subset_exact_gp`, an exact GP trained on a selected subset only.
- Deterministic seeding through `SimulationConfig.seed`.
- CLI and YAML configuration.
- Organized output directories with arrays, diagnostics, logs, figures, and a final Markdown report.
- Optional normalization, energy, and squared-L2 projection.
- Production plotting saves files and never calls `plt.show()`.
- Fast test suite and a smoke configuration.
- Realistic multi-step validation configurations for subset exact GP and sparse variational GP.
- Validation scripts that check diagnostics, saved arrays, figures, and conservation sanity over many timesteps.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/sahandgit/quartic-density-pipeline.git
cd quartic-density-pipeline

# Recommended editable install
python -m pip install -e .[dev]
```

Alternative minimal install:

```bash
python -m pip install -r requirements.txt
```

---

## Quick start

Run a tiny smoke test first:

```bash
python scripts/run_quartic_density.py --config configs/smoke.yaml
```

Run a realistic multi-step validation with the subset exact GP backend:

```bash
python scripts/run_quartic_density.py --config configs/realistic_subset_test.yaml
python scripts/check_realistic_run.py --root results_realistic_subset
```

Run the sparse variational GP validation:

```bash
python scripts/run_quartic_density.py --config configs/realistic_svgp_test.yaml
python scripts/check_realistic_run.py --root results_realistic_svgp
```

Run the default configuration:

```bash
python scripts/run_quartic_density.py --config configs/default.yaml
```

Override fields from the command line:

```bash
python scripts/run_quartic_density.py \
  --config configs/default.yaml \
  --gp_backend subset_exact_gp \
  --subset_size 600 \
  --subset_strategy kmeans \
  --nsteps 60 \
  --plot_stride 10
```

After editable installation, the console entry point is also available:

```bash
quartic-density --config configs/smoke.yaml
```

---

## Output layout

Each run creates a timestamped folder:

```text
results/
  run_YYYYMMDD_HHMMSS/
    config.yaml
    config.json
    diagnostics.csv
    logs/
      dynamics.log
    arrays/
      step_0001.npz
      step_0002.npz
    figures/
      density_panels/
      diagnostics/
      phase_space/
      gp/
    summary/
      final_report.md
```

The arrays and diagnostics are the primary scientific output. Figures are saved for inspection and publication preparation.

---

## Repository structure

```text
quartic_density_pipeline/
  config.py          SimulationConfig dataclass and YAML/JSON I/O
  potentials.py      Quartic and double-well potential/force/Hamiltonian functions
  dynamics.py        Velocity-Verlet propagation and Jacobians
  densities.py       Initial density, reference density, free density, gradients
  sampling.py        Initial sampling, ESS diagnostics, KMeans, subset selection, MCMC
  gp_models.py       GPyTorch model classes
  gp_training.py     GPBackend, SVGPBackend, SubsetExactGPBackend, factory
  constraints.py     Lagrange projection for normalization, energy, and squared L2
  diagnostics.py     Per-step diagnostics and CSV logging
  visualization.py   Saved density, residual, uncertainty, and time-series plots
  io_utils.py        Output folders, config saving, arrays, final report
  pipeline.py        Main simulation loop
  cli.py             Command-line interface
scripts/
  run_quartic_density.py
  check_realistic_run.py
  compare_realistic_runs.py
  run_realistic_validation.py
configs/
  default.yaml
  smoke.yaml
  realistic_subset_test.yaml
  realistic_svgp_test.yaml
  publication_stress.yaml
tests/
  test_dynamics.py
  test_density.py
  test_constraints.py
  test_gp_shapes.py
```

---

## Gaussian-process modes

### `sparse_variational_gp`

This backend uses GPyTorch `ApproximateGP`, inducing points, a Cholesky variational distribution, and a variational ELBO.

It is **not an exact GP**. It is an approximate sparse variational GP. It is useful when the particle set is too large for full exact GP inference.

Important configuration fields:

```yaml
gp_backend: sparse_variational_gp
n_inducing: 40
propagate_inducing: true
train_epochs_fixed: 2000
train_epochs_all: 10000
warm_start: true
```

### `subset_exact_gp`

This backend selects a subset of the available data and trains a standard exact GP on that subset.

It is exact **only with respect to the selected subset**. It is not equivalent to a full-data exact GP unless the subset is the full dataset.

Subset strategies:

```yaml
subset_strategy: random          # uniform sample
subset_strategy: kmeans          # spatial coverage
subset_strategy: density_weighted # high-density emphasis
subset_strategy: high_residual   # high-signal emphasis
subset_strategy: hybrid          # coverage + high signal
```

---

## Constraint convention

The projection routines enforce:

```text
mean(rho / q) = 1
mean(H rho / q) = E_target
mean(rho^2 / q) = L2_target
```

Therefore `L2_target` is the **squared L2 integral estimator**, not its square root.

By default, projection and prediction clipping are disabled:

```yaml
clip_projected_density: false
clip_negative_predictions: false
```

This makes diagnostics honest. Clipping can be enabled for strictly positive classical-density experiments, but it changes conservation residuals and should be reported.

---

## Realistic multi-step validation

The smoke configuration only proves that the package can execute one tiny run.
It does **not** establish that the time loop, repeated GP fitting, density
updates, saved arrays, and diagnostics remain stable. For scientific validation,
run the realistic configurations.

### 1. Subset exact GP validation

```bash
python scripts/run_quartic_density.py --config configs/realistic_subset_test.yaml
python scripts/check_realistic_run.py --root results_realistic_subset
```

This run uses 25 timesteps, 1500 particles, saved arrays at every step, and
density/GP/phase-space figures every 5 steps. It is the recommended first
realistic test because the subset exact GP is easier to debug than the sparse
variational GP.

### 2. Sparse variational GP validation

```bash
python scripts/run_quartic_density.py --config configs/realistic_svgp_test.yaml
python scripts/check_realistic_run.py --root results_realistic_svgp
```

This run exercises inducing points, approximate variational GP fitting, repeated
uncertainty prediction, and the same conservation diagnostics. It is expected to
be approximate. The goal is stability and meaningful diagnostics, not exact
agreement at every point.

### 3. Compare backends

```bash
python scripts/compare_realistic_runs.py \
  --root results_realistic_subset \
  --root results_realistic_svgp
```

The script writes `realistic_backend_comparison.csv` with final normalization,
energy, L2, GP error metrics, effective sample ratio, and backend metadata.

### 4. Convenience wrapper

```bash
python scripts/run_realistic_validation.py --subset-only
python scripts/run_realistic_validation.py --both
```

The wrapper runs the requested realistic pipeline and then validates the latest
run directory.

### 5. Publication stress test

Only after both realistic validations pass, run:

```bash
python scripts/run_quartic_density.py --config configs/publication_stress.yaml
python scripts/check_realistic_run.py --root results_publication_stress
```

This heavier run is intended for convergence/stability evidence. It should be
compared against changes in `dt`, `n_particles`, `n_inducing`, `subset_size`,
constraints on/off, and filter on/off.

### What the validator checks

`check_realistic_run.py` verifies that:

- `diagnostics.csv` contains the initial row plus all propagated timesteps.
- all required diagnostic columns are present and finite after the initial row.
- saved `.npz` arrays exist at the configured stride.
- `R`, `P`, `weights`, `rho_true`, `rho_pred`, and delta-fit arrays are finite.
- weights are strictly positive.
- density, GP, phase-space, and diagnostic figures are generated at the expected stride.
- final normalization drift, GP R², and effective sample ratio pass configurable sanity thresholds.

The thresholds are not universal physical laws. They are conservative guards
against catastrophic numerical failure in the packaged validation configurations.

---

## Tests

```bash
python -m pytest tests/
```

The exact number of tests can change as validation checks are added. In this packaged version, the expected result is all tests passing.

Run the smoke simulation:

```bash
python scripts/run_quartic_density.py --config configs/smoke.yaml
```

---

## GitHub upload checklist

Before pushing:

```bash
python -m pip install -e .[dev]
python -m pytest tests/
python scripts/run_quartic_density.py --config configs/smoke.yaml
python scripts/run_quartic_density.py --config configs/realistic_subset_test.yaml
python scripts/check_realistic_run.py --root results_realistic_subset
```

Then:

```bash
git init
git add .
git commit -m "Initial publication-ready quartic density pipeline"
git branch -M main
git remote add origin https://github.com/sahandgit/quartic-density-pipeline.git
git push -u origin main
```

---

## License

MIT License. See `LICENSE`.

---

## Citation

See `CITATION.cff`. Update the repository URL and related manuscript/thesis citation once the GitHub repository is created.
