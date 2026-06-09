# LiouvilleGP

**LiouvilleGP** is a modular scientific Python pipeline for studying **Gaussian-process surrogate representations of Liouville phase-space density dynamics**. The current implementation uses a one-dimensional quartic/double-well Hamiltonian as a controlled benchmark for density evolution, density-correction learning, uncertainty-aware Gaussian-process regression, conservation diagnostics, and reproducible multi-step validation.

The initial research pipeline was produced by **Jeremy Schofield** and was subsequently completed jointly with **Sahand Nikzat** in the **Chemical Physics Theory Group, University of Toronto**.

LiouvilleGP is intended as a research-code foundation for surrogate modeling of phase-space density dynamics, with possible extensions toward quantum-classical Liouville dynamics, mapping-basis density evolution, and Gaussian-process-assisted scientific simulation.

---

## Scientific scope

The benchmark Hamiltonian is

```text
H(R, P) = P^2/(2M) + R^4/4 - lambda R^2/2.
```

The code propagates particle samples under the bare Hamiltonian

```text
H0(R, P) = P^2/(2M) + R^4/4
```

and models the density correction associated with the perturbation

```text
H1(R) = -lambda R^2/2.
```

In this form, the repository implements a **scalar Liouville-density benchmark** with a QCLE-inspired density-correction structure. It is **not** a full mapping-basis QCLE package. The present version does not contain electronic mapping variables, subsystem density matrices, nonadiabatic coupling matrices, or subsystem-bath operator algebra. Those structures are natural future extensions but are not part of this packaged benchmark.

The scientific purpose of the code is to test whether Gaussian-process surrogate models can represent time-dependent phase-space density corrections while monitoring conservation laws, numerical stability, predictive uncertainty, residual error, and sampling quality over repeated time steps.

---

## Main features

* Modular package structure suitable for research development and GitHub distribution.
* Configuration-driven simulations using YAML files and a command-line interface.
* Hamiltonian particle propagation using velocity-Verlet dynamics.
* Reference density evaluation by backward characteristic propagation.
* Density-correction modeling for Liouville-type phase-space dynamics.
* Two Gaussian-process backends with a shared interface:

  * `sparse_variational_gp`, an inducing-point sparse variational approximate GP using GPyTorch.
  * `subset_exact_gp`, an exact GP trained on a selected subset of the available data.
* Deterministic seeding through `SimulationConfig.seed`.
* Optional projection onto normalization, energy, and squared-L2 constraints.
* Organized output directories containing arrays, diagnostics, logs, figures, and final reports.
* Production plotting that saves figures without calling `plt.show()`.
* Realistic multi-step validation configurations for both GP backends.
* Validation scripts for diagnostics, saved arrays, figures, conservation sanity, and backend comparison.
* Test suite for dynamics, densities, constraints, GP interfaces, configuration files, and realistic validation infrastructure.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/sahandgit/liouville-gp.git
cd liouville-gp
```

Recommended editable installation:

```bash
python -m pip install -e ".[dev]"
```

Alternative minimal installation:

```bash
python -m pip install -r requirements.txt
```

Run the test suite:

```bash
python -m pytest tests/
```

---

## Quick start

Run a small smoke test first:

```bash
python scripts/run_liouville_gp.py --config configs/smoke.yaml
```

After editable installation, the console entry point can also be used:

```bash
liouville-gp --config configs/smoke.yaml
```

The smoke test only verifies that the package executes end-to-end. It is not a realistic scientific validation.

---

## Realistic multi-step validation

The package includes realistic validation configurations because a one-step smoke test is insufficient for density-surrogate dynamics. The multi-step tests are designed to expose repeated GP-fitting errors, density drift, conservation failure, sample-quality collapse, and plotting/output problems.

### 1. Subset exact GP validation

```bash
python scripts/run_liouville_gp.py --config configs/realistic_subset_test.yaml
python scripts/check_realistic_run.py --root results_realistic_subset
```

This run uses multiple timesteps, repeated GP fitting, saved arrays at the configured stride, and density/GP/phase-space figures. It is the recommended first realistic test because the subset exact GP backend is easier to debug than the sparse variational backend.

### 2. Sparse variational GP validation

```bash
python scripts/run_liouville_gp.py --config configs/realistic_svgp_test.yaml
python scripts/check_realistic_run.py --root results_realistic_svgp
```

This run exercises inducing points, sparse variational inference, uncertainty prediction, and the same conservation diagnostics. The sparse variational GP is approximate, so the purpose is not pointwise exactness but stable and diagnostically meaningful density-surrogate evolution.

### 3. Compare GP backends

```bash
python scripts/compare_realistic_runs.py \
  --root results_realistic_subset \
  --root results_realistic_svgp
```

The comparison script reports final normalization, energy, squared-L2 diagnostics, GP error metrics, effective sample ratio, and backend metadata.

### 4. Convenience wrapper

```bash
python scripts/run_realistic_validation.py --subset-only
python scripts/run_realistic_validation.py --both
```

The wrapper runs the selected realistic validation workflow and checks the latest run directory.

### 5. Publication-style stress test

After both realistic validations pass, run the heavier stress configuration:

```bash
python scripts/run_liouville_gp.py --config configs/publication_stress.yaml
python scripts/check_realistic_run.py --root results_publication_stress
```

This run is intended for convergence and stability studies. It should be compared against changes in time step, particle number, subset size, number of inducing points, filtering, and constraint projection.

---

## Output layout

Each simulation creates a timestamped run directory:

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

The arrays and diagnostics are the primary scientific output. Figures are saved for inspection, debugging, and publication preparation.

---

## Repository structure

```text
liouville_gp/
  config.py          SimulationConfig dataclass and YAML/JSON I/O
  potentials.py      Quartic and double-well potential, force, and Hamiltonian functions
  dynamics.py        Velocity-Verlet propagation and Jacobians
  densities.py       Initial density, reference density, free density, and gradients
  sampling.py        Initial sampling, ESS diagnostics, KMeans, subset selection, and MCMC
  gp_models.py       GPyTorch model classes
  gp_training.py     GPBackend, SVGPBackend, SubsetExactGPBackend, and factory
  constraints.py     Lagrange projection for normalization, energy, and squared L2
  diagnostics.py     Per-step diagnostics and CSV logging
  visualization.py   Saved density, residual, uncertainty, and time-series plots
  io_utils.py        Output folders, config saving, arrays, and final report
  pipeline.py        Main simulation loop
  cli.py             Command-line interface

scripts/
  run_liouville_gp.py
  check_realistic_run.py
  compare_realistic_runs.py
  run_realistic_validation.py

configs/
  default.yaml
  smoke.yaml
  realistic_subset_test.yaml
  realistic_svgp_test.yaml
  publication_stress.yaml

docs/
  REALISTIC_TESTING.md

tests/
  test_dynamics.py
  test_density.py
  test_constraints.py
  test_gp_shapes.py
  test_realistic_configs.py
```

---

## Gaussian-process backends

### `sparse_variational_gp`

This backend uses GPyTorch `ApproximateGP`, inducing points, a Cholesky variational distribution, and a variational evidence lower bound.

It is **not an exact GP**. It is an approximate sparse variational GP. It is useful when the particle set is too large for full exact GP inference.

Example configuration fields:

```yaml
gp_backend: sparse_variational_gp
n_inducing: 60
propagate_inducing: true
train_epochs_fixed: 80
train_epochs_all: 150
warm_start: true
```

### `subset_exact_gp`

This backend selects a subset of the available data and trains a standard exact GP on that subset.

It is exact **only with respect to the selected subset**. It is not equivalent to a full-data exact GP unless the subset is the full dataset.

Available subset strategies include:

```yaml
subset_strategy: random
subset_strategy: kmeans
subset_strategy: density_weighted
subset_strategy: high_residual
subset_strategy: hybrid
```

---

## Constraint convention

The projection routines enforce the estimators

```text
mean(rho / q) = 1
mean(H rho / q) = E_target
mean(rho^2 / q) = L2_target
```

where `q` is the sampling density. Therefore, `L2_target` denotes the **squared L2 integral estimator**, not its square root.

By default, projection and prediction clipping are disabled:

```yaml
clip_projected_density: false
clip_negative_predictions: false
```

This keeps diagnostics transparent. Clipping can be enabled for strictly positive classical-density experiments, but it changes conservation residuals and should be reported.

---

## What the realistic validator checks

`check_realistic_run.py` verifies that:

* `diagnostics.csv` contains the initial row plus all propagated timesteps.
* required diagnostic columns are present and finite after the initial row.
* saved `.npz` arrays exist at the configured stride.
* `R`, `P`, `weights`, `rho_true`, `rho_pred`, and delta-fit arrays are finite.
* weights are strictly positive.
* density, GP, phase-space, and diagnostic figures are generated at the expected stride.
* final normalization drift, GP R², and effective sample ratio pass configurable sanity thresholds.

The thresholds are not universal physical laws. They are conservative guards against catastrophic numerical failure in the packaged validation configurations.

---

## Scientific interpretation

LiouvilleGP is best interpreted as a **density-level surrogate-modeling benchmark**. Its central question is whether Gaussian-process regression can approximate phase-space density corrections over repeated Liouville-type propagation steps while providing uncertainty estimates and transparent diagnostics.

The code should not be interpreted as a replacement for exact Liouville propagation, nor as a complete implementation of the mapping-basis quantum-classical Liouville equation. Instead, it provides a controlled platform for testing GP-based density surrogates before extending the methodology to higher-dimensional, quantum-classical, or mapping-variable systems.

---

## Tests

Run all tests with

```bash
python -m pytest tests/
```

The exact number of tests may change as validation checks are added. In the packaged version, all tests are expected to pass.

---

## Provenance and acknowledgements

The initial research pipeline was produced by **Jeremy Schofield**. The current modular, validated, and GitHub-ready implementation was completed jointly by **Jeremy Schofield** and **Sahand Nikzat** in the **Chemical Physics Theory Group at the University of Toronto**.

---

## License

MIT License. See `LICENSE`.

---

## Citation

See `CITATION.cff`. Update the repository URL and related thesis or manuscript citation after the GitHub repository is created.
:::
