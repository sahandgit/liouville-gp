# Realistic Multi-Step Validation Protocol

This document defines the validation workflow that should be used before using
this repository for thesis figures, manuscript figures, or a public GitHub
release. A one-step smoke test is not enough. It only proves that the code does
not immediately crash.

## Validation levels

### Level 0. Unit tests

```bash
python -m pytest tests/
```

This checks module-level behavior only.

### Level 1. Smoke run

```bash
python scripts/run_quartic_density.py --config configs/smoke.yaml
```

This is a one-step execution check. It is not a scientific test.

### Level 2. Realistic subset exact GP run

```bash
python scripts/run_quartic_density.py --config configs/realistic_subset_test.yaml
python scripts/check_realistic_run.py --root results_realistic_subset
```

This run performs 25 timesteps with saved arrays at every step and figures every
5 steps. It exercises the full pipeline with the subset exact GP backend.

### Level 3. Realistic sparse variational GP run

```bash
python scripts/run_quartic_density.py --config configs/realistic_svgp_test.yaml
python scripts/check_realistic_run.py --root results_realistic_svgp
```

This run performs 25 timesteps with the sparse variational approximate GP
backend. It exercises inducing points, repeated variational GP fits, prediction
uncertainty, and diagnostic plotting.

### Level 4. Backend comparison

```bash
python scripts/compare_realistic_runs.py \
  --root results_realistic_subset \
  --root results_realistic_svgp
```

This writes `realistic_backend_comparison.csv`.

### Level 5. Publication stress run

```bash
python scripts/run_quartic_density.py --config configs/publication_stress.yaml
python scripts/check_realistic_run.py --root results_publication_stress
```

This run is intentionally heavier. Use it only after the smaller realistic tests
pass.

## What is checked

The validator checks that:

- diagnostics contain one row at t=0 plus one row per propagated step;
- required diagnostic columns exist and are finite after the initial row;
- saved `.npz` arrays exist at the configured stride;
- `R`, `P`, `weights`, `rho_true`, `rho_pred`, and delta-fit arrays are finite;
- weights are strictly positive;
- density, phase-space, GP, and diagnostic figures are generated when requested;
- the final normalization drift, GP R2, and effective sample ratio do not show
  catastrophic failure.

The validator thresholds are sanity checks, not proof of mathematical
convergence. For publication, vary `dt`, `n_particles`, `subset_size`,
`n_inducing`, constraints on/off, and filter on/off.
