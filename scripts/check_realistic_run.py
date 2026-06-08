#!/usr/bin/env python
"""Validate a realistic multi-step quartic-density run.

This script is intentionally stricter than the smoke test. It checks that a
multi-step run produced complete numerical data, finite arrays, diagnostic CSV
rows, figures at the requested stride, and sane conservation/GP diagnostics.

Usage
-----
python scripts/check_realistic_run.py --root results_realistic_subset
python scripts/check_realistic_run.py --root results_realistic_svgp
python scripts/check_realistic_run.py --run-dir results_realistic_subset/run_YYYYMMDD_HHMMSS
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _latest_run(root: Path) -> Path:
    runs = sorted(p for p in root.glob("run_*") if p.is_dir())
    if not runs:
        raise FileNotFoundError(f"No run_* directories found in {root}")
    return runs[-1]


def _load_config(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "config.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing config.json in {run_dir}")
    return json.loads(path.read_text())


def _load_diagnostics(run_dir: Path) -> list[dict[str, float]]:
    path = run_dir / "diagnostics.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing diagnostics.csv in {run_dir}")

    rows: list[dict[str, float]] = []
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            rows.append({k: float(v) for k, v in raw.items()})
    if not rows:
        raise RuntimeError(f"diagnostics.csv exists but contains no rows: {path}")
    return rows


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _finite_series(rows: list[dict[str, float]], key: str, start_row: int = 0) -> None:
    vals = [r[key] for r in rows[start_row:]]
    bad = [i + start_row for i, v in enumerate(vals) if not math.isfinite(v)]
    _require(not bad, f"Column {key!r} has non-finite values at rows {bad}")


def _abs_drift(value: float, target: float = 1.0) -> float:
    return abs(float(value) - target)


def validate_run(
    run_dir: Path,
    *,
    max_norm_true_drift: float,
    max_norm_pred_drift: float,
    min_eff_sample_ratio: float,
    min_final_r2: float,
    min_mean_r2_after_first: float,
    require_figures: bool,
) -> None:
    cfg = _load_config(run_dir)
    rows = _load_diagnostics(run_dir)

    nsteps = int(cfg["nsteps"])
    save_stride = int(cfg.get("save_array_stride", 1))
    plot_stride = int(cfg.get("plot_stride", 0))
    delta_fit = bool(cfg.get("delta_fit", True))

    print(f"Checking run directory: {run_dir}")
    print(f"Backend: {cfg.get('gp_backend')} | nsteps: {nsteps} | particles: {cfg.get('n_particles')}")

    # Diagnostics should contain the initial row plus all propagated steps.
    expected_diag_rows = nsteps + 1
    _require(
        len(rows) == expected_diag_rows,
        f"Expected {expected_diag_rows} diagnostics rows, found {len(rows)}",
    )

    required_columns = [
        "time",
        "energy_true",
        "energy_pred",
        "norm_true",
        "norm_pred",
        "l2_true",
        "l2_pred",
        "entropy_true",
        "entropy_pred",
        "mse_delta",
        "mae_delta",
        "rmse_gp",
        "mae_gp",
        "r2_gp",
        "neg_frac_pred",
        "training_time_s",
        "n_epochs",
        "n_particles",
        "eff_sample_ratio",
    ]
    for col in required_columns:
        _require(col in rows[0], f"Missing diagnostics column {col!r}")

    # Initial GP metrics can be NaN because no GP has been fitted at t=0.
    for col in required_columns:
        start = 1 if col in {"rmse_gp", "mae_gp", "r2_gp", "training_time_s", "n_epochs"} else 0
        _finite_series(rows, col, start_row=start)

    final = rows[-1]
    mean_r2 = float(np.mean([r["r2_gp"] for r in rows[1:]]))
    min_esr = min(r["eff_sample_ratio"] for r in rows)

    print("\nFinal diagnostics:")
    for key in [
        "time",
        "norm_true",
        "norm_pred",
        "energy_true",
        "energy_pred",
        "l2_true",
        "l2_pred",
        "rmse_gp",
        "mae_gp",
        "r2_gp",
        "mse_delta",
        "mae_delta",
        "neg_frac_pred",
        "eff_sample_ratio",
    ]:
        print(f"  {key:20s} = {final[key]: .8e}")

    _require(
        _abs_drift(final["norm_true"]) <= max_norm_true_drift,
        f"norm_true drift too large: {final['norm_true']} with allowed drift {max_norm_true_drift}",
    )
    _require(
        _abs_drift(final["norm_pred"]) <= max_norm_pred_drift,
        f"norm_pred drift too large: {final['norm_pred']} with allowed drift {max_norm_pred_drift}",
    )
    _require(
        min_esr >= min_eff_sample_ratio,
        f"Effective sample ratio collapsed: min={min_esr}, threshold={min_eff_sample_ratio}",
    )
    _require(
        final["r2_gp"] >= min_final_r2,
        f"Final GP R2 too low: {final['r2_gp']}, threshold={min_final_r2}",
    )
    _require(
        mean_r2 >= min_mean_r2_after_first,
        f"Mean GP R2 over propagated steps too low: {mean_r2}, threshold={min_mean_r2_after_first}",
    )

    # Arrays.
    array_dir = run_dir / "arrays"
    _require(array_dir.exists(), f"Missing arrays directory: {array_dir}")
    array_files = sorted(array_dir.glob("step_*.npz"))
    expected_arrays = len([s for s in range(1, nsteps + 1) if save_stride > 0 and s % save_stride == 0])
    _require(
        len(array_files) == expected_arrays,
        f"Expected {expected_arrays} saved step arrays, found {len(array_files)}",
    )

    base_keys = ["R", "P", "weights", "rho_true", "rho_pred"]
    delta_keys = ["rho0", "dy", "dy_pred"] if delta_fit else []
    expected_keys = base_keys + delta_keys

    for path in array_files:
        with np.load(path) as arr:
            for key in expected_keys:
                _require(key in arr.files, f"{path.name} missing array {key!r}")
                x = arr[key]
                _require(np.all(np.isfinite(x)), f"{path.name}:{key} contains NaN or Inf")
            _require(np.all(arr["weights"] > 0), f"{path.name}: weights contain non-positive values")
            n = len(arr["R"])
            for key in ["P", "weights", "rho_true", "rho_pred"]:
                _require(len(arr[key]) == n, f"{path.name}:{key} has inconsistent length")

    print(f"\nArray files checked: {len(array_files)}")

    if require_figures:
        figs = run_dir / "figures"
        density_figs = sorted((figs / "density_panels").glob("*.png"))
        diag_figs = sorted((figs / "diagnostics").glob("*.png"))
        gp_figs = sorted((figs / "gp").glob("*.png"))
        phase_figs = sorted((figs / "phase_space").glob("*.png"))

        expected_plot_count = len([s for s in range(1, nsteps + 1) if plot_stride > 0 and s % plot_stride == 0])
        _require(
            len(density_figs) >= expected_plot_count,
            f"Expected at least {expected_plot_count} density figures, found {len(density_figs)}",
        )
        _require(len(diag_figs) > 0, "No diagnostic time-series figures were generated")
        if expected_plot_count > 0:
            _require(len(gp_figs) > 0, "No GP diagnostic figures were generated")
            _require(len(phase_figs) >= expected_plot_count, "Missing phase-space figures")
        print(
            f"Figures checked: density={len(density_figs)}, phase={len(phase_figs)}, "
            f"gp={len(gp_figs)}, diagnostics={len(diag_figs)}"
        )

    report = run_dir / "summary" / "final_report.md"
    _require(report.exists(), f"Missing final report: {report}")

    print("\nRealistic multi-step validation PASSED.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None, help="Root output folder containing run_* directories.")
    parser.add_argument("--run-dir", default=None, help="Specific run_* directory to validate.")
    parser.add_argument("--max-norm-true-drift", type=float, default=0.10)
    parser.add_argument("--max-norm-pred-drift", type=float, default=0.35)
    parser.add_argument("--min-eff-sample-ratio", type=float, default=0.15)
    parser.add_argument("--min-final-r2", type=float, default=-0.50)
    parser.add_argument("--min-mean-r2-after-first", type=float, default=-0.50)
    parser.add_argument("--no-figure-check", action="store_true")
    args = parser.parse_args()

    if args.run_dir is None and args.root is None:
        raise SystemExit("Provide either --root or --run-dir.")

    run_dir = Path(args.run_dir) if args.run_dir else _latest_run(Path(args.root))
    validate_run(
        run_dir,
        max_norm_true_drift=args.max_norm_true_drift,
        max_norm_pred_drift=args.max_norm_pred_drift,
        min_eff_sample_ratio=args.min_eff_sample_ratio,
        min_final_r2=args.min_final_r2,
        min_mean_r2_after_first=args.min_mean_r2_after_first,
        require_figures=not args.no_figure_check,
    )


if __name__ == "__main__":
    main()
