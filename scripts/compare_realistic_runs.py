#!/usr/bin/env python
"""Compare final diagnostics from two or more realistic runs.

Examples
--------
python scripts/compare_realistic_runs.py \
  --run results_realistic_subset/run_YYYYMMDD_HHMMSS \
  --run results_realistic_svgp/run_YYYYMMDD_HHMMSS

python scripts/compare_realistic_runs.py --root results_realistic_subset --root results_realistic_svgp
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def latest_run(root: Path) -> Path:
    runs = sorted(p for p in root.glob("run_*") if p.is_dir())
    if not runs:
        raise FileNotFoundError(f"No run_* directories found in {root}")
    return runs[-1]


def load_final_row(run_dir: Path) -> dict[str, Any]:
    cfg = json.loads((run_dir / "config.json").read_text())
    diag = run_dir / "diagnostics.csv"
    with diag.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise RuntimeError(f"No diagnostics rows in {diag}")
    final = {k: float(v) for k, v in rows[-1].items()}
    final.update(
        {
            "backend": cfg.get("gp_backend"),
            "run_dir": str(run_dir),
            "nsteps": cfg.get("nsteps"),
            "n_particles": cfg.get("n_particles"),
            "dt": cfg.get("dt"),
            "subset_size": cfg.get("subset_size"),
            "n_inducing": cfg.get("n_inducing"),
        }
    )
    return final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", default=[], help="Specific run_* directory.")
    parser.add_argument("--root", action="append", default=[], help="Root folder; latest run_* is used.")
    parser.add_argument("--out", default="realistic_backend_comparison.csv")
    args = parser.parse_args()

    run_dirs = [Path(p) for p in args.run]
    run_dirs.extend(latest_run(Path(root)) for root in args.root)
    if not run_dirs:
        raise SystemExit("Provide at least one --run or --root.")

    rows = [load_final_row(p) for p in run_dirs]
    fields = [
        "backend",
        "dt",
        "nsteps",
        "n_particles",
        "subset_size",
        "n_inducing",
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
        "training_time_s",
        "run_dir",
    ]

    print("\n" + "  ".join(f"{f:>18s}" for f in fields[:20]))
    for row in rows:
        print("  ".join(f"{str(row.get(f, '')):>18s}" for f in fields[:20]))

    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({f: row.get(f, "") for f in fields})

    print(f"\nSaved comparison table: {args.out}")


if __name__ == "__main__":
    main()
