#!/usr/bin/env python
"""Run and validate realistic multi-step benchmark configurations.

This is a convenience wrapper. It is intentionally separate from pytest because
these runs can be expensive on a laptop.

Examples
--------
python scripts/run_realistic_validation.py --subset-only
python scripts/run_realistic_validation.py --both
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_cmd(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--subset-only", action="store_true")
    group.add_argument("--svgp-only", action="store_true")
    group.add_argument("--both", action="store_true")
    parser.add_argument("--skip-figure-check", action="store_true")
    args = parser.parse_args()

    if not (args.subset_only or args.svgp_only or args.both):
        args.subset_only = True

    checks_extra = ["--no-figure-check"] if args.skip_figure_check else []

    if args.subset_only or args.both:
        run_cmd([sys.executable, "scripts/run_quartic_density.py", "--config", "configs/realistic_subset_test.yaml"])
        run_cmd([sys.executable, "scripts/check_realistic_run.py", "--root", "results_realistic_subset", *checks_extra])

    if args.svgp_only or args.both:
        run_cmd([sys.executable, "scripts/run_quartic_density.py", "--config", "configs/realistic_svgp_test.yaml"])
        run_cmd([sys.executable, "scripts/check_realistic_run.py", "--root", "results_realistic_svgp", *checks_extra])

    if args.both:
        run_cmd([
            sys.executable,
            "scripts/compare_realistic_runs.py",
            "--root",
            "results_realistic_subset",
            "--root",
            "results_realistic_svgp",
        ])


if __name__ == "__main__":
    main()
