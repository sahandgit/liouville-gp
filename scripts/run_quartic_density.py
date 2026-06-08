#!/usr/bin/env python
"""
run_quartic_density.py
----------------------
Entry-point script for the quartic-density pipeline.

Examples
--------
# Run with all defaults:
    python scripts/run_quartic_density.py

# Load a YAML config file:
    python scripts/run_quartic_density.py --config configs/default.yaml

# Load a config and override specific parameters:
    python scripts/run_quartic_density.py \\
        --config configs/default.yaml \\
        --gp_backend subset_exact_gp \\
        --subset_size 800 \\
        --subset_strategy kmeans \\
        --nsteps 60 \\
        --plot_stride 10

# Quick smoke test (very cheap):
    python scripts/run_quartic_density.py \\
        --nsteps 3 \\
        --n_particles 200 \\
        --train_epochs_fixed 50 \\
        --train_epochs_all 100 \\
        --plot_stride 1

# Subset exact GP mode:
    python scripts/run_quartic_density.py \\
        --config configs/default.yaml \\
        --gp_backend subset_exact_gp \\
        --subset_size 600 \\
        --subset_strategy density_weighted

For a full list of options, run:
    python scripts/run_quartic_density.py --help
"""

import os
import sys

# Allow running as a plain script from the repo root without installation
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from quartic_density_pipeline.cli import main

if __name__ == "__main__":
    main()
