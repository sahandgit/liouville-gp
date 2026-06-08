"""
test_constraints.py
-------------------
Tests for constraints.py and a smoke test for visualization.py.
"""

import os
import tempfile

import numpy as np
import pytest
import torch

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quartic_density_pipeline.constraints import project_delta, project_density


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _make_test_data(n=300, seed=42):
    rng = np.random.default_rng(seed)
    R = rng.normal(-1.0, 0.5, n)
    P = rng.normal(0.5, 1.0, n)

    from scipy.stats import norm
    weights = norm.pdf(R, -1.0, 0.5) * norm.pdf(P, 0.5, 1.0)
    from quartic_density_pipeline.densities import rho_initial_np
    rho = rho_initial_np(R, P, sigma_R=0.5, sigma_P=1.0, R0=-1.0, P0=0.5)
    rho0 = rho.copy()

    V = 0.25 * R ** 4 - 0.5 * 1.0 * R ** 2
    H_vals = P ** 2 / (2.0 * 1.0) + V

    norm_w = float(np.mean(rho / weights))
    E_target = float(np.mean(H_vals * rho / weights) / norm_w)
    # The projection routines enforce the squared L2 integral estimator.
    L2_target = float(np.mean(rho ** 2 / weights) / norm_w)

    return R, P, rho, rho0, weights, H_vals, E_target, L2_target


# -----------------------------------------------------------------------
# project_density
# -----------------------------------------------------------------------

class TestProjectDensity:
    @pytest.fixture
    def data(self):
        return _make_test_data()

    def test_output_is_finite(self, data):
        R, P, rho, _, weights, H_vals, E_target, L2_target = data
        rho_projected, lambdas, diag = project_density(
            rho_un=rho * 1.1,
            weights=weights, H_vals=H_vals,
            E_target=E_target, L2_target=L2_target,
        )
        assert np.all(np.isfinite(rho_projected)), "project_density returned non-finite values."

    def test_same_length_as_input(self, data):
        R, P, rho, _, weights, H_vals, E_target, L2_target = data
        rho_projected, _, _ = project_density(
            rho_un=rho, weights=weights, H_vals=H_vals,
            E_target=E_target, L2_target=L2_target,
        )
        assert len(rho_projected) == len(rho)

    def test_normalisation_improves(self, data):
        """After projection the normalisation should move closer to 1."""
        R, P, rho, _, weights, H_vals, E_target, L2_target = data
        rho_un = rho * 2.0   # strongly perturbed norm
        norm_before = float(np.mean(rho_un / weights))
        rho_proj, lambdas, diag = project_density(
            rho_un=rho_un, weights=weights, H_vals=H_vals,
            E_target=E_target, L2_target=L2_target,
        )
        norm_after = float(np.mean(rho_proj / weights))
        # After projection the norm error should be smaller than before
        assert abs(norm_after - 1.0) < abs(norm_before - 1.0), (
            f"Projection did not improve normalisation: "
            f"before={norm_before:.3f}, after={norm_after:.3f}"
        )

    def test_lambdas_returned(self, data):
        R, P, rho, _, weights, H_vals, E_target, L2_target = data
        _, lambdas, _ = project_density(
            rho_un=rho, weights=weights, H_vals=H_vals,
            E_target=E_target, L2_target=L2_target,
        )
        assert len(lambdas) == 3

    def test_diag_dict_returned(self, data):
        R, P, rho, _, weights, H_vals, E_target, L2_target = data
        _, _, diag = project_density(
            rho_un=rho, weights=weights, H_vals=H_vals,
            E_target=E_target, L2_target=L2_target,
        )
        assert isinstance(diag, dict)
        assert len(diag) > 0


# -----------------------------------------------------------------------
# project_delta
# -----------------------------------------------------------------------

class TestProjectDelta:
    @pytest.fixture
    def data(self):
        return _make_test_data()

    def test_output_is_finite(self, data):
        _, _, rho, rho0, weights, H_vals, E_target, L2_target = data
        delta = rho - rho0
        delta_projected, lambdas, diag = project_delta(
            delta_rho_un=delta, rho0=rho0,
            weights=weights, H_vals=H_vals,
            E_target=E_target, L2_target=L2_target,
        )
        assert np.all(np.isfinite(delta_projected))

    def test_same_length(self, data):
        _, _, rho, rho0, weights, H_vals, E_target, L2_target = data
        delta = rho - rho0
        delta_proj, _, _ = project_delta(
            delta_rho_un=delta, rho0=rho0,
            weights=weights, H_vals=H_vals,
            E_target=E_target, L2_target=L2_target,
        )
        assert len(delta_proj) == len(delta)

    def test_zero_delta_survives(self, data):
        _, _, rho, rho0, weights, H_vals, E_target, L2_target = data
        delta_proj, _, _ = project_delta(
            delta_rho_un=np.zeros_like(rho0), rho0=rho0,
            weights=weights, H_vals=H_vals,
            E_target=E_target, L2_target=L2_target,
        )
        assert np.all(np.isfinite(delta_proj))

    def test_lambdas_have_three_elements(self, data):
        _, _, rho, rho0, weights, H_vals, E_target, L2_target = data
        _, lambdas, _ = project_delta(
            delta_rho_un=rho - rho0, rho0=rho0,
            weights=weights, H_vals=H_vals,
            E_target=E_target, L2_target=L2_target,
        )
        assert len(lambdas) == 3


# -----------------------------------------------------------------------
# Visualization smoke tests (match actual signatures)
# -----------------------------------------------------------------------

class TestVisualizationNoShow:
    @pytest.fixture
    def sample_data(self):
        rng = np.random.default_rng(1)
        n = 80
        R = rng.normal(-1.0, 0.5, n)
        P = rng.normal(0.5, 1.0, n)
        rho_vals = np.abs(rng.standard_normal(n)) + 0.01
        y_train = np.abs(rng.standard_normal(n)) + 0.01
        y_pred  = y_train + 0.01 * rng.standard_normal(n)
        X_train = np.column_stack([R, P])
        return R, P, rho_vals, y_train, y_pred, X_train

    def test_plot_phase_space_saves_file(self, sample_data):
        import matplotlib
        matplotlib.use("Agg")
        from quartic_density_pipeline.visualization import plot_phase_space

        R, P, rho_vals, *_ = sample_data
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "phase.png")
            plot_phase_space(R=R, P=P, rho_vals=rho_vals, step=0, t=0.0,
                              save_path=path, dpi=72)
            assert os.path.exists(path), "plot_phase_space did not create the file."
            assert os.path.getsize(path) > 0

    def test_plot_gp_residuals_saves_file(self, sample_data):
        import matplotlib
        matplotlib.use("Agg")
        from quartic_density_pipeline.visualization import plot_gp_residuals

        R, P, _, y_train, y_pred, X_train = sample_data
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "residuals.png")
            plot_gp_residuals(X_train=X_train, y_train=y_train, y_pred=y_pred,
                               step=0, t=0.0, save_path=path, dpi=72)
            assert os.path.exists(path)

    def test_no_plt_show_in_visualization(self, sample_data):
        """Confirm plt.show is not called."""
        import unittest.mock as mock
        import matplotlib.pyplot as plt

        call_count = {"n": 0}

        def patched_show(*args, **kwargs):
            call_count["n"] += 1

        R, P, rho_vals, *_ = sample_data
        with mock.patch.object(plt, "show", wraps=patched_show):
            from quartic_density_pipeline import visualization
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "test.png")
                visualization.plot_phase_space(
                    R=R, P=P, rho_vals=rho_vals, step=0, t=0.0,
                    save_path=path, dpi=72
                )

        assert call_count["n"] == 0, (
            f"plt.show() was called {call_count['n']} time(s) — must never be called."
        )
