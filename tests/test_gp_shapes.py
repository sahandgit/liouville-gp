"""
test_gp_shapes.py
-----------------
Fast shape, type, and basic correctness tests for gp_models.py and
gp_training.py.

These tests use tiny datasets and minimal training so they complete quickly
(< 30 s total) without needing a full simulation run.

Important terminology
---------------------
SVGPBackend       — sparse variational *approximate* GP (NOT exact).
SubsetExactGPBackend — exact GP on a selected subset only (NOT full-data exact).
"""

import tempfile

import numpy as np
import pytest
import torch

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quartic_density_pipeline.config import SimulationConfig
from quartic_density_pipeline.gp_training import (
    GPBackend,
    SVGPBackend,
    SubsetExactGPBackend,
    apply_snr_filter,
    make_gp_backend,
)


# -----------------------------------------------------------------------
# Tiny dataset for fast tests
# -----------------------------------------------------------------------

def _make_data(n=12, seed=0):
    """Return (X_train, y_train, X_eval) for a trivial regression problem."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (n, 2))
    # Target: simple smooth function
    y = np.exp(-0.5 * (X[:, 0] ** 2 + X[:, 1] ** 2))
    X_eval = rng.uniform(-1.5, 1.5, (6, 2))
    return X, y, X_eval


def _cheap_svgp_config(**overrides) -> SimulationConfig:
    defaults = dict(
        gp_backend="sparse_variational_gp",
        n_inducing=4,
        train_epochs_fixed=1,
        train_epochs_all=1,
        patience=1,
        check_every=1,
        print_every=100,
        val_fraction=0.15,
        learning_rate=0.05,
        prediction_batch_size=50,
        warm_start=False,
        device="cpu",
        dtype="float32",
        seed=0,
    )
    defaults.update(overrides)
    return SimulationConfig(**defaults)


def _cheap_subset_config(**overrides) -> SimulationConfig:
    defaults = dict(
        gp_backend="subset_exact_gp",
        subset_size=8,
        subset_strategy="random",
        train_epochs_fixed=1,
        train_epochs_all=1,
        patience=1,
        check_every=1,
        print_every=100,
        val_fraction=0.15,
        learning_rate=0.05,
        prediction_batch_size=50,
        warm_start=False,
        device="cpu",
        dtype="float32",
        seed=0,
    )
    defaults.update(overrides)
    return SimulationConfig(**defaults)


# -----------------------------------------------------------------------
# SVGPBackend
# -----------------------------------------------------------------------

class TestSVGPBackend:
    @pytest.fixture(scope="class")
    def fitted_backend(self):
        cfg = _cheap_svgp_config()
        gp = SVGPBackend(cfg)
        X, y, _ = _make_data()
        # Initialise inducing points from data
        from quartic_density_pipeline.sampling import initialize_inducing_points_kmeans
        Z = initialize_inducing_points_kmeans(X, cfg.n_inducing)
        gp._make_model(Z)
        gp.fit(X, y, warm_start=False)
        return gp, X, y

    def test_fit_returns_metrics(self, fitted_backend):
        gp, X, y = fitted_backend
        metrics = gp.fit(X, y, warm_start=False)
        assert isinstance(metrics, dict)
        for key in ("rmse", "mae", "r2", "training_time_s", "n_epochs"):
            assert key in metrics, f"Missing metric key: {key}"

    def test_predict_shape(self, fitted_backend):
        gp, _, _ = fitted_backend
        _, _, X_eval = _make_data()
        mean, std = gp.predict(X_eval, return_std=True)
        assert mean.shape == (6,), f"mean shape wrong: {mean.shape}"
        assert std is not None and std.shape == (6,)

    def test_predict_no_std(self, fitted_backend):
        gp, _, _ = fitted_backend
        _, _, X_eval = _make_data()
        mean, std = gp.predict(X_eval, return_std=False)
        assert mean.shape == (6,)
        assert std is None

    def test_predict_mean_equals_predict(self, fitted_backend):
        gp, _, _ = fitted_backend
        _, _, X_eval = _make_data()
        mean_a = gp.predict_mean(X_eval)
        mean_b, _ = gp.predict(X_eval, return_std=False)
        np.testing.assert_allclose(mean_a, mean_b, rtol=1e-6)

    def test_gradient_shape(self, fitted_backend):
        gp, X, _ = fitted_backend
        X_t = torch.tensor(X[:6], dtype=torch.float32, requires_grad=True)
        grad = gp.gradient(X_t)
        assert grad.shape == (6, 2), f"gradient shape wrong: {grad.shape}"

    def test_gradient_finite(self, fitted_backend):
        gp, X, _ = fitted_backend
        X_t = torch.tensor(X[:6], dtype=torch.float32, requires_grad=True)
        grad = gp.gradient(X_t)
        assert torch.all(torch.isfinite(grad))

    def test_anchor_points_shape(self, fitted_backend):
        gp, _, _ = fitted_backend
        Z = gp.anchor_points
        assert Z.ndim == 2
        assert Z.shape[1] == 2

    def test_save_load_roundtrip(self, fitted_backend):
        gp, _, _ = fitted_backend
        _, _, X_eval = _make_data()
        mean_before, _ = gp.predict(X_eval, return_std=False)
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            ckpt_path = f.name
        gp.save(ckpt_path)
        gp.load(ckpt_path)
        mean_after, _ = gp.predict(X_eval, return_std=False)
        np.testing.assert_allclose(mean_before, mean_after, rtol=1e-5,
                                    err_msg="save/load changed predictions.")
        os.unlink(ckpt_path)

    def test_batched_predict_matches_full(self, fitted_backend):
        gp, _, _ = fitted_backend
        _, _, X_eval = _make_data(n=80)
        X_eval_large = np.vstack([X_eval] * 3)  # 18 points
        mean_full, _ = gp.predict(X_eval_large, batch_size=None)
        mean_batch, _ = gp.predict(X_eval_large, batch_size=20)
        np.testing.assert_allclose(mean_full, mean_batch, rtol=1e-5,
                                    err_msg="Batched predict disagrees with full predict.")


# -----------------------------------------------------------------------
# SubsetExactGPBackend
# -----------------------------------------------------------------------

class TestSubsetExactGPBackend:
    @pytest.fixture(scope="class")
    def fitted_backend(self):
        cfg = _cheap_subset_config()
        gp = SubsetExactGPBackend(cfg)
        X, y, _ = _make_data()
        gp.fit(X, y, warm_start=False)
        return gp, X, y

    def test_fit_returns_metrics(self, fitted_backend):
        gp, X, y = fitted_backend
        metrics = gp.fit(X, y, warm_start=False)
        assert isinstance(metrics, dict)
        for key in ("rmse", "mae", "r2", "training_time_s", "n_epochs"):
            assert key in metrics

    def test_predict_shape(self, fitted_backend):
        gp, _, _ = fitted_backend
        _, _, X_eval = _make_data()
        mean, std = gp.predict(X_eval, return_std=True)
        assert mean.shape == (6,)
        assert std is not None and std.shape == (6,)

    def test_gradient_shape(self, fitted_backend):
        gp, X, _ = fitted_backend
        X_t = torch.tensor(X[:6], dtype=torch.float32, requires_grad=True)
        grad = gp.gradient(X_t)
        assert grad.shape == (6, 2)

    def test_gradient_finite(self, fitted_backend):
        gp, X, _ = fitted_backend
        X_t = torch.tensor(X[:6], dtype=torch.float32, requires_grad=True)
        grad = gp.gradient(X_t)
        assert torch.all(torch.isfinite(grad))

    def test_subset_strategies(self):
        """Test that each subset strategy runs without error."""
        X, y, _ = _make_data()
        for strategy in ("random", "kmeans", "density_weighted", "hybrid"):
            cfg = _cheap_subset_config(subset_strategy=strategy)
            gp = SubsetExactGPBackend(cfg)
            gp.fit(X, y, warm_start=False)
            mean, _ = gp.predict(X[:5], return_std=False)
            assert mean.shape == (5,), f"Strategy {strategy} failed."


# -----------------------------------------------------------------------
# make_gp_backend factory
# -----------------------------------------------------------------------

class TestMakeGpBackend:
    def test_svgp_type(self):
        cfg = _cheap_svgp_config()
        gp = make_gp_backend(cfg)
        assert isinstance(gp, SVGPBackend)

    def test_subset_type(self):
        cfg = _cheap_subset_config()
        gp = make_gp_backend(cfg)
        assert isinstance(gp, SubsetExactGPBackend)

    def test_unknown_backend_raises(self):
        cfg = _cheap_svgp_config(gp_backend="unknown_backend")
        with pytest.raises(ValueError, match="Unknown gp_backend"):
            make_gp_backend(cfg)


# -----------------------------------------------------------------------
# apply_snr_filter
# -----------------------------------------------------------------------

class TestApplySnrFilter:
    def test_gate_is_zero_where_snr_zero(self):
        f_mu = torch.zeros(10, dtype=torch.float64)
        f_sigma = torch.ones(10, dtype=torch.float64)
        gate = apply_snr_filter(f_mu, f_sigma, snr_threshold=0.1)
        np.testing.assert_allclose(gate.numpy(), np.zeros(10), atol=1e-10)

    def test_gate_near_one_where_snr_high(self):
        f_mu = torch.ones(10, dtype=torch.float64) * 1000.0
        f_sigma = torch.ones(10, dtype=torch.float64) * 1e-3
        gate = apply_snr_filter(f_mu, f_sigma, snr_threshold=0.1)
        assert torch.all(gate > 0.999), "Gate should be ≈1 at high SNR."

    def test_gate_range(self):
        f_mu = torch.randn(50, dtype=torch.float64)
        f_sigma = torch.abs(torch.randn(50, dtype=torch.float64)) + 0.01
        gate = apply_snr_filter(f_mu, f_sigma, snr_threshold=0.1)
        assert torch.all(gate >= 0)
        assert torch.all(gate <= 1)
