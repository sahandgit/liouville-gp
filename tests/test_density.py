"""
test_density.py
---------------
Tests for densities.py.

All tests are fast (no GP, no full simulation).
"""

import numpy as np
import pytest
import torch

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quartic_density_pipeline.densities import (
    get_rho_initial_and_grad,
    rho0_at_time,
    rho0_grad_at_time,
    rho_initial_np,
    rho_initial_torch,
    rho_marginal,
    rho_true_at_time,
)


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

SIGMA_R, SIGMA_P = 0.5, 1.0
R0, P0 = -1.0, 0.5
N = 80


def _rng_points(seed=0):
    rng = np.random.default_rng(seed)
    R = rng.normal(R0, SIGMA_R, N)
    P = rng.normal(P0, SIGMA_P, N)
    return R, P


# -----------------------------------------------------------------------
# rho_initial_np
# -----------------------------------------------------------------------

class TestRhoInitialNp:
    def test_positive(self):
        R, P = _rng_points()
        rho = rho_initial_np(R, P, SIGMA_R, SIGMA_P, R0, P0)
        assert np.all(rho > 0), "Initial density must be strictly positive."

    def test_finite(self):
        R, P = _rng_points()
        rho = rho_initial_np(R, P, SIGMA_R, SIGMA_P, R0, P0)
        assert np.all(np.isfinite(rho))

    def test_normalisation_approximate(self):
        """Importance-weighted mean ≈ 1 (up to Monte-Carlo noise)."""
        rng = np.random.default_rng(7)
        R = rng.normal(R0, SIGMA_R, 10_000)
        P = rng.normal(P0, SIGMA_P, 10_000)
        # Sampling density (Gaussian IS weight)
        from scipy.stats import norm
        q = norm.pdf(R, R0, SIGMA_R) * norm.pdf(P, P0, SIGMA_P)
        rho = rho_initial_np(R, P, SIGMA_R, SIGMA_P, R0, P0)
        norm_est = float(np.mean(rho / q))
        assert abs(norm_est - 1.0) < 0.05, f"Normalisation error: {norm_est:.4f}"

    def test_peak_at_initial(self):
        """Maximum of ρ_initial should be at (R0, P0)."""
        rho_peak = rho_initial_np(
            np.array([R0]), np.array([P0]), SIGMA_R, SIGMA_P, R0, P0
        )[0]  # scalar from 1-element array
        R, P = _rng_points()
        rho = rho_initial_np(R, P, SIGMA_R, SIGMA_P, R0, P0)
        assert rho_peak >= np.max(rho), "Peak density should be at (R0, P0)."


# -----------------------------------------------------------------------
# rho_initial_torch
# -----------------------------------------------------------------------

class TestRhoInitialTorch:
    def test_shape(self):
        R = torch.randn(N, dtype=torch.float64)
        P = torch.randn(N, dtype=torch.float64)
        sigma_R = torch.tensor(SIGMA_R, dtype=torch.float64)
        sigma_P = torch.tensor(SIGMA_P, dtype=torch.float64)
        rho = rho_initial_torch(R, P, sigma_R, sigma_P)
        assert rho.shape == (N,)

    def test_matches_numpy(self):
        R_np, P_np = _rng_points()
        R_t = torch.tensor(R_np, dtype=torch.float64)
        P_t = torch.tensor(P_np, dtype=torch.float64)
        sigma_R_t = torch.tensor(SIGMA_R, dtype=torch.float64)
        sigma_P_t = torch.tensor(SIGMA_P, dtype=torch.float64)
        rho_t = rho_initial_torch(R_t, P_t, sigma_R_t, sigma_P_t,
                                   R0=R0, P0=P0).detach().numpy()
        rho_np = rho_initial_np(R_np, P_np, SIGMA_R, SIGMA_P, R0, P0)
        np.testing.assert_allclose(rho_t, rho_np, rtol=1e-6,
                                    err_msg="Torch and NumPy initial density disagree.")


# -----------------------------------------------------------------------
# get_rho_initial_and_grad
# -----------------------------------------------------------------------

class TestGetRhoInitialAndGrad:
    def test_shapes(self):
        X = torch.randn(N, 2, dtype=torch.float64, requires_grad=True)
        rho, grad = get_rho_initial_and_grad(X, SIGMA_R, SIGMA_P, R0, P0)
        assert rho.shape == (N,)
        assert grad.shape == (N, 2)

    def test_gradient_finite(self):
        X = torch.randn(N, 2, dtype=torch.float64, requires_grad=True)
        _, grad = get_rho_initial_and_grad(X, SIGMA_R, SIGMA_P, R0, P0)
        assert torch.all(torch.isfinite(grad))

    def test_gradient_numerical_check(self):
        """Finite-difference check of the analytical gradient."""
        eps = 1e-5
        X = torch.randn(5, 2, dtype=torch.float64)

        _, grad = get_rho_initial_and_grad(X.requires_grad_(True), SIGMA_R, SIGMA_P, R0, P0)
        grad_np = grad.detach().numpy()

        for dim in (0, 1):
            X_plus = X.clone(); X_plus[:, dim] += eps
            X_minus = X.clone(); X_minus[:, dim] -= eps
            rho_plus = get_rho_initial_and_grad(X_plus, SIGMA_R, SIGMA_P, R0, P0)[0].detach().numpy()
            rho_minus = get_rho_initial_and_grad(X_minus, SIGMA_R, SIGMA_P, R0, P0)[0].detach().numpy()
            fd = (rho_plus - rho_minus) / (2 * eps)
            np.testing.assert_allclose(grad_np[:, dim], fd, rtol=1e-4,
                                        err_msg=f"Gradient mismatch at dim={dim}.")


# -----------------------------------------------------------------------
# rho_true_at_time
# -----------------------------------------------------------------------

class TestRhoTrueAtTime:
    def test_finite_short_run(self):
        R, P = _rng_points()
        rho = rho_true_at_time(R, P, time=0.1, dt=0.05, lam=1.0,
                                sigma_R=SIGMA_R, sigma_P=SIGMA_P,
                                R0=R0, P0=P0, mass=1.0)
        assert np.all(np.isfinite(rho)), "rho_true returned non-finite values."

    def test_recovers_initial_at_t0(self):
        """At t=0 the backward flow is the identity → rho_true = rho_initial."""
        R, P = _rng_points()
        rho_true = rho_true_at_time(R, P, time=0.0, dt=0.05, lam=1.0,
                                     sigma_R=SIGMA_R, sigma_P=SIGMA_P,
                                     R0=R0, P0=P0, mass=1.0)
        rho_init = rho_initial_np(R, P, SIGMA_R, SIGMA_P, R0, P0)
        np.testing.assert_allclose(rho_true, rho_init, rtol=1e-6)


# -----------------------------------------------------------------------
# rho0_at_time
# -----------------------------------------------------------------------

class TestRho0AtTime:
    def test_finite(self):
        R, P = _rng_points()
        rho0 = rho0_at_time(R, P, time=0.2, dt=0.05,
                             sigma_R=SIGMA_R, sigma_P=SIGMA_P,
                             R0=R0, P0=P0, mass=1.0)
        assert np.all(np.isfinite(rho0))

    def test_positive(self):
        R, P = _rng_points()
        rho0 = rho0_at_time(R, P, time=0.2, dt=0.05,
                             sigma_R=SIGMA_R, sigma_P=SIGMA_P,
                             R0=R0, P0=P0, mass=1.0)
        assert np.all(rho0 > 0), "rho0 must be positive (Gaussian composition)."

    def test_identity_at_t0(self):
        R, P = _rng_points()
        rho0 = rho0_at_time(R, P, time=0.0, dt=0.05,
                             sigma_R=SIGMA_R, sigma_P=SIGMA_P,
                             R0=R0, P0=P0, mass=1.0)
        rho_init = rho_initial_np(R, P, SIGMA_R, SIGMA_P, R0, P0)
        np.testing.assert_allclose(rho0, rho_init, rtol=1e-6)


# -----------------------------------------------------------------------
# rho0_grad_at_time
# -----------------------------------------------------------------------

class TestRho0GradAtTime:
    def test_shapes(self):
        X = torch.randn(N, 2, dtype=torch.float64, requires_grad=True)
        rho0, grad = rho0_grad_at_time(X, time=0.1, dt=0.05,
                                        sigma_R=SIGMA_R, sigma_P=SIGMA_P,
                                        R0=R0, P0=P0, mass=1.0)
        assert rho0.shape == (N,)
        assert grad.shape == (N, 2)

    def test_finite(self):
        X = torch.randn(N, 2, dtype=torch.float64, requires_grad=True)
        rho0, grad = rho0_grad_at_time(X, time=0.1, dt=0.05,
                                        sigma_R=SIGMA_R, sigma_P=SIGMA_P,
                                        R0=R0, P0=P0, mass=1.0)
        assert torch.all(torch.isfinite(rho0))
        assert torch.all(torch.isfinite(grad))

    def test_matches_initial_at_t0(self):
        """At t=0 the backward Jacobian is identity → grad is the initial gradient."""
        X = torch.randn(5, 2, dtype=torch.float64, requires_grad=True)
        rho0_t0, grad_t0 = rho0_grad_at_time(X, time=0.0, dt=0.05,
                                               sigma_R=SIGMA_R, sigma_P=SIGMA_P,
                                               R0=R0, P0=P0, mass=1.0)
        _, grad_init = get_rho_initial_and_grad(X, SIGMA_R, SIGMA_P, R0, P0)
        np.testing.assert_allclose(
            grad_t0.detach().numpy(),
            grad_init.detach().numpy(),
            rtol=1e-6,
            err_msg="rho0_grad_at_time at t=0 should equal initial gradient.",
        )


# -----------------------------------------------------------------------
# rho_marginal
# -----------------------------------------------------------------------

class TestRhoMarginal:
    def test_shape(self):
        R = np.linspace(-3, 1, 50)
        rho_m = rho_marginal(R, sigma_R=SIGMA_R, R0=R0)
        assert rho_m.shape == (50,)

    def test_positive_and_finite(self):
        R = np.linspace(-3, 1, 50)
        rho_m = rho_marginal(R, sigma_R=SIGMA_R, R0=R0)
        assert np.all(rho_m > 0)
        assert np.all(np.isfinite(rho_m))
