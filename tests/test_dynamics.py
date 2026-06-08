"""
test_dynamics.py
----------------
Fast shape and correctness tests for dynamics.py.

None of these require a full simulation run.
"""

import numpy as np
import pytest
import torch

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quartic_density_pipeline.dynamics import (
    advect_inducing,
    backprop_L0,
    backprop_full,
    propagate_np,
    propagate_particles,
    velocity_verlet_np,
    velocity_verlet_torch,
    velocity_verlet_with_jacobians,
)
from quartic_density_pipeline.potentials import force_full, force_H0


# -----------------------------------------------------------------------
# velocity_verlet_np
# -----------------------------------------------------------------------

class TestVelocityVerletNp:
    def test_output_shape(self):
        R = np.array([1.0, -1.0, 0.5])
        P = np.array([0.0, 1.0, -0.5])
        R_new, P_new = velocity_verlet_np(R, P, lambda r: -r, dt=0.05, mass=1.0)
        assert R_new.shape == (3,)
        assert P_new.shape == (3,)

    def test_no_nan(self):
        R = np.linspace(-2, 2, 50)
        P = np.zeros(50)
        lam = 1.0
        R_new, P_new = velocity_verlet_np(R, P, lambda r: force_full(r, lam),
                                           dt=0.05, mass=1.0)
        assert np.all(np.isfinite(R_new))
        assert np.all(np.isfinite(P_new))

    def test_symplectic_approx(self):
        """For a harmonic oscillator the energy is approximately conserved."""
        R = np.array([1.0])
        P = np.array([0.0])
        omega = 1.0
        force_fn = lambda r: -omega ** 2 * r  # noqa
        dt = 0.01
        energy_0 = 0.5 * P ** 2 + 0.5 * omega ** 2 * R ** 2
        for _ in range(200):
            R, P = velocity_verlet_np(R, P, force_fn, dt, mass=1.0)
        energy_1 = 0.5 * P ** 2 + 0.5 * omega ** 2 * R ** 2
        rel_err = float(np.abs(energy_1 - energy_0).item()) / (float(energy_0.item()) + 1e-12)
        assert rel_err < 0.01, f"Energy drift too large: {rel_err:.4f}"


# -----------------------------------------------------------------------
# velocity_verlet_torch
# -----------------------------------------------------------------------

class TestVelocityVerletTorch:
    def test_output_shape(self):
        R = torch.linspace(-1.0, 1.0, 10, dtype=torch.float64)
        P = torch.zeros(10, dtype=torch.float64)
        R_new, P_new = velocity_verlet_torch(R, P, lambda r: -r, dt=0.05, mass=1.0)
        assert R_new.shape == (10,)
        assert P_new.shape == (10,)

    def test_finite(self):
        R = torch.randn(30, dtype=torch.float64)
        P = torch.randn(30, dtype=torch.float64)
        R_new, P_new = velocity_verlet_torch(R, P, lambda r: -r, dt=0.05, mass=1.0)
        assert torch.all(torch.isfinite(R_new))
        assert torch.all(torch.isfinite(P_new))


# -----------------------------------------------------------------------
# velocity_verlet_with_jacobians
# -----------------------------------------------------------------------

class TestVelocityVerletJacobians:
    def test_output_shapes(self):
        N = 20
        X = torch.randn(N, 2, dtype=torch.float64)
        X_new, J_fwd, J_bwd = velocity_verlet_with_jacobians(X, mass=1.0, dt=0.05)
        assert X_new.shape == (N, 2)
        assert J_fwd.shape == (N, 2, 2)
        assert J_bwd.shape == (N, 2, 2)

    def test_jacobians_are_finite(self):
        X = torch.randn(15, 2, dtype=torch.float64)
        X_new, J_fwd, J_bwd = velocity_verlet_with_jacobians(X, mass=1.0, dt=0.05)
        assert torch.all(torch.isfinite(J_fwd))
        assert torch.all(torch.isfinite(J_bwd))

    def test_forward_backward_approximate_inverse(self):
        """J_fwd and J_bwd should be approximate inverses of each other."""
        X = torch.randn(8, 2, dtype=torch.float64)
        _, J_fwd, J_bwd = velocity_verlet_with_jacobians(X, mass=1.0, dt=0.01)
        product = torch.bmm(J_fwd, J_bwd)
        eye = torch.eye(2, dtype=torch.float64).unsqueeze(0).expand(8, 2, 2)
        err = (product - eye).abs().max().item()
        assert err < 0.01, f"J_fwd @ J_bwd not close to I: max err = {err:.4e}"


# -----------------------------------------------------------------------
# propagate_particles  (single H₀ step)
# -----------------------------------------------------------------------

class TestPropagateParticles:
    def test_shape(self):
        R = np.random.randn(100)
        P = np.random.randn(100)
        R_new, P_new = propagate_particles(R, P, dt=0.05, mass=1.0)
        assert R_new.shape == (100,)
        assert P_new.shape == (100,)

    def test_finite(self):
        R = np.random.randn(50)
        P = np.random.randn(50)
        R_new, P_new = propagate_particles(R, P, dt=0.05, mass=1.0)
        assert np.all(np.isfinite(R_new))
        assert np.all(np.isfinite(P_new))


# -----------------------------------------------------------------------
# propagate_np  (multi-step with explicit force)
# -----------------------------------------------------------------------

class TestPropagateNp:
    def test_shape(self):
        R = np.random.randn(30)
        P = np.random.randn(30)
        R_new, P_new = propagate_np(R, P, n_steps=5, dt=0.05,
                                     force=force_H0, mass=1.0)
        assert R_new.shape == (30,)
        assert P_new.shape == (30,)

    def test_finite(self):
        R = np.random.randn(20)
        P = np.random.randn(20)
        R_new, P_new = propagate_np(R, P, n_steps=3, dt=0.05,
                                     force=force_H0, mass=1.0)
        assert np.all(np.isfinite(R_new))
        assert np.all(np.isfinite(P_new))


# -----------------------------------------------------------------------
# backprop_full and backprop_L0
# -----------------------------------------------------------------------

class TestBackpropagation:
    def test_backprop_full_no_nan(self):
        R = np.random.randn(30)
        P = np.random.randn(30)
        R_b, P_b = backprop_full(R, P, t=0.5, dt=0.05, lam=1.0, mass=1.0)
        assert np.all(np.isfinite(R_b)), "backprop_full produced non-finite R"
        assert np.all(np.isfinite(P_b)), "backprop_full produced non-finite P"

    def test_backprop_L0_no_nan(self):
        R = np.random.randn(30)
        P = np.random.randn(30)
        R_b, P_b = backprop_L0(R, P, t=0.3, dt=0.05, mass=1.0)
        assert np.all(np.isfinite(R_b))
        assert np.all(np.isfinite(P_b))

    def test_backprop_L0_identity_at_t0(self):
        """Backward propagation by 0 time returns the same points."""
        R = np.array([1.0, -0.5, 0.3])
        P = np.array([0.2, -0.1, 0.8])
        R_b, P_b = backprop_L0(R, P, t=0.0, dt=0.05, mass=1.0)
        np.testing.assert_allclose(R_b, R, atol=1e-12)
        np.testing.assert_allclose(P_b, P, atol=1e-12)

    def test_backprop_full_roundtrip(self):
        """Forward then backward approximately recovers original positions (O(dt²))."""
        R = np.array([0.5, -0.5, 0.0])
        P = np.array([1.0, -1.0, 0.5])
        lam, mass, dt, n = 1.0, 1.0, 0.01, 5
        t = n * dt
        R_fwd, P_fwd = propagate_np(R, P, n_steps=n, dt=dt,
                                     force=lambda r: force_full(r, lam), mass=mass)
        R_back, P_back = backprop_full(R_fwd, P_fwd, t=t, dt=dt, lam=lam, mass=mass)
        np.testing.assert_allclose(R_back, R, atol=1e-3)
        np.testing.assert_allclose(P_back, P, atol=1e-3)


# -----------------------------------------------------------------------
# advect_inducing
# -----------------------------------------------------------------------

class TestAdvectInducing:
    def test_shape(self):
        Z = np.random.randn(40, 2)
        Z_new = advect_inducing(Z, dt=0.05, n_steps=1, mass=1.0)
        assert Z_new.shape == (40, 2)

    def test_finite(self):
        Z = np.random.randn(20, 2)
        Z_new = advect_inducing(Z, dt=0.05, n_steps=3, mass=1.0)
        assert np.all(np.isfinite(Z_new))
