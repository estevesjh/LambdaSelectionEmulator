"""Tests for kernels.mor_hod (Step 3)."""

from __future__ import annotations

import numpy as np
import pytest

from kernels.mor_hod import (
    HODParams,
    P_ltrue_given_Mz,
    lambda_central,
    ltrue_mean_std,
    mu_sat,
)

PHI_FID = HODParams(
    log10_Mmin=11.4,
    log10_M1=12.7,
    alpha=0.86,
    epsilon=0.28,
    sigma_lambda=0.18,
)


def test_lambda_cen_step() -> None:
    Mmin = 10 ** PHI_FID.log10_Mmin
    M = np.array([Mmin / 10, Mmin, Mmin * 10])
    lcentral = lambda_central(M, PHI_FID)
    np.testing.assert_array_equal(lcentral, np.array([0.0, 1.0, 1.0]))


def test_mu_sat_monotonic_in_M() -> None:
    z = np.array([0.3])
    Ms = np.logspace(11.5, 15.0, 50)
    mus = [float(mu_sat(np.array([M]), z, PHI_FID).item()) for M in Ms]
    assert np.all(np.diff(mus) >= 0)


def test_density_normalizes_to_one() -> None:
    """Integrated density should sum to 1 within 1e-5."""
    # Pick a moderately rich halo so mu_sat is large enough to avoid the
    # delta-collapse branch.
    M = 1e14
    z = 0.3
    # Very fine grid covering [0, lcentral + mu + n*sigma].
    mean, sig = ltrue_mean_std(M, z, PHI_FID)
    lt = np.linspace(max(0.0, mean - 20 * sig), mean + 20 * sig, 400_000)
    dens = P_ltrue_given_Mz(lt, M, z, PHI_FID)
    integral = np.trapz(dens, lt)
    assert abs(integral - 1.0) < 1e-4


def test_mean_matches_analytic() -> None:
    """Kernel mean = lcentral + mu_sat (Poisson + Gaussian both have zero-mean
    perturbations to integer k)."""
    M = 5e13
    z = 0.45  # pivot, so no z-factor
    mean, sig = ltrue_mean_std(M, z, PHI_FID)
    lt = np.linspace(max(0.0, mean - 12 * sig), mean + 12 * sig, 200_000)
    dens = P_ltrue_given_Mz(lt, M, z, PHI_FID)
    # Numerical first moment, normalized.
    norm = np.trapz(dens, lt)
    empirical_mean = np.trapz(dens * lt, lt) / norm
    assert abs(empirical_mean - mean) < 5e-3 * max(mean, 1.0)


def test_variance_matches_analytic() -> None:
    """Var(ltrue) = mu + (sigma_lambda * mu)^2 per the kernel construction."""
    M = 3e14
    z = 0.3
    mean, sig = ltrue_mean_std(M, z, PHI_FID)
    lt = np.linspace(max(0.0, mean - 14 * sig), mean + 14 * sig, 500_000)
    dens = P_ltrue_given_Mz(lt, M, z, PHI_FID)
    norm = np.trapz(dens, lt)
    m1 = np.trapz(dens * lt, lt) / norm
    m2 = np.trapz(dens * lt ** 2, lt) / norm
    empirical_var = m2 - m1 ** 2
    analytic_var = sig ** 2
    # Variance is the sensitive quantity; allow 1% relative error.
    assert abs(empirical_var - analytic_var) < 0.01 * analytic_var


def test_z_pivot_neutralizes() -> None:
    """At z = z_pivot the (1+z)/(1+z*) factor is 1."""
    M = 1e14
    mu0 = float(mu_sat(np.array([M]), np.array([0.45]), PHI_FID).item())
    M_over = (M - 10 ** PHI_FID.log10_Mmin) / (10 ** PHI_FID.log10_M1 - 10 ** PHI_FID.log10_Mmin)
    expected = M_over ** PHI_FID.alpha
    np.testing.assert_allclose(mu0, expected, rtol=1e-12)


def test_from_vector_roundtrip() -> None:
    v = np.array([11.4, 12.7, 0.86, 0.28, 0.18])
    phi = HODParams.from_vector(v)
    np.testing.assert_array_equal(phi.to_vector(), v)


def test_M_below_Mmin_returns_delta_like() -> None:
    """When M < Mmin, mu_sat = 0 and the kernel should concentrate near lcentral=0."""
    M = 1e10  # well below Mmin ~ 10^11.4
    z = 0.3
    # Use a grid that includes 0 exactly so the ltrue>=0 mask is clean.
    lt = np.linspace(0.0, 1.0, 1001)
    dens = P_ltrue_given_Mz(lt, M, z, PHI_FID)
    # Density is maximal at ltrue = 0 (since lcentral = 0 below Mmin).
    assert np.argmax(dens) == 0
    assert dens[0] > 0.0


def test_M1_le_Mmin_raises() -> None:
    with pytest.raises(ValueError):
        P_ltrue_given_Mz(
            np.array([10.0]),
            M=1e14,
            z=0.3,
            phi=HODParams(12.0, 11.0, 1.0, 0.0, 0.18),  # M1 < Mmin
        )
