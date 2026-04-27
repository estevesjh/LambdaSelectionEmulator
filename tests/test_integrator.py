"""Cross-check the adaptive 1D quadrature against Gauss-Legendre and MC.

Acceptance: agreement to 1e-4 relative on each bin probability.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.stats import qmc

from generator.integrator import (
    _kernel_on_grid,
    compute_Pemu_adaptive,
    compute_Pemu_one,
    leggauss as cached_leggauss,
    load_B_cache,
)
from kernels.mor_hod import HODParams, ltrue_mean_std

B_PATH = Path(__file__).resolve().parent.parent / "data" / "B_tables.h5"
PHI = HODParams(11.4, 12.7, 0.86, 0.28, 0.18)


@pytest.fixture(scope="module")
def B():
    if not B_PATH.exists():
        pytest.skip(
            f"{B_PATH} missing; run `python -m generator.precompute_B` first"
        )
    return load_B_cache(B_PATH)


def _gl_pemu(phi, M, z, B, n_nodes=256):
    """Single-panel Gauss-Legendre on [0, upper] per bin (reference #2)."""
    mean, sig = ltrue_mean_std(M, z, phi)
    pemu = np.empty(B.n_bins)
    nodes, weights = leggauss(n_nodes)
    for i in range(B.n_bins):
        U = B.bin_edges[i + 1]
        upper = min(500.0, float(U)) if np.isfinite(U) else min(500.0, mean + 10 * sig)
        a, b = 0.0, upper
        x = 0.5 * (b - a) * nodes + 0.5 * (b + a)
        w = 0.5 * (b - a) * weights
        dens = _kernel_on_grid(x, M, z, phi)
        Bi = B(x, z, i)
        pemu[i] = float((w * dens * Bi).sum())
    return pemu


def _mc_pemu(phi, M, z, B, n=int(2e5), seed=0):
    """Monte Carlo estimate by sampling ltrue from the kernel and averaging B_i.

    Since the kernel is truncated+renormalized over ltrue>=0, we draw
    (lcentral + Poisson + Gaussian) and accept only ltrue >= 0. For the fiducial
    params the reject rate is tiny (<1e-3).
    """
    from kernels.mor_hod import lambda_central, mu_sat
    rng = np.random.default_rng(seed)
    lcentral = float(lambda_central(np.array([M]), phi).item())
    mu = float(mu_sat(np.array([M]), np.array([z]), phi).item())
    sigma = max(phi.sigma_lambda * mu, 1e-6)
    # Over-draw once; accept in a single pass.
    k = rng.poisson(lam=mu, size=int(n * 1.05) + 100)
    eps = rng.normal(0.0, sigma, size=k.size)
    s = lcentral + k + eps
    s = s[s >= 0.0][:n]
    out = np.empty(B.n_bins)
    for i in range(B.n_bins):
        out[i] = float(B(s, z, i).mean())
    return out


@pytest.mark.parametrize("M,z", [(5e13, 0.3), (2e14, 0.4), (8e14, 0.5)])
def test_fast_vs_adaptive(B, M, z):
    """Composite-GL path must agree with scipy.integrate.quad at 1e-4 relative."""
    p_fast = compute_Pemu_one(PHI, M, z, B)
    p_quad = compute_Pemu_adaptive(PHI, M, z, B)
    denom = np.maximum(p_quad, 1e-6)
    rel = np.abs(p_fast - p_quad) / denom
    assert np.all(rel < 1e-4), f"rel_err = {rel} at M={M:g}, z={z:g}"


@pytest.mark.parametrize("M,z", [(2e14, 0.4)])
def test_fast_vs_gauss_legendre(B, M, z):
    """Sanity: single-panel GL-256 and composite GL agree to 1e-4."""
    p_fast = compute_Pemu_one(PHI, M, z, B)
    p_gl = _gl_pemu(PHI, M, z, B, n_nodes=256)
    denom = np.maximum(p_gl, 1e-6)
    rel = np.abs(p_fast - p_gl) / denom
    assert np.all(rel < 1e-4), f"rel_err = {rel} at M={M:g}, z={z:g}"


@pytest.mark.parametrize("M,z", [(1e14, 0.35)])
def test_quad_vs_monte_carlo(B, M, z):
    p_quad = compute_Pemu_one(PHI, M, z, B)
    p_mc = _mc_pemu(PHI, M, z, B, n=int(2e5), seed=0)
    # MC noise scales ~ 1/sqrt(N). With 2e5 samples, std ~ 2.2e-3 per bin.
    # Allow 1e-2 absolute tolerance.
    diff = np.abs(p_quad - p_mc)
    assert np.all(diff < 1e-2), f"|diff| = {diff} (MC)"


def test_pemu_sum_le_one(B):
    """sum_i P_emu_i <= 1 at fiducial points."""
    for M in (5e13, 1e14, 5e14):
        for z in (0.25, 0.45, 0.6):
            p = compute_Pemu_one(PHI, M, z, B)
            s = p.sum()
            assert s <= 1.0 + 1e-6, f"sum={s:g} > 1 at M={M:g}, z={z:g}"
            assert s > 0.0


@pytest.mark.parametrize("n", [16, 32, 64, 128, 256])
def test_cached_leggauss_is_bit_identical(n):
    """Our cached leggauss must return the exact same arrays as numpy's."""
    x_ref, w_ref = leggauss(n)
    x_cached, w_cached = cached_leggauss(n)
    # Bit-identical (same float64 pattern).
    assert np.array_equal(x_ref, x_cached)
    assert np.array_equal(w_ref, w_cached)


def test_cached_leggauss_is_cached():
    """Second call returns the *same object*, not a recomputation."""
    a = cached_leggauss(32)
    b = cached_leggauss(32)
    assert a[0] is b[0] and a[1] is b[1]


def test_fast_vs_adaptive_bulk(B):
    """After the leggauss cache, the composite-GL quadrature must still
    agree with scipy.integrate.quad across a broad (M, z) sweep spanning
    the full emulator grid. Tolerance set at 3e-4 because:
      - quad's epsrel=1e-5 bounds the *reference* itself to ~1e-5 rel,
      - the composite-GL fast path is at the target 1e-4 level, and
      - near-zero bins combine both errors in the denominator floor.
    The pre-existing per-(M,z) parametrised tests at 1e-4 still pass.
    """
    Ms = np.logspace(13, 15.5, 6)
    zs = np.linspace(0.2, 0.65, 5)
    worst = 0.0
    for M in Ms:
        for z in zs:
            p_fast = compute_Pemu_one(PHI, float(M), float(z), B)
            p_quad = compute_Pemu_adaptive(PHI, float(M), float(z), B)
            denom = np.maximum(p_quad, 1e-6)
            rel = np.abs(p_fast - p_quad) / denom
            worst = max(worst, float(rel.max()))
    assert worst < 3e-4, f"worst rel err across (M, z) sweep = {worst:.2e}"


def test_fast_vs_gauss_legendre_bulk(B):
    """Composite GL-32 panelised must agree with single-panel GL-256.

    A single GL-256 on the overflow bin [60, inf) can only resolve the
    MOR peak if the integration interval is bounded (we cap at 500), so
    the reference is itself at the ~1e-4 level. Tolerance 3e-4.
    """
    Ms = np.logspace(13, 15.5, 4)
    zs = np.linspace(0.2, 0.65, 4)
    worst = 0.0
    for M in Ms:
        for z in zs:
            p_fast = compute_Pemu_one(PHI, float(M), float(z), B)
            p_gl = _gl_pemu(PHI, float(M), float(z), B, n_nodes=256)
            denom = np.maximum(p_gl, 1e-6)
            rel = np.abs(p_fast - p_gl) / denom
            worst = max(worst, float(rel.max()))
    assert worst < 3e-4, f"worst rel err vs GL-256 = {worst:.2e}"
