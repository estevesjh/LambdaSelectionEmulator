"""1D quadrature of the factored target P_emu_i(M, z; phi).

Per emulator_project.tex Eq. eq:Pemu_factored:

    P_emu_i(M, z; phi) = int_0^inf d ltrue  B_i(ltrue, z) * P(ltrue | M, z, phi)

B_i is loaded from the HDF5 cache produced by generator.precompute_B; we
interpolate in (ltrue, z) with a cubic-in-ltrue, linear-in-z rule.
P(ltrue | M, z, phi) comes from kernels.mor_hod.

Two paths are provided:

* `compute_Pemu_one`: composite-Gauss-Legendre rule with explicit break points
  at bin edges and mean+-k*sigma, fully vectorized over ltrue and bins. This
  is the fast path used by the dataset builder.
* `compute_Pemu_adaptive`: scipy.integrate.quad at `epsrel=1e-5` per bin. Slow
  but useful as a cross-check; used in tests/test_integrator.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from numpy.polynomial.legendre import leggauss as _leggauss_raw
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import poisson


@lru_cache(maxsize=8)
def leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached Gauss-Legendre nodes/weights.

    Returns `numpy.polynomial.legendre.leggauss(n)` bit-identically, but
    amortised across calls. leggauss diagonalises a tridiagonal Jacobi
    matrix every call, which dominates the per-sample cost of the
    dataset builder even though the (n=32) result never changes.

    The cached tuple is immutable from the caller's perspective (NumPy
    arrays are writeable, but we never mutate them, and `_composite_GL_nodes`
    only reads from them). Downstream code treats this as a drop-in.
    """
    x, w = _leggauss_raw(n)
    return x, w

from kernels.mor_hod import (
    HODParams,
    P_ltrue_given_Mz,
    Z_PIVOT_DEFAULT,
    _poisson_truncation,
    lambda_central,
    ltrue_mean_std,
    mu_sat,
)


@dataclass
class BCache:
    ltrue: np.ndarray      # (n_lt,)
    z: np.ndarray          # (n_z,)
    bin_edges: np.ndarray  # (n_bins+1,)  (with -1.0 sentinel for +inf on load)
    B: np.ndarray          # (n_lt, n_z, n_bins)
    _interps: list[RegularGridInterpolator]

    @property
    def n_bins(self) -> int:
        return int(self.B.shape[-1])

    def __call__(self, ltrue: float | np.ndarray, z: float, i: int) -> np.ndarray:
        """Interpolate B_i at (ltrue, z)."""
        ltrue_arr = np.atleast_1d(np.asarray(ltrue, dtype=float))
        # Clip to the precompute grid (B is zero outside anyway for large ltrue).
        lt_c = np.clip(ltrue_arr, self.ltrue[0], self.ltrue[-1])
        zc = np.clip(z, self.z[0], self.z[-1])
        pts = np.stack([lt_c, np.full_like(lt_c, zc)], axis=-1)
        return self._interps[i](pts)


def load_B_cache(path: str | Path) -> BCache:
    path = Path(path)
    with h5py.File(path, "r") as h5:
        ltrue = np.array(h5["ltrue"])
        z = np.array(h5["z"])
        raw_edges = np.array(h5["bin_edges"])
        # -1.0 is the sentinel for np.inf written by precompute_B.
        bin_edges = np.where(raw_edges == -1.0, np.inf, raw_edges)
        B = np.array(h5["B_cen"])
    interps = [
        RegularGridInterpolator(
            (ltrue, z),
            B[..., i],
            method="cubic",
            bounds_error=False,
            fill_value=None,
        )
        for i in range(B.shape[-1])
    ]
    return BCache(ltrue=ltrue, z=z, bin_edges=bin_edges, B=B, _interps=interps)


def _break_points(
    mean: float,
    sig: float,
    ltrue_upper: float,
    bin_edges: np.ndarray,
    k_sigmas: tuple[float, ...] = (1.0, 3.0, 6.0),
) -> list[float]:
    """Build the list of explicit break points for scipy.integrate.quad."""
    pts = [
        e
        for e in bin_edges
        if np.isfinite(e) and 0.0 < e < ltrue_upper
    ]
    for k in k_sigmas:
        for side in (-1.0, 1.0):
            p = mean + side * k * sig
            if 0.0 < p < ltrue_upper:
                pts.append(p)
    pts = sorted(set(round(p, 10) for p in pts))
    return pts


# ---------------------------------------------------------------------------
# Vectorized P(ltrue|M,z,phi) evaluation on an arbitrary ltrue array.
# ---------------------------------------------------------------------------


def _kernel_on_grid_exact(
    ltrue: np.ndarray,
    M: float,
    z: float,
    phi: HODParams,
    z_pivot: float = Z_PIVOT_DEFAULT,
    tol: float = 1e-8,
) -> np.ndarray:
    """Exact Poisson (x) Gaussian convolution on the ltrue grid.

    Evaluates eq. eq:P_ltrue_exact of emulator_project.tex as a single
    vectorized matrix multiply (no python-level loop over Poisson k).

    Retained as the reference against which the faster continuous-Poisson
    form below (`_kernel_on_grid_continuous`) is validated. The returned
    density is truncated to ltrue >= 0 and renormalized.
    """
    from scipy.special import erfc  # lazy import avoids top-level cost

    ltrue = np.asarray(ltrue, dtype=float)
    lcentral = float(lambda_central(np.array([M]), phi).item())
    mu = float(mu_sat(np.array([M]), np.array([z]), phi, z_pivot=z_pivot).item())

    if mu <= tol:
        eps = 1e-3
        dens = np.exp(-0.5 * ((ltrue - lcentral) / eps) ** 2) / (np.sqrt(2 * np.pi) * eps)
        return np.where(ltrue >= 0.0, dens, 0.0)

    k_lo, k_hi = _poisson_truncation(mu, tol)
    ks = np.arange(k_lo, k_hi + 1)
    poisson_w = poisson.pmf(ks, mu=mu)
    sigma = max(phi.sigma_lambda * mu, 1e-6)

    # density = sum_k Pois(k) * N(ltrue - (lcentral+k); 0, sigma)
    delta = ltrue[:, None] - (lcentral + ks[None, :])
    gauss = np.exp(-0.5 * (delta / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
    density = gauss @ poisson_w

    # Truncate to ltrue >= 0 and renormalize.
    tails = 0.5 * erfc(-(lcentral + ks) / (sigma * np.sqrt(2.0)))
    Z = float(np.dot(poisson_w, tails))
    return np.where(ltrue >= 0.0, density, 0.0) / max(Z, 1e-300)


def _kernel_on_grid_continuous(
    ltrue: np.ndarray,
    M: float,
    z: float,
    phi: HODParams,
    z_pivot: float = Z_PIVOT_DEFAULT,
    tol: float = 1e-8,
) -> np.ndarray:
    """Shifted continuous-Poisson approximation (Costanzi, priv. comm.).

    Matteo's reference Python:

        shift_x = (l_sat * sigma_intr) ** 2           # Gaussian variance
        std2    = l_sat + shift_x                      # Poisson + Gaussian (= s^2)
        return exp(-std2 + (lambda_tr + shift_x - 1) * log(std2)
                   - gammaln(lambda_tr + shift_x))

    The density is over the satellite count lambda_sat = ltrue - lcentral.
    The shift inside gammaln and the (... - 1) log std2 factor is
    `shift_x`, the *Gaussian variance alone*, NOT the total variance
    `std2 = mu + shift_x`. Self-normalised on [0, inf) to floating-point
    precision; no numerical renormalisation needed.
    """
    from scipy.special import gammaln

    ltrue = np.asarray(ltrue, dtype=float)
    lcentral = float(lambda_central(np.array([M]), phi).item())
    mu = float(mu_sat(np.array([M]), np.array([z]), phi, z_pivot=z_pivot).item())

    # mu -> 0: identical delta-like fallback as in the exact kernel.
    if mu <= tol:
        eps = 1e-3
        dens = np.exp(-0.5 * ((ltrue - lcentral) / eps) ** 2) / (np.sqrt(2 * np.pi) * eps)
        return np.where(ltrue >= 0.0, dens, 0.0)

    # Work in satellite-count coordinates: only the satellite part fluctuates.
    l_sat = ltrue - lcentral
    shift_x = (phi.sigma_lambda * mu) ** 2    # Gaussian variance
    std2 = mu + shift_x                       # Poisson + Gaussian in quadrature
    log_std2 = np.log(std2)

    arg = l_sat + shift_x                     # shift by Gaussian variance only
    safe = (arg > 0.0) & (ltrue >= 0.0)
    safe_arg = np.where(safe, arg, 1.0)
    log_dens = np.where(
        safe,
        -std2 + (arg - 1.0) * log_std2 - gammaln(safe_arg),
        -np.inf,
    )
    return np.exp(log_dens)


# Default: exact kernel until the continuous approximation is validated
# end-to-end. Tests and benchmarks can import either form directly.
_kernel_on_grid = _kernel_on_grid_exact


# ---------------------------------------------------------------------------
# Composite Gauss-Legendre rule (fast path).
# ---------------------------------------------------------------------------


def _composite_GL_nodes(
    panels: list[tuple[float, float]],
    n_per_panel: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack a Gauss-Legendre rule on every (a, b) panel. Return (x, w)."""
    base_x, base_w = leggauss(n_per_panel)
    xs, ws = [], []
    for a, b in panels:
        if b <= a:
            continue
        xs.append(0.5 * (b - a) * base_x + 0.5 * (b + a))
        ws.append(0.5 * (b - a) * base_w)
    return np.concatenate(xs), np.concatenate(ws)


def _panels_for_bin(
    bin_low: float,
    bin_high: float,
    mean: float,
    sig: float,
    k_sigmas: tuple[float, ...],
    ltrue_upper: float,
) -> list[tuple[float, float]]:
    """Build panel breakpoints for one bin.

    For the centered kernel B_i vanishes for ltrue >= bin_high when the bin
    has a finite upper edge; for the overflow bin (bin_high = inf) we cap at
    ltrue_upper. We insert extra break points at ltrue = mean +- k*sig so
    each panel bridges a feature of the integrand (peak, exponential tail,
    bin edge).
    """
    upper = ltrue_upper if not np.isfinite(bin_high) else min(ltrue_upper, bin_high)
    breaks = {0.0, bin_low, upper}
    for k in k_sigmas:
        for side in (-1.0, 1.0):
            p = mean + side * k * sig
            if 0.0 < p < upper:
                breaks.add(p)
    # Don't panel across the lower bin edge; the (1-fprj) indicator jumps there.
    ordered = sorted(b for b in breaks if 0.0 <= b <= upper)
    return list(zip(ordered[:-1], ordered[1:]))


def compute_Pemu_one(
    phi: HODParams,
    M: float,
    z: float,
    B: BCache,
    k_sigmas: tuple[float, ...] = (1.0, 3.0, 6.0),
    ltrue_upper: float = 500.0,
    n_per_panel: int = 32,
) -> np.ndarray:
    """Fast composite Gauss-Legendre quadrature per bin.

    Returns shape (n_bins,).
    """
    mean, sig = ltrue_mean_std(M, z, phi)
    out = np.empty(B.n_bins, dtype=float)
    for i in range(B.n_bins):
        panels = _panels_for_bin(
            B.bin_edges[i],
            B.bin_edges[i + 1],
            mean, sig,
            k_sigmas, ltrue_upper,
        )
        if not panels:
            out[i] = 0.0
            continue
        x, w = _composite_GL_nodes(panels, n_per_panel=n_per_panel)
        dens = _kernel_on_grid(x, M, z, phi)
        Bi = B(x, z, i)
        out[i] = float((w * dens * Bi).sum())
    # Clip tiny negatives from finite-precision cancellation.
    return np.maximum(out, 0.0)


def compute_Pemu_adaptive(
    phi: HODParams,
    M: float,
    z: float,
    B: BCache,
    epsrel: float = 1e-5,
    epsabs: float = 0.0,
    k_sigmas: tuple[float, ...] = (1.0, 3.0, 6.0),
    ltrue_upper: float = 500.0,
) -> np.ndarray:
    """Reference path: scipy.integrate.quad at `epsrel` per bin (slow)."""
    mean, sig = ltrue_mean_std(M, z, phi)
    pts = _break_points(mean, sig, ltrue_upper, B.bin_edges, k_sigmas)
    out = np.empty(B.n_bins, dtype=float)

    for i in range(B.n_bins):
        U_i = B.bin_edges[i + 1]
        upper = min(ltrue_upper, float(U_i)) if np.isfinite(U_i) else ltrue_upper
        pts_i = [p for p in pts if 0.0 < p < upper]

        def integrand(lt, i=i):
            lt_arr = np.atleast_1d(lt)
            dens = _kernel_on_grid(lt_arr, M, z, phi)
            return float((dens * B(lt_arr, z, i))[0])

        val, _err = quad(
            integrand,
            0.0,
            upper,
            points=pts_i if pts_i else None,
            epsrel=epsrel,
            epsabs=epsabs,
            limit=200,
        )
        out[i] = max(val, 0.0)
    return out


def compute_Pemu_grid(
    phi: HODParams,
    M_grid: np.ndarray,
    z_grid: np.ndarray,
    B: BCache,
    **quad_kwargs,
) -> np.ndarray:
    """Evaluate P_emu on the full (M, z) grid. Returns (n_M, n_z, n_bins)."""
    out = np.empty((M_grid.size, z_grid.size, B.n_bins), dtype=float)
    for a, M in enumerate(M_grid):
        for b, z in enumerate(z_grid):
            out[a, b] = compute_Pemu_one(phi, float(M), float(z), B, **quad_kwargs)
    return out


__all__ = [
    "BCache",
    "load_B_cache",
    "compute_Pemu_one",
    "compute_Pemu_adaptive",
    "compute_Pemu_grid",
]
