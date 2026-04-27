"""HOD mass-observable relation P(ltrue | M, z, phi).

Model: Costanzi 2019/2026 (emulator_project.tex §2, Option B; eq. RMR):

    lambda_central = 1[M >= Mmin]
    <lambda_sat | M, z> = ((M - Mmin) / (M1 - Mmin))^alpha
                         * ((1 + z) / (1 + z_pivot))^epsilon
    lambda_true = lambda_central + lambda_sat

    lambda_sat ~ Poisson(mu_sat)  convolved with Gaussian scatter
                 of width sigma_lambda * mu_sat.

So P(ltrue | M, z, phi) is a Poisson(mu_sat) shifted by lambda_central
and convolved with a per-component Gaussian:

    P(ltrue | M, z, phi) =
        sum_{k=0}^{inf} Pois(k; mu_sat) *
            Normal(ltrue - lambda_central - k; 0, sigma_lambda * sqrt(mu_sat))

Note: sigma scales with sqrt(mu_sat) (Poisson-Gaussian convolution
of super-Poisson noise with variance sigma_lambda * mu_sat). The
scatter model in the .tex §2 Option B writes this as "a Poisson
convolved with a Gaussian of scatter sigma_lambda * <lambda_sat>".
We interpret this as sigma_G = sigma_lambda * mu_sat (not sqrt),
matching Costanzi 2026 eq. in the paper text.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson

Z_PIVOT_DEFAULT = 0.45


@dataclass(frozen=True)
class HODParams:
    """phi^HOD in physical units."""
    log10_Mmin: float
    log10_M1: float
    alpha: float
    epsilon: float
    sigma_lambda: float

    @classmethod
    def from_vector(cls, phi: np.ndarray) -> "HODParams":
        phi = np.asarray(phi, dtype=float)
        if phi.shape != (5,):
            raise ValueError(f"phi must have shape (5,), got {phi.shape}")
        return cls(*phi.tolist())

    def to_vector(self) -> np.ndarray:
        return np.array(
            [self.log10_Mmin, self.log10_M1, self.alpha, self.epsilon, self.sigma_lambda],
            dtype=float,
        )


def lambda_central(M: np.ndarray, phi: HODParams) -> np.ndarray:
    """Deterministic central occupancy."""
    M = np.asarray(M, dtype=float)
    Mmin = 10.0 ** phi.log10_Mmin
    return (M >= Mmin).astype(float)


def mu_sat(M: np.ndarray, z: np.ndarray, phi: HODParams,
           z_pivot: float = Z_PIVOT_DEFAULT) -> np.ndarray:
    """Mean satellite richness <lambda_sat | M, z>."""
    M = np.asarray(M, dtype=float)
    z = np.asarray(z, dtype=float)
    Mmin = 10.0 ** phi.log10_Mmin
    M1 = 10.0 ** phi.log10_M1
    # Only M > Mmin contributes (denominator requires M1 > Mmin; enforced by
    # the prior box). Clip negative values of (M - Mmin) to zero.
    dM = np.maximum(M - Mmin, 0.0)
    dM1 = M1 - Mmin
    if dM1 <= 0.0:
        raise ValueError(f"M1 ({M1:g}) must exceed Mmin ({Mmin:g})")
    base = dM / dM1
    # Avoid 0**alpha for non-integer alpha hitting warnings; use np.where.
    out = np.where(
        dM > 0.0,
        np.power(base, phi.alpha) * np.power((1.0 + z) / (1.0 + z_pivot), phi.epsilon),
        0.0,
    )
    return out


def _poisson_truncation(mu: float, tol: float = 1e-8) -> tuple[int, int]:
    """Return (k_lo, k_hi) so that sum_{k in [k_lo, k_hi]} Pois(k; mu) >= 1 - tol.

    We take a symmetric window of ~n sigma plus a small constant, then trim
    by cumulative probability.
    """
    mu = max(float(mu), 0.0)
    # Pois(mu) has mean = variance = mu. A 12-sigma window comfortably covers
    # the 1e-8 tail even for small mu, and for large mu we fall back to a
    # sqrt(mu) * n_sigma rule.
    n_sigma = 12.0
    half = max(20.0, n_sigma * np.sqrt(max(mu, 1.0)))
    k_lo = max(0, int(np.floor(mu - half)))
    k_hi = int(np.ceil(mu + half))
    return k_lo, k_hi


def _renorm_factor(lcentral: float, mu: float, sigma: float,
                   ks: np.ndarray, poisson_w: np.ndarray) -> float:
    """Mass of the un-truncated kernel over ltrue in [0, inf)."""
    from scipy.special import erfc
    # For each k, the Gaussian at lcentral + k has mean (lcentral + k); the tail
    # mass on ltrue >= 0 is 1 - Phi((0 - (lcentral + k))/sigma) = Phi((lcentral + k)/sigma)
    # = 0.5 * erfc(-(lcentral + k)/(sigma * sqrt(2))).
    tails = 0.5 * erfc(-(lcentral + ks) / (sigma * np.sqrt(2.0)))
    return float(np.dot(poisson_w, tails))


def P_ltrue_given_Mz(
    ltrue: np.ndarray,
    M: float,
    z: float,
    phi: HODParams,
    z_pivot: float = Z_PIVOT_DEFAULT,
    tol: float = 1e-8,
) -> np.ndarray:
    """Evaluate P(ltrue | M, z, phi) at one (M, z) for an array of ltrue.

    The kernel is truncated to ltrue >= 0 and renormalized so that
    int_0^inf density dltrue = 1 exactly.

    Parameters
    ----------
    ltrue : array of shape (n_lt,)
    M, z  : scalars
    phi   : HODParams
    tol   : truncation tolerance for the Poisson sum.

    Returns
    -------
    density : array of shape (n_lt,), zero for ltrue < 0.
    """
    ltrue = np.asarray(ltrue, dtype=float)
    M = float(M)
    z = float(z)

    lcentral = float(lambda_central(np.array([M]), phi).item())
    mu = float(mu_sat(np.array([M]), np.array([z]), phi, z_pivot=z_pivot).item())

    # If mu_sat -> 0 (M below Mmin or M = Mmin), the satellite contribution
    # collapses to a Poisson(0) = delta(0), i.e. lambda_sat = 0 with probability 1.
    # The kernel then becomes a delta(ltrue - lcentral), which cannot be
    # represented as a density on a continuous grid. We fall back to a
    # very narrow Gaussian to keep the integrator well-defined.
    if mu <= tol:
        eps = 1e-3
        dens = np.exp(-0.5 * ((ltrue - lcentral) / eps) ** 2) / (np.sqrt(2 * np.pi) * eps)
        return np.where(ltrue >= 0.0, dens, 0.0)

    k_lo, k_hi = _poisson_truncation(mu, tol)
    ks = np.arange(k_lo, k_hi + 1)
    poisson_w = poisson.pmf(ks, mu=mu)  # (n_k,)

    # Gaussian scatter: sigma = sigma_lambda * mu  (see docstring above).
    sigma = max(phi.sigma_lambda * mu, 1e-6)

    # density[l] = sum_k Pois(k; mu) * N(ltrue[l] - lcentral - k; 0, sigma)
    delta = ltrue[:, None] - (lcentral + ks[None, :])
    gauss = np.exp(-0.5 * (delta / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
    density = gauss @ poisson_w

    # Truncate to ltrue >= 0 and renormalize.
    Z = _renorm_factor(lcentral, mu, sigma, ks, poisson_w)
    density = np.where(ltrue >= 0.0, density, 0.0) / max(Z, 1e-300)
    return density


def ltrue_mean_std(
    M: float,
    z: float,
    phi: HODParams,
    z_pivot: float = Z_PIVOT_DEFAULT,
) -> tuple[float, float]:
    """Mean and std of ltrue given (M, z, phi). Used by the integrator to
    place break points."""
    lcentral = float(lambda_central(np.array([M]), phi).item())
    mu = float(mu_sat(np.array([M]), np.array([z]), phi, z_pivot=z_pivot).item())
    mean = lcentral + mu
    # Var(ltrue) = Var(Poisson) + Var(Gaussian) = mu + (sigma_lambda * mu)^2
    var = mu + (phi.sigma_lambda * mu) ** 2
    return mean, float(np.sqrt(max(var, 1e-12)))


__all__ = [
    "HODParams",
    "Z_PIVOT_DEFAULT",
    "lambda_central",
    "mu_sat",
    "P_ltrue_given_Mz",
    "ltrue_mean_std",
]
