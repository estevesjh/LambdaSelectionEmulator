"""Projection kernel P(lob | ltrue, z) and its bin integral B_i.

Model: delta + exponential (Costanzi 2026, eq. P_dprj; see
emulator_project.tex §3, Eq. eq:Plob_ltr):

    P(lob | ltrue, z) = (1 - fprj) * delta(lob - ltrue)
                      + fprj * tau * exp(-tau (lob - ltrue)) * Theta(lob - ltrue)

The (fprj, tau) calibration is the DES Y3 CUDA pipeline
(y3_cluster_cpp/src/models/lc_lt_t.cu, `jack` namespace) on a 22 x 5
(ltrue, z) grid extracted into tables/y3_lc_lt.json.

B_i(ltrue, z) integrates the above over the richness bin
[lambda_i^L, lambda_i^U) in closed form (Eq. eq:Bi_closed):

    B_i = (1 - fprj) * 1[ltrue in bin]
        + fprj * ( exp(-tau * max(0, LambdaL - ltrue))
                 - exp(-tau * max(0, LambdaU - ltrue)) )
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

_JSON_PATH = Path(__file__).resolve().parent.parent / "tables" / "y3_lc_lt.json"


def _load_tables() -> dict:
    with _JSON_PATH.open() as f:
        return json.load(f)


def _build_interp(arr_key: str) -> RegularGridInterpolator:
    data = _load_tables()
    lt = np.asarray(data["lt_bins"], dtype=float)  # shape (n_lt,)
    zt = np.asarray(data["zt_bins"], dtype=float)  # shape (n_z,)
    flat = np.asarray(data[arr_key], dtype=float)
    # Layout documented in tables/extract_y3_tables.py:
    #     arr[i_z * n_lt + i_lt]  -> reshape to (n_z, n_lt), transpose to (n_lt, n_z)
    grid = flat.reshape(len(zt), len(lt)).T  # (n_lt, n_z)
    # Mirror the Y3 Interp2D::clamp behaviour: clamp inputs to grid bounds
    # rather than extrapolating. We achieve this by using
    # bounds_error=False and relying on the call-site clipping below.
    return RegularGridInterpolator(
        (lt, zt),
        grid,
        method="linear",
        bounds_error=False,
        fill_value=None,  # linear extrapolation; we clip inputs before calling
    )


@lru_cache(maxsize=None)
def _fprj_interp() -> RegularGridInterpolator:
    return _build_interp("fprj_arr")


@lru_cache(maxsize=None)
def _tau_interp() -> RegularGridInterpolator:
    return _build_interp("tau_arr")


def _grid_bounds() -> tuple[tuple[float, float], tuple[float, float]]:
    data = _load_tables()
    lt = data["lt_bins"]
    zt = data["zt_bins"]
    return (lt[0], lt[-1]), (zt[0], zt[-1])


def _clamp_inputs(ltrue: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    (lt_lo, lt_hi), (z_lo, z_hi) = _grid_bounds()
    lt_c = np.clip(ltrue, lt_lo, lt_hi)
    z_c = np.clip(z, z_lo, z_hi)
    return lt_c, z_c


def fprj(ltrue: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
    """Projection fraction fprj(ltrue, z). Clamps to the Y3 grid bounds."""
    ltrue = np.asarray(ltrue, dtype=float)
    z = np.asarray(z, dtype=float)
    lt_c, z_c = _clamp_inputs(ltrue, z)
    pts = np.stack(np.broadcast_arrays(lt_c, z_c), axis=-1)
    out = _fprj_interp()(pts)
    # Interp2D::clamp also clamps the output to [0, 1] implicitly via the
    # tabulated data range; we enforce it explicitly because linear
    # interpolation between grid nodes can undershoot slightly.
    return np.clip(out, 0.0, 1.0)


def tau(ltrue: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
    """Exponential slope tau(ltrue, z). Clamps to the Y3 grid bounds."""
    ltrue = np.asarray(ltrue, dtype=float)
    z = np.asarray(z, dtype=float)
    lt_c, z_c = _clamp_inputs(ltrue, z)
    pts = np.stack(np.broadcast_arrays(lt_c, z_c), axis=-1)
    out = _tau_interp()(pts)
    return np.maximum(out, 1e-8)


def bin_edges_to_LU(bin_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split bin_edges = [L0, L1, ..., LN] into (lower, upper) pairs."""
    edges = np.asarray(bin_edges, dtype=float)
    return edges[:-1], edges[1:]


def B_i_centered(
    ltrue: np.ndarray,
    z: np.ndarray,
    bin_edges: np.ndarray,
) -> np.ndarray:
    """Closed-form B_i(ltrue, z) for the delta+exponential projection kernel.

    Parameters
    ----------
    ltrue : array of shape (...,)
    z     : array of shape (...,)  (broadcastable with ltrue)
    bin_edges : 1D array of length (n_bins + 1), e.g. [20, 30, 45, 60, inf].
                Infinity is allowed on the last upper edge.

    Returns
    -------
    B : array of shape (..., n_bins)
    """
    ltrue = np.asarray(ltrue, dtype=float)
    z = np.asarray(z, dtype=float)

    fp = fprj(ltrue, z)      # shape (...,)
    tt = tau(ltrue, z)       # shape (...,)

    L, U = bin_edges_to_LU(bin_edges)              # each shape (n_bins,)
    L = L[(None,) * ltrue.ndim + (slice(None),)]   # (..., n_bins) after broadcast
    U = U[(None,) * ltrue.ndim + (slice(None),)]

    lt = ltrue[..., None]  # (..., 1)
    fp_b = fp[..., None]
    tt_b = tt[..., None]

    # Indicator: ltrue in [L, U)
    indicator = ((lt >= L) & (lt < U)).astype(float)

    # Exponential-tail terms. np.expm1-style to keep precision.
    # For U = inf, exp(-tau * (inf - ltrue)) = 0 identically.
    dL = np.maximum(0.0, L - lt)
    dU = np.maximum(0.0, U - lt)  # inf - lt = inf; safe to pass through np.exp
    with np.errstate(over="ignore"):
        expL = np.exp(-tt_b * dL)
        expU = np.where(np.isinf(U), 0.0, np.exp(-tt_b * dU))

    return (1.0 - fp_b) * indicator + fp_b * (expL - expU)


__all__ = [
    "fprj",
    "tau",
    "bin_edges_to_LU",
    "B_i_centered",
]
