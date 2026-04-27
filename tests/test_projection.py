"""Tests for kernels.projection (Step 2 of the implementation plan)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kernels.projection import (
    B_i_centered,
    bin_edges_to_LU,
    fprj,
    tau,
)

TABLE = json.loads(
    (Path(__file__).resolve().parent.parent / "tables" / "y3_lc_lt.json").read_text()
)
BINS = np.array([20.0, 30.0, 45.0, 60.0, np.inf])


def test_interp_reproduces_table_nodes() -> None:
    """At (ltrue, z) grid nodes, the interpolator must return the stored values."""
    lt = np.asarray(TABLE["lt_bins"])
    zt = np.asarray(TABLE["zt_bins"])
    fprj_grid = np.asarray(TABLE["fprj_arr"]).reshape(len(zt), len(lt)).T  # (lt, z)
    tau_grid = np.asarray(TABLE["tau_arr"]).reshape(len(zt), len(lt)).T

    LT, ZT = np.meshgrid(lt, zt, indexing="ij")
    got_fprj = fprj(LT, ZT)
    got_tau = tau(LT, ZT)

    # fprj is clipped to [0, 1] in our wrapper; the tables are already in
    # that range, so the comparison should be exact.
    np.testing.assert_allclose(got_fprj, fprj_grid, atol=1e-12, rtol=0)
    # tau has a min-clamp to 1e-8; every tabulated value is above that.
    np.testing.assert_allclose(got_tau, tau_grid, atol=1e-12, rtol=0)


def test_B_i_zero_above_upper_edge() -> None:
    """For ltrue >> upper bin edge, B_i = 0 (no projection tail reaches the bin)."""
    # Pick ltrue = 200 which is above the last finite bin edge (60) and above
    # the Y3 grid max (160). B should be zero for all finite bins, and the
    # overflow bin [60, inf) should absorb all the probability.
    ltrue = np.array([200.0])
    z = np.array([0.25])
    B = B_i_centered(ltrue, z, BINS)  # shape (1, 4)
    # Finite bins (indices 0, 1, 2) must be exactly zero.
    np.testing.assert_allclose(B[..., :3], 0.0, atol=1e-12)
    # Overflow bin must be exactly 1: ltrue > 60, fprj applied -> exponential
    # tail to infinity is the full tail.
    # (1 - fprj) * 1[ltrue in [60, inf)]  (indicator = 1 since ltrue=200)
    # + fprj * (exp(-tau*max(0, 60-200)) - 0)
    # = (1 - fprj) * 1 + fprj * 1 = 1.
    np.testing.assert_allclose(B[..., 3], 1.0, atol=1e-12)


def test_B_i_in_bin_formula() -> None:
    """For ltrue inside a bin, B_i = (1-f) + f*(1 - exp(-tau*(U-ltrue)))."""
    ltrue = np.array([25.0])  # inside bin [20, 30)
    z = np.array([0.2])
    B = B_i_centered(ltrue, z, BINS)
    f = fprj(ltrue, z).item()
    t = tau(ltrue, z).item()
    expected0 = (1.0 - f) + f * (1.0 - np.exp(-t * (30.0 - 25.0)))
    np.testing.assert_allclose(B[0, 0], expected0, rtol=1e-12)


def test_sum_B_le_one_and_normalization_deficit() -> None:
    """Sum over all bins (including the pre-bin [0, 20) tail) must equal 1.

    We extend the bin list with [0, 20) as the underflow bin and check that
    B_0 + B_1 + B_2 + B_3 + B_4 = 1 to machine precision when ltrue < 20.
    """
    ltrue = np.array([5.0, 15.0, 25.0, 50.0, 80.0])
    z = np.full_like(ltrue, 0.25)
    edges_full = np.array([0.0, 20.0, 30.0, 45.0, 60.0, np.inf])
    B = B_i_centered(ltrue, z, edges_full)  # shape (5, 5)
    total = B.sum(axis=-1)
    # Sanity: B_i values are in [0, 1].
    assert np.all(B >= 0.0) and np.all(B <= 1.0)
    # Total should be 1 to machine precision (integrating a PDF over [0, inf)).
    np.testing.assert_allclose(total, 1.0, atol=1e-12)

    # Without the [0, 20) bin, the sum is <=1 and the deficit equals the
    # analytic lob<20 tail: (1-fprj)*1[ltrue in [0,20)] + fprj*(exp(-tau*max(0,0-ltrue)) - exp(-tau*max(0,20-ltrue)))
    B_sample = B_i_centered(ltrue, z, BINS)
    deficit = 1.0 - B_sample.sum(axis=-1)
    assert np.all(deficit >= -1e-12)
    np.testing.assert_allclose(deficit, B[..., 0], atol=1e-12)


def test_bin_edges_to_LU_roundtrip() -> None:
    L, U = bin_edges_to_LU(BINS)
    np.testing.assert_array_equal(L, BINS[:-1])
    np.testing.assert_array_equal(U, BINS[1:])


def test_clamp_outside_grid() -> None:
    """Out-of-grid inputs should clamp (no extrapolation)."""
    # Below the grid.
    f_low = fprj(0.1, 0.25)
    f_edge = fprj(1.0, 0.25)
    np.testing.assert_allclose(f_low, f_edge, atol=1e-12)
    # Above the grid.
    f_hi = fprj(500.0, 0.25)
    f_edge2 = fprj(160.0, 0.25)
    np.testing.assert_allclose(f_hi, f_edge2, atol=1e-12)
