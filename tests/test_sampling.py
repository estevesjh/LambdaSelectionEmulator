"""Tests for generator.sampling (Step 4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from generator.sampling import PARAM_ORDER_HOD, lhs_draw, lhs_train_val

CONFIG = Path(__file__).resolve().parent.parent / "config" / "hod_cen.yaml"


def test_lhs_uniform_marginal_coverage() -> None:
    low = np.array([0.0, 0.0])
    high = np.array([1.0, 2.0])
    n = 1000
    phi = lhs_draw(low, high, n, seed=42)
    assert phi.shape == (n, 2)
    # Each column spans (nearly) the full range.
    assert phi[:, 0].min() < 0.01
    assert phi[:, 0].max() > 0.99
    assert phi[:, 1].min() < 0.02
    assert phi[:, 1].max() > 1.98
    # LHS: each column, split into n bins, must have exactly one sample per bin.
    bins = np.linspace(0.0, 1.0, n + 1)
    counts0 = np.histogram(phi[:, 0], bins)[0]
    np.testing.assert_array_equal(counts0, np.ones(n, dtype=int))


def test_lhs_train_val_disjoint_and_shapes() -> None:
    draws = lhs_train_val(CONFIG)
    phi_train = draws["train"]
    phi_val = draws["val"]
    assert draws["param_order"] == PARAM_ORDER_HOD
    assert phi_train.shape[1] == 5
    assert phi_val.shape[1] == 5
    # Disjointness: no row of val equals any row of train.
    # (Different seeds, LHS; collision probability is negligible.)
    train_rows = {tuple(r) for r in phi_train.tolist()}
    val_rows = {tuple(r) for r in phi_val.tolist()}
    assert train_rows.isdisjoint(val_rows)


def test_lhs_respects_config_bounds() -> None:
    draws = lhs_train_val(CONFIG)
    low = draws["low"]
    high = draws["high"]
    for split in ("train", "val"):
        phi = draws[split]
        assert np.all(phi >= low)
        assert np.all(phi < high + 1e-12)
