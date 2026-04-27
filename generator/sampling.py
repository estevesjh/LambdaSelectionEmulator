"""Latin Hypercube Sampling over the phi prior box.

See emulator_project.tex §7 "MOR parameter sampling (Latin Hypercube)".
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import yaml
from scipy.stats import qmc


# Order fixed: matches HODParams.to_vector() / .from_vector().
PARAM_ORDER_HOD: tuple[str, ...] = (
    "log10_Mmin",
    "log10_M1",
    "alpha",
    "epsilon",
    "sigma_lambda",
)


def load_prior_box(config_path: str | Path) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Load (low, high, param_order) from a YAML config.

    Only HOD prior is supported in this pass.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    prior = cfg["prior"]
    order = PARAM_ORDER_HOD
    low = np.array([prior[p]["low"] for p in order], dtype=float)
    high = np.array([prior[p]["high"] for p in order], dtype=float)
    return low, high, order


def lhs_draw(
    low: np.ndarray,
    high: np.ndarray,
    n: int,
    seed: int = 0,
) -> np.ndarray:
    """Draw n points in the hyper-rectangle [low, high] via LHS.

    Returns
    -------
    phi : array of shape (n, d) with low <= phi < high on each axis.
    """
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    d = low.shape[0]
    sampler = qmc.LatinHypercube(d=d, seed=seed)
    u = sampler.random(n=n)  # (n, d) in [0, 1)^d
    return qmc.scale(u, low, high)


def lhs_train_val(
    config_path: str | Path,
) -> dict:
    """Return a dict with 'train' and 'val' LHS draws per the config."""
    low, high, order = load_prior_box(config_path)
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    s = cfg["sampling"]
    train = lhs_draw(low, high, s["n_train"], seed=s["seed_train"])
    val = lhs_draw(low, high, s["n_val"], seed=s["seed_val"])
    return {
        "train": train,
        "val": val,
        "param_order": order,
        "low": low,
        "high": high,
    }


__all__ = [
    "PARAM_ORDER_HOD",
    "load_prior_box",
    "lhs_draw",
    "lhs_train_val",
]
