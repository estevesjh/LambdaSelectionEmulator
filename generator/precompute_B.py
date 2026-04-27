"""Precompute B_i(ltrue, z) on a dense grid; cache to HDF5.

See emulator_project.tex §8 "Pre-stage (runs once per MOR-independent setup)".
For the centered case B_i is closed-form (Eq. eq:Bi_closed) so this is fast.

Usage:
    emu-precompute --config config/hod_cen.yaml --out data/B_tables.h5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import yaml

from kernels.projection import B_i_centered


def _build_grid(spec: dict) -> np.ndarray:
    lo = float(spec["low"])
    hi = float(spec["high"])
    n = int(spec["n"])
    if spec.get("spacing", "linear") == "log":
        return np.logspace(np.log10(lo), np.log10(hi), n)
    return np.linspace(lo, hi, n)


def precompute(config_path: str | Path, out_path: str | Path) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    pre = cfg["precompute_grid"]
    ltrue = _build_grid(pre["ltrue"])  # (n_lt,)
    z = _build_grid(pre["z"])          # (n_z,)
    edges = np.asarray(cfg["bin_edges"], dtype=float)  # (n_bins+1,)

    # Broadcast: result shape (n_lt, n_z, n_bins).
    LT, Z = np.meshgrid(ltrue, z, indexing="ij")  # (n_lt, n_z)
    B = B_i_centered(LT, Z, edges)  # (n_lt, n_z, n_bins)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as h5:
        h5.create_dataset("ltrue", data=ltrue)
        h5.create_dataset("z", data=z)
        h5.create_dataset("bin_edges", data=np.where(np.isinf(edges), -1.0, edges))
        h5.create_dataset(
            "B_cen",
            data=B,
            chunks=(ltrue.size, z.size, B.shape[-1]),
            compression="gzip",
            compression_opts=4,
        )
        h5.attrs["config"] = json.dumps(cfg)
        h5.attrs["n_lt"] = ltrue.size
        h5.attrs["n_z"] = z.size
        h5.attrs["n_bins"] = B.shape[-1]

    # Self-check: with [0, L_1, ..., L_N-1, inf] bin list, sum_i B_i = 1 for
    # all (ltrue, z). Build the extended list and re-evaluate on a subgrid.
    extended = np.concatenate([[0.0], edges])
    check = B_i_centered(LT[::20, ::5], Z[::20, ::5], extended)
    total = check.sum(axis=-1)
    deficit = np.max(np.abs(total - 1.0))
    if deficit > 1e-10:
        raise RuntimeError(
            f"Normalization self-check failed: max |sum B_i - 1| = {deficit:g}"
        )

    return {
        "out_path": str(out_path),
        "n_lt": int(ltrue.size),
        "n_z": int(z.size),
        "n_bins": int(B.shape[-1]),
        "B_min": float(B.min()),
        "B_max": float(B.max()),
        "norm_deficit": float(deficit),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Precompute B_i(ltrue, z) table.")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    info = precompute(args.config, args.out)
    for k, v in info.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
