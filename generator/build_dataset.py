"""Build the (phi, P_emu) training dataset for the HOD-cen emulator.

Per emulator_project.tex §8 "Main loop" and "Write-out".

Usage:
    emu-build-dataset --config config/hod_cen.yaml \
                      --B      data/B_tables.h5    \
                      --out    data/HOD_cen.h5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml
from joblib import Parallel, delayed
from tqdm import tqdm

from generator.integrator import BCache, compute_Pemu_grid, load_B_cache
from generator.sampling import lhs_train_val
from kernels.mor_hod import HODParams


def _build_grid(spec: dict) -> np.ndarray:
    lo = float(spec["low"])
    hi = float(spec["high"])
    n = int(spec["n"])
    if spec.get("spacing", "linear") == "log":
        return np.logspace(np.log10(lo), np.log10(hi), n)
    return np.linspace(lo, hi, n)


def _worker(
    phi_row: np.ndarray,
    M_grid: np.ndarray,
    z_grid: np.ndarray,
    B_path: str,
    integrator_kwargs: dict,
) -> np.ndarray:
    """One LHS draw -> one (n_M, n_z, n_bins) tensor.

    B is loaded lazily inside each worker so joblib can send it via pickle
    without touching the file I/O in the parent.
    """
    B = load_B_cache(B_path)
    phi = HODParams.from_vector(phi_row)
    return compute_Pemu_grid(phi, M_grid, z_grid, B, **integrator_kwargs)


def build_dataset(
    config_path: str | Path,
    B_path: str | Path,
    out_path: str | Path,
    n_jobs: int = -1,
    smoke_n: int | None = None,
) -> dict[str, Any]:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    M_grid = _build_grid(cfg["M_grid"])
    z_grid = _build_grid(cfg["z_grid"])
    bin_edges = np.asarray(cfg["bin_edges"], dtype=float)

    integrator_kwargs = {
        "k_sigmas": tuple(cfg["integrator"].get("k_sigmas", (1.0, 3.0, 6.0))),
        "ltrue_upper": float(cfg["integrator"].get("ltrue_upper", 500.0)),
    }

    draws = lhs_train_val(config_path)
    if smoke_n is not None:
        # Truncate both splits for a smoke test.
        draws["train"] = draws["train"][:smoke_n]
        draws["val"] = draws["val"][: max(1, smoke_n // 4)]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    n_bins = len(bin_edges) - 1
    with h5py.File(out_path, "w") as h5:
        h5.create_dataset("M_grid", data=M_grid)
        h5.create_dataset("z_grid", data=z_grid)
        h5.create_dataset(
            "bin_edges",
            data=np.where(np.isinf(bin_edges), -1.0, bin_edges),
        )
        h5.attrs["config"] = json.dumps(cfg)
        h5.attrs["n_M"] = M_grid.size
        h5.attrs["n_z"] = z_grid.size
        h5.attrs["n_bins"] = n_bins
        h5.attrs["param_order"] = json.dumps(list(draws["param_order"]))

        for split in ("train", "val"):
            phi_arr = draws[split]
            N = phi_arr.shape[0]
            grp = h5.create_group(split)
            grp.create_dataset("phi", data=phi_arr)
            P_dset = grp.create_dataset(
                "P",
                shape=(N, M_grid.size, z_grid.size, n_bins),
                dtype="float32",
                chunks=(min(256, N), M_grid.size, z_grid.size, n_bins),
                compression="gzip",
                compression_opts=4,
            )
            print(f"[{split}] {N} phi -> P shape {P_dset.shape}")

            # joblib doesn't stream results; to bound memory we batch.
            batch = 128
            for start in tqdm(range(0, N, batch), desc=split):
                end = min(N, start + batch)
                results = Parallel(n_jobs=n_jobs, backend="loky")(
                    delayed(_worker)(
                        phi_arr[i],
                        M_grid,
                        z_grid,
                        str(B_path),
                        integrator_kwargs,
                    )
                    for i in range(start, end)
                )
                batch_arr = np.stack(results)
                # Clip tiny numerical overshoots (<1e-6) from the integrator.
                np.clip(batch_arr, 0.0, 1.0, out=batch_arr)
                P_dset[start:end] = batch_arr.astype(np.float32)

    dt = time.time() - t_start
    # Self-check on a small slice.
    with h5py.File(out_path, "r") as h5:
        P_val = h5["val"]["P"][: min(16, h5["val"]["P"].shape[0])]
    sums = P_val.sum(axis=-1)
    info = {
        "out_path": str(out_path),
        "wall_time_s": round(dt, 1),
        "n_train": int(draws["train"].shape[0]),
        "n_val": int(draws["val"].shape[0]),
        "max_sum_over_bins": float(sums.max()),
        "min_P": float(P_val.min()),
        "max_P": float(P_val.max()),
    }
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Build training dataset for HOD-cen.")
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--B", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument(
        "--smoke-n",
        type=int,
        default=None,
        help="If set, use only this many train samples (val gets smoke_n//4).",
    )
    args = ap.parse_args()
    info = build_dataset(
        args.config, args.B, args.out, n_jobs=args.n_jobs, smoke_n=args.smoke_n
    )
    for k, v in info.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
