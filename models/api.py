"""Downstream API for the richness-selection kernel emulator.

Typical usage:

    from models.api import RichnessKernelEmulator
    emu = RichnessKernelEmulator.from_checkpoint("models/HOD_cen.pt")
    P = emu(phi)                      # (n_M, n_z, n_bins)
    # ... where phi = np.array([log10_Mmin, log10_M1, alpha, epsilon, sigma_lambda])

For a future "full" centering mode (Eq. eq:split of emulator_project.tex):

    emu = RichnessKernelEmulator.from_checkpoints(
        cen="models/HOD_cen.pt", mis="models/HOD_mis.pt",
    )
    P = emu(phi, f_cen=0.87)

`f_cen` enters analytically, so centering recalibrations do not require
retraining.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from models.network import Emulator, EmulatorSpec


@dataclass
class _Artifact:
    model: Emulator
    M_grid: np.ndarray
    z_grid: np.ndarray
    bin_edges: np.ndarray
    param_order: tuple[str, ...]
    phi_low: np.ndarray
    phi_high: np.ndarray


def _load_artifact(path: str | Path, device: torch.device) -> _Artifact:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    spec = EmulatorSpec(**ckpt["spec"])
    model = Emulator(spec, ckpt["phi_low"], ckpt["phi_high"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    cfg = ckpt["config"]
    M_grid = _grid_from_spec(cfg["M_grid"])
    z_grid = _grid_from_spec(cfg["z_grid"])
    edges = np.asarray(cfg["bin_edges"], dtype=float)
    return _Artifact(
        model=model,
        M_grid=M_grid,
        z_grid=z_grid,
        bin_edges=edges,
        param_order=tuple(ckpt["param_order"]),
        phi_low=np.asarray(ckpt["phi_low"], dtype=np.float32),
        phi_high=np.asarray(ckpt["phi_high"], dtype=np.float32),
    )


def _grid_from_spec(spec: dict) -> np.ndarray:
    lo, hi, n = float(spec["low"]), float(spec["high"]), int(spec["n"])
    if spec.get("spacing", "linear") == "log":
        return np.logspace(np.log10(lo), np.log10(hi), n)
    return np.linspace(lo, hi, n)


class RichnessKernelEmulator:
    """Load trained artifacts and return P_emu(phi) on the fixed (M, z) grid."""

    def __init__(
        self,
        cen: _Artifact,
        mis: _Artifact | None = None,
        device: torch.device | None = None,
    ):
        self.cen = cen
        self.mis = mis
        self.device = device or torch.device("cpu")
        # Sanity: when both are present they must share grid metadata.
        if mis is not None:
            if not np.allclose(cen.M_grid, mis.M_grid):
                raise ValueError("cen and mis artifacts have different M_grid")
            if not np.allclose(cen.z_grid, mis.z_grid):
                raise ValueError("cen and mis artifacts have different z_grid")
            if not np.allclose(cen.bin_edges, mis.bin_edges, equal_nan=True):
                raise ValueError("cen and mis artifacts have different bin_edges")

    # ---------- constructors ----------

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | None = None) -> "RichnessKernelEmulator":
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        return cls(cen=_load_artifact(path, dev), device=dev)

    @classmethod
    def from_checkpoints(
        cls, cen: str | Path, mis: str | Path, device: str | None = None
    ) -> "RichnessKernelEmulator":
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        return cls(
            cen=_load_artifact(cen, dev),
            mis=_load_artifact(mis, dev),
            device=dev,
        )

    # ---------- public properties ----------

    @property
    def M_grid(self) -> np.ndarray:
        return self.cen.M_grid

    @property
    def z_grid(self) -> np.ndarray:
        return self.cen.z_grid

    @property
    def bin_edges(self) -> np.ndarray:
        return self.cen.bin_edges

    @property
    def param_order(self) -> tuple[str, ...]:
        return self.cen.param_order

    # ---------- inference ----------

    def __call__(
        self,
        phi: np.ndarray | Sequence[float],
        f_cen: float | None = None,
    ) -> np.ndarray:
        """Evaluate P_emu at phi. Returns (n_M, n_z, n_bins) numpy array.

        Batched input: phi of shape (..., d) returns (..., n_M, n_z, n_bins).

        Parameters
        ----------
        phi   : (d,) or (N, d) array matching self.param_order.
        f_cen : required only when both `cen` and `mis` artifacts are loaded;
                combines them via P = f_cen * P_cen + (1 - f_cen) * P_mis.
        """
        phi_arr = np.atleast_1d(np.asarray(phi, dtype=np.float32))
        squeeze = phi_arr.ndim == 1
        if squeeze:
            phi_arr = phi_arr[None, :]
        if phi_arr.shape[-1] != len(self.param_order):
            raise ValueError(
                f"phi last dim = {phi_arr.shape[-1]} but param_order has {len(self.param_order)}"
            )

        # Bounds check (soft, just warn-via-clip).
        lo = self.cen.phi_low
        hi = self.cen.phi_high
        phi_arr = np.clip(phi_arr, lo, hi)

        with torch.no_grad():
            t = torch.from_numpy(phi_arr).to(self.device)
            P_cen = self.cen.model(t).cpu().numpy()

        if self.mis is None:
            P = P_cen
        else:
            if f_cen is None:
                raise ValueError("f_cen is required when both cen and mis artifacts are loaded")
            with torch.no_grad():
                P_mis = self.mis.model(t).cpu().numpy()
            P = float(f_cen) * P_cen + (1.0 - float(f_cen)) * P_mis

        if squeeze:
            P = P[0]
        return P


__all__ = ["RichnessKernelEmulator"]
