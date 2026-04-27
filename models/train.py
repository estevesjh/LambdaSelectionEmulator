"""Train the HOD-cen emulator.

Per emulator_project.tex §7: AdamW, cosine-decay lr, 200 epochs, batch 256.
Trains on probabilities (sigmoid output) with MSE loss in probability space.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.network import Emulator, EmulatorSpec


def _load_split(h5, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    phi = torch.from_numpy(np.asarray(h5[split]["phi"], dtype=np.float32))
    P = torch.from_numpy(np.asarray(h5[split]["P"], dtype=np.float32))
    return phi, P


def _rel_error(P_pred: np.ndarray, P_true: np.ndarray, floor: float = 1e-4) -> np.ndarray:
    """Per-bin relative error with a floor to suppress near-zero bin noise.

    A floor of 1e-4 treats any bin with truth below 1e-4 as "operationally
    zero" -- we only care about the emulator in the 1e-3 .. 1 range.
    """
    return np.abs(P_pred - P_true) / np.maximum(np.abs(P_true), floor)


def train(
    data_path: str | Path,
    out_path: str | Path,
    hidden: int = 256,
    n_layers: int = 5,
    activation: str = "silu",
    lr: float = 3e-4,
    weight_decay: float = 1e-5,
    epochs: int = 200,
    batch_size: int = 256,
    device: str | None = None,
    # --- new knobs (A, C, D) ---
    loss_type: str = "logit_mse",   # "logit_mse" | "log_mse"
    sum_penalty: float = 0.0,       # weight on ReLU(sum - 1)^2
    warm_restart_T: int = 0,        # 0 -> plain cosine; otherwise CosineWarmRestarts T_0
) -> dict:
    data_path = Path(data_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Default: CUDA if available, else CPU. MPS is intentionally avoided
    # because it silently produces NaNs with AdamW + grad-clip at this model
    # size on some PyTorch versions. Set device='mps' explicitly to opt in.
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    device_t = torch.device(device)

    with h5py.File(data_path, "r") as h5:
        phi_tr, P_tr = _load_split(h5, "train")
        phi_va, P_va = _load_split(h5, "val")
        cfg = json.loads(h5.attrs["config"])
        param_order = json.loads(h5.attrs["param_order"])

    low = np.array([cfg["prior"][k]["low"] for k in param_order], dtype=np.float32)
    high = np.array([cfg["prior"][k]["high"] for k in param_order], dtype=np.float32)

    spec = EmulatorSpec(
        input_dim=phi_tr.shape[1],
        n_M=P_tr.shape[1],
        n_z=P_tr.shape[2],
        n_bins=P_tr.shape[3],
        hidden=hidden,
        n_layers=n_layers,
        activation=activation,
    )
    model = Emulator(spec, low, high).to(device_t)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if warm_restart_T > 0:
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt, T_0=warm_restart_T, T_mult=2
        )
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mse = nn.MSELoss()

    # Build training targets per the selected loss:
    # - "logit_mse": target = logit(P) = log(P/(1-P)), clipped.
    # - "log_mse"  : target = log10(P + LOG_EPS). Directly controls relative
    #               error in P-space by compressing the 1e-10..1 range into
    #               -10..0.  Gradient ~ 1/P -> bigger push on small P.
    LOGIT_EPS = 1e-8
    LOG_EPS = 1e-6
    if loss_type == "logit_mse":
        P_clip_tr = torch.clamp(P_tr, LOGIT_EPS, 1.0 - LOGIT_EPS)
        target_tr = torch.log(P_clip_tr) - torch.log(1.0 - P_clip_tr)
        P_clip_va = torch.clamp(P_va, LOGIT_EPS, 1.0 - LOGIT_EPS)
        target_va = torch.log(P_clip_va) - torch.log(1.0 - P_clip_va)
    elif loss_type == "log_mse":
        target_tr = torch.log10(P_tr + LOG_EPS)
        target_va = torch.log10(P_va + LOG_EPS)
    else:
        raise ValueError(f"unknown loss_type={loss_type!r}")

    dl_tr = DataLoader(
        TensorDataset(phi_tr, target_tr),
        batch_size=batch_size,
        shuffle=True, drop_last=False,
    )

    def pred_P_and_target(model, phi_batch):
        """Return (prediction in target space, P in [0,1])."""
        logits = model.logits(phi_batch)
        if loss_type == "logit_mse":
            pred_target = logits
            P_pred = torch.sigmoid(logits)
        else:  # log_mse: predict log10(P), recover P via sigmoid head used as 10**(...) cap
            # Network head outputs logits; P = sigmoid(logits) as before, so the
            # target we minimize is log10(sigmoid(logits) + LOG_EPS). This keeps
            # the P in [0,1] via sigmoid and lets the log transform shape gradients.
            P_pred = torch.sigmoid(logits)
            pred_target = torch.log10(P_pred + LOG_EPS)
        return pred_target, P_pred

    t0 = time.time()
    best_val = float("inf")
    history: list[dict] = []
    for epoch in range(epochs):
        model.train()
        loss_acc = 0.0
        n = 0
        for phi_b, tgt_b in dl_tr:
            phi_b = phi_b.to(device_t, non_blocking=True)
            tgt_b = tgt_b.to(device_t, non_blocking=True)
            pred_target, P_pred = pred_P_and_target(model, phi_b)
            loss = mse(pred_target, tgt_b)
            if sum_penalty > 0.0:
                # Sum over the bin axis (last dim); penalize if > 1.
                excess = torch.relu(P_pred.sum(dim=-1) - 1.0)
                loss = loss + sum_penalty * (excess ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            loss_acc += loss.item() * phi_b.shape[0]
            n += phi_b.shape[0]
        sched.step()
        train_mse = loss_acc / n

        model.eval()
        with torch.no_grad():
            phi_v = phi_va.to(device_t)
            _, P_v = pred_P_and_target(model, phi_v)
            pred_v = P_v.cpu().numpy()
            # Report val loss in the same target space used for training.
            pred_target_v, _ = pred_P_and_target(model, phi_v)
            val_mse_report = mse(pred_target_v, target_va.to(device_t)).item()
        rel = _rel_error(pred_v, P_va.numpy())
        med_rel = float(np.median(rel))
        p99 = float(np.percentile(rel, 99))
        val_mse = val_mse_report

        history.append({"epoch": epoch, "train_mse": train_mse,
                        "val_mse": val_mse, "median_rel": med_rel, "p99_rel": p99})
        if val_mse < best_val:
            best_val = val_mse
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "spec": spec.__dict__,
                    "phi_low": low,
                    "phi_high": high,
                    "param_order": param_order,
                    "config": cfg,
                    "epoch": epoch,
                },
                out_path,
            )
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(
                f"[{epoch:4d}/{epochs}] train_mse={train_mse:.3e}  "
                f"val_mse={val_mse:.3e}  med_rel={med_rel:.2e}  p99_rel={p99:.2e}"
            )

    dt = time.time() - t0
    info = {
        "wall_time_s": round(dt, 1),
        "best_val_mse": best_val,
        "final_med_rel": history[-1]["median_rel"],
        "final_p99_rel": history[-1]["p99_rel"],
        "device": device,
        "out_path": str(out_path),
    }
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Train HOD-cen emulator.")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=5)
    ap.add_argument("--device", default=None, help="cpu | cuda | mps (default: auto)")
    ap.add_argument("--loss", default="logit_mse",
                    choices=["logit_mse", "log_mse"],
                    help="Target-space loss. log_mse focuses on relative P error.")
    ap.add_argument("--sum-penalty", type=float, default=0.0,
                    help="Weight on ReLU(sum_i P_i - 1)^2 soft penalty.")
    ap.add_argument("--warm-restart-T", type=int, default=0,
                    help="If >0, use CosineAnnealingWarmRestarts with this T_0.")
    args = ap.parse_args()
    info = train(
        args.data, args.out,
        hidden=args.hidden, n_layers=args.n_layers,
        lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
        device=args.device,
        loss_type=args.loss,
        sum_penalty=args.sum_penalty,
        warm_restart_T=args.warm_restart_T,
    )
    for k, v in info.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
