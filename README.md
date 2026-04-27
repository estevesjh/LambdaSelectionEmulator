# LambdaSelectionEmulator

Neural-network emulator for the richness-selection kernel
$\mathcal{P}_i(M, z; \phi) \equiv P(\lambda^{\rm ob} \in \Delta\lambda_i \mid M, z, \phi)$
used in the DES cluster-abundance forward model.

The kernel is the bottleneck of the forward model: it requires a nested
integral over observed, centered, and true richness and over the
mis-centering offset, evaluated on a dense $(M, z)$ grid for every draw
of the mass–observable-relation (MOR) parameters $\phi$. This package
pre-computes the $\phi$-independent factor $B_i(\lambda^{\rm true}, z)$
in closed form, reduces each training target to a single 1-D adaptive
quadrature over $\lambda^{\rm true}$, generates ground-truth tensors on
a Latin-Hypercube grid of $\phi$, and trains an MLP emulator.

Full design document: [`docs/emulator_project.pdf`](docs/emulator_project.pdf)
([source](docs/emulator_project.tex)).

## Current scope (first pass)

- **MOR**: HOD (Costanzi 2019/2026). Log-normal (Costanzi 2021) is deferred.
- **Centering**: centered kernel only (closed-form $B_i$). Mis-centered deferred.
- **Projection kernel, miscentering, photo-$z$**: frozen to the DES Y3 CUDA
  calibration extracted from
  [`y3_cluster_cpp`](https://bitbucket.org/mpaterno/y3_cluster_cpp/),
  plus the Kelly 2023 centering fit.

## Install

```bash
git clone https://github.com/estevesjh/LambdaSelectionEmulator.git
cd LambdaSelectionEmulator
pip install -e .
```

## End-to-end pipeline

```bash
# 1. Extract the DES Y3 CUDA projection tables (fprj, tau) to JSON.
#    One-shot: reads y3_cluster_cpp/src/models/lc_lt_t.cu.
python tables/extract_y3_tables.py

# 2. Precompute B_i(ltrue, z) on a dense grid.
emu-precompute    --config config/hod_cen.yaml --out data/B_tables.h5

# 3. Build the training dataset. Parallel joblib; ~1.5 h on 6 cores
#    for the default (20 k train + 2 k val).
emu-build-dataset --config config/hod_cen.yaml --B data/B_tables.h5 --out data/HOD_cen.h5

# 4. Train the MLP emulator.
emu-train         --data   data/HOD_cen.h5   --out models/HOD_cen.pt

# 5. Validate. See notebooks/emulator_demo.ipynb for the quick look
#    and notebooks/validation.ipynb for the per-bin rel-err diagnostic.
jupyter lab notebooks/emulator_demo.ipynb
```

For a quick smoke test use `--smoke-n 200` on Step 3 and `--epochs 30`
on Step 4.

## Layout

| path | purpose |
|---|---|
| `kernels/projection.py` | $P(\lambda^{\rm ob}\mid\lambda^{\rm true},z)$ and closed-form $B_i$ |
| `kernels/mor_hod.py`    | HOD $P(\lambda^{\rm true}\mid M,z,\phi)$ (exact + shifted-Poisson) |
| `tables/extract_y3_tables.py` | parse `y3_cluster_cpp` projection tables |
| `generator/sampling.py`      | Latin Hypercube over the prior box |
| `generator/precompute_B.py`  | build $B_i(\lambda^{\rm true},z)$ cache |
| `generator/integrator.py`    | fast composite-GL 1-D quadrature |
| `generator/build_dataset.py` | parallel LHS → HDF5 |
| `models/network.py`          | MLP with per-bin sigmoid output |
| `models/train.py`            | training loop (logit-MSE or log-MSE + AdamW + cosine LR) |
| `models/api.py`              | `RichnessKernelEmulator` downstream API |
| `notebooks/emulator_demo.ipynb`    | two-panel demo: data vs emulator |
| `notebooks/validation.ipynb`       | per-bin rel-err validation |
| `notebooks/generator_walkthrough.ipynb` | section-by-section tour of the pipeline |
| `docs/`                      | design document (`.tex` + compiled `.pdf`) |
| `tests/`                     | unit + integration tests (run with `pytest`) |

Runtime artifacts (`data/`, `logs/`, trained `models/*.pt`) are **not**
committed; the pipeline regenerates them from the config.

## Downstream use

```python
from models.api import RichnessKernelEmulator
import numpy as np

emu = RichnessKernelEmulator.from_checkpoint("models/HOD_cen.pt", device="cpu")
phi = np.array([11.4, 12.7, 0.86, 0.28, 0.18])  # (log10 Mmin, log10 M1, alpha, epsilon, sigma_lambda)
P = emu(phi)   # shape (n_M, n_z, 4)
```

Once the mis-centered artifact is trained (future pass):

```python
emu = RichnessKernelEmulator.from_checkpoints(
    cen="models/HOD_cen.pt", mis="models/HOD_mis.pt",
)
P_full = emu(phi, f_cen=0.87)   # analytic f_cen split, eq. (14) of the doc
```

## Tests

```bash
KMP_DUPLICATE_LIB_OK=TRUE pytest tests/
```

All unit tests run in <10 s without requiring the full dataset. The API
smoke test builds its own tiny dataset and trains a small model inline.

## Citation

If you use this emulator, please cite the design document at
`docs/emulator_project.pdf`.

## License

MIT. See [`LICENSE`](LICENSE).
