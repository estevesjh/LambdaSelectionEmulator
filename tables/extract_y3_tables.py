"""One-shot: parse the Y3 CUDA projection-kernel tables into JSON.

Source of truth: /Users/esteves/Documents/Projetos/y3_cluster_cpp/src/models/lc_lt_t.cuh
(CUDA header; the .cc sibling is identical for our purposes).

Only fprj, tau, lt_bins, zt_bins are on the pass-1 critical path. We also pull
mu/sigma/fmsk for completeness (not used by the simplified kernel Eq. 9 in
emulator_project.tex).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# The CUDA-pipeline arrays (jack namespace) live in lc_lt_t.cu. The .cc sibling
# has the same values but with extra lt_max/zt_max guard entries appended; the
# .cu version is clean 22x5 without guards, which is what we want.
Y3_SRC = Path(
    "/Users/esteves/Documents/Projetos/y3_cluster_cpp/src/models/lc_lt_t.cu"
)
OUT_PATH = Path(__file__).resolve().parent / "y3_lc_lt.json"


# Matches both `std::array<double, N> const name = {...}` and
# `std::array<double, N> constexpr name = {...}`.
_ARRAY_RE = re.compile(
    r"std::array<double,\s*\d+>\s+(?:const|constexpr)\s+(\w+)\s*=\s*\{([^}]*)\}",
    re.DOTALL,
)


def _parse_array(name: str, text: str) -> list[float]:
    match = next(
        (m for m in _ARRAY_RE.finditer(text) if m.group(1) == name),
        None,
    )
    if match is None:
        raise KeyError(f"array {name!r} not found in source")
    body = match.group(2)
    return [float(tok) for tok in body.split(",") if tok.strip()]


def extract() -> dict:
    text = Y3_SRC.read_text()

    zt_bins = _parse_array("zt_bins", text)
    lt_bins = _parse_array("lt_bins", text)
    fprj = _parse_array("fprj_arr", text)
    tau = _parse_array("tau_arr", text)
    mu = _parse_array("mu_arr", text)
    sigma = _parse_array("sigma_arr", text)
    fmsk = _parse_array("fmsk_arr", text)

    n_lt = len(lt_bins)
    n_z = len(zt_bins)
    # In the .cuh the bins exclude the upper-bound guards; the arrays are sized
    # exactly (n_lt * n_z), laid out with z as the slow axis (row-major over z):
    #   arr[i_z * n_lt + i_lt]
    # matching jack::make_Interp2D_aux signature (xs = lt_bins, ys = zt_bins, zs).
    expected = n_lt * n_z
    for name, arr in [("fprj", fprj), ("tau", tau), ("mu", mu), ("sigma", sigma),
                      ("fmsk", fmsk)]:
        if len(arr) != expected:
            raise ValueError(
                f"{name}: got {len(arr)} values, expected {expected} = {n_lt} * {n_z}"
            )

    return {
        "source": str(Y3_SRC),
        "layout": "row-major with z as slow axis: arr[i_z * n_lt + i_lt]",
        "lt_bins": lt_bins,  # 22 nodes (last CUDA guard "lt_max" is not included here)
        "zt_bins": zt_bins,  # 5 nodes
        "n_lt": n_lt,
        "n_z": n_z,
        "fprj_arr": fprj,
        "tau_arr": tau,
        "mu_arr": mu,
        "sigma_arr": sigma,
        "fmsk_arr": fmsk,
    }


def main() -> None:
    data = extract()
    OUT_PATH.write_text(json.dumps(data, indent=2))
    print(f"wrote {OUT_PATH}  ({data['n_lt']} x {data['n_z']} grid)")


if __name__ == "__main__":
    main()
