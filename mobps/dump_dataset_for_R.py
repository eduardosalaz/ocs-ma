"""Dump a dataset .npz (G + meta) to CSVs for R / optiSel.

Usage:
    python MoBPS/dump_dataset_for_R.py qtlmas2010
    python MoBPS/dump_dataset_for_R.py mobps_small

Writes:
    mobps/<name>_for_R/G.csv      n x n VanRaden-1 G (no header)
    mobps/<name>_for_R/meta.csv   id, sex, mu (with header)
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main(name="qtlmas2010"):
    npz = ROOT / "data" / f"{name}.npz"
    out = ROOT / "mobps" / f"{name}_for_R"
    out.mkdir(exist_ok=True, parents=True)

    print(f"loading {npz.name}")
    d = np.load(npz)
    G, mu, sex, ids = d["G"], d["mu"], d["sex"], d["ids"]
    print(f"  n={len(ids)}  G shape={G.shape}")

    g_path = out / "G.csv"
    m_path = out / "meta.csv"

    print(f"writing G ({G.shape[0]} x {G.shape[1]}) -> {g_path.name}")
    np.savetxt(g_path, G, delimiter=",", fmt="%.8f")

    print(f"writing meta -> {m_path.name}")
    pd.DataFrame({"id": ids.astype(int), "sex": sex.astype(int),
                  "mu": mu}).to_csv(m_path, index=False)

    print(f"done -> {out}")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "qtlmas2010"
    main(name)
