"""Convert MoBPS-generated CSVs to our standard .npz format.

Input:
  mobps/<name>_geno.csv  -- n x m dosage matrix (0/1/2), no header
  mobps/<name>_meta.csv  -- id, sex (1=male, 2=female), tbv columns

Output:
  data/<name>.npz with keys: ids, sex (1=sire, 0=dam), mu, G,
                             allele_freq, vanraden_denom, n_snps

VanRaden 1 G computation matches load_qtlmas2010.py (same formula).
"""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MOBPS_DIR = ROOT / "mobps"
DATA_DIR = ROOT / "data"


def compute_G_vanraden1(X):
    n = X.shape[0]
    Xf = X.astype(np.float64, copy=False)
    p = Xf.sum(axis=0) / (n * 2.0)
    Z = Xf - 2.0 * p
    denom = 2.0 * float(np.sum(p * (1.0 - p)))
    G = (Z @ Z.T) / denom
    return G, p, denom


def load(name):
    geno_path = MOBPS_DIR / f"{name}_geno.csv"
    meta_path = MOBPS_DIR / f"{name}_meta.csv"
    print(f"loading {geno_path.name}")
    t0 = time.time()
    X = pd.read_csv(geno_path, header=None, dtype=np.int8).to_numpy()
    print(f"  shape={X.shape}  in {time.time()-t0:.1f}s")
    print(f"loading {meta_path.name}")
    meta = pd.read_csv(meta_path)
    ids = meta["id"].astype(int).to_numpy()
    # MoBPS sex codes: 1 = male, 2 = female. Our convention: 1 = sire, 0 = dam.
    sex = (meta["sex"].astype(int).to_numpy() == 1).astype(int)
    mu = meta["tbv"].astype(float).to_numpy()
    return X, ids, sex, mu


def main(name="mobps_small"):
    DATA_DIR.mkdir(exist_ok=True)
    X, ids, sex, mu = load(name)
    n, m = X.shape
    print(f"computing VanRaden-1 G ({n} x {n})")
    t0 = time.time()
    G, p, denom = compute_G_vanraden1(X)
    print(f"  G in {time.time()-t0:.1f}s")
    diag = np.diag(G)
    offdiag = G[np.triu_indices(n, k=1)]
    print(f"  G diag mean={diag.mean():.4f}  off-diag mean={offdiag.mean():.4f}  denom={denom:.4f}")

    out = DATA_DIR / f"{name}.npz"
    np.savez_compressed(
        out, ids=ids, sex=sex, mu=mu, G=G,
        allele_freq=p, vanraden_denom=denom, n_snps=m,
    )
    print(f"sires={(sex==1).sum()}  dams={(sex==0).sum()}  pop_mean(mu)={mu.mean():.4f}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "mobps_small"
    main(name)
