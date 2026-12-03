"""Load QTLMAS2010 and build the genomic relationship matrix.

Mirrors GOCSMA (Waldmann 2025, GOCSMAQTLMAS.jl) so our F1 baseline reproduces
its published numbers. Note: the GOCSMA-bundled QTLMAS2010gen.zip contains
9,723 SNPs (a QC subset of the 10,031 markers in qtlmas2010/data/genotypes.txt).
We use the GOCSMA file directly to avoid drift.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GENO_TXT = ROOT / "data" / "QTLMAS2010gen.txt"      # unzipped from GOCSMA/QTLMAS2010gen.zip
TBV_TXT = ROOT / "GOCSMA" / "tbv.txt"               # GOCSMA-formatted (csv, no header)
OUT_NPZ = ROOT / "data" / "qtlmas2010.npz"


def load_genotypes(path: Path = GENO_TXT) -> np.ndarray:
    """Return n x m int8 dosage matrix (rows=individuals, cols=SNPs)."""
    return pd.read_csv(path, header=None, dtype=np.int8).to_numpy()


def load_tbv(path: Path = TBV_TXT) -> dict:
    """Parse GOCSMA's tbv.txt. col1=id, col2=sex(1=male,0=female), col5=TBV_Q."""
    df = pd.read_csv(path, header=None)
    return {
        "ids": df.iloc[:, 0].astype(int).to_numpy(),
        "sex": df.iloc[:, 1].astype(int).to_numpy(),
        "tbv_q": df.iloc[:, 4].astype(float).to_numpy(),
    }


def compute_G_vanraden1(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """G = ZZ' / (2 sum p(1-p)), with Z = (X-1) - 2(p-0.5) = X - 2p.

    Mirrors GOCSMAQTLMAS.jl lines 19-23. Returns (G, allele_freq, denom).
    """
    n = X.shape[0]
    Xf = X.astype(np.float64, copy=False)
    p = Xf.sum(axis=0) / (n * 2.0)
    Z = Xf - 2.0 * p
    denom = 2.0 * float(np.sum(p * (1.0 - p)))
    G = (Z @ Z.T) / denom
    return G, p, denom


def build(save: bool = True) -> dict:
    X = load_genotypes()
    tbv = load_tbv()
    assert X.shape[0] == len(tbv["ids"]), \
        f"genotype rows ({X.shape[0]}) != tbv rows ({len(tbv['ids'])})"
    G, p, denom = compute_G_vanraden1(X)
    out = {
        "ids": tbv["ids"],
        "sex": tbv["sex"],
        "mu": tbv["tbv_q"],
        "G": G,
        "allele_freq": p,
        "vanraden_denom": denom,
        "n_snps": X.shape[1],
    }
    if save:
        np.savez_compressed(OUT_NPZ, **out)
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    data = build()
    elapsed = time.time() - t0
    n = data["G"].shape[0]
    diag = np.diag(data["G"])
    offdiag = data["G"][np.triu_indices(n, k=1)]
    sires = (data["sex"] == 1).sum()
    dams = (data["sex"] == 0).sum()
    print(f"loaded in {elapsed:.1f}s  ->  {OUT_NPZ}")
    print(f"individuals: n={n}  (sires={sires}, dams={dams})")
    print(f"SNPs:        m={data['n_snps']}")
    print(f"VanRaden denom 2*sum(p*(1-p)) = {data['vanraden_denom']:.4f}")
    print(f"G diag      mean={diag.mean():.4f}  min={diag.min():.4f}  max={diag.max():.4f}")
    print(f"G off-diag  mean={offdiag.mean():.4f}  min={offdiag.min():.4f}  max={offdiag.max():.4f}")
    zero_offdiag = (offdiag == 0.0).sum()
    print(f"G off-diag exact zeros: {zero_offdiag} / {len(offdiag)}  "
          f"({100*zero_offdiag/len(offdiag):.4f}%)")
    print(f"mu (TBV_Q)  mean={data['mu'].mean():.4f}  std={data['mu'].std():.4f}  "
          f"min={data['mu'].min():.4f}  max={data['mu'].max():.4f}")
