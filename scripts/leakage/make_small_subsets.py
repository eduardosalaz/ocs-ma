"""Small candidate sets drawn from the PIC line (round 5, experiment 4).

Draws 25 sires and 75 dams at random from data/pic_t5.npz for each seed and writes
data/pic_sub_s<seed>.npz with the same fields. G is re-centred on the subsample
(J G J, J = I - 11'/n), which is the VanRaden matrix the subsample's own allele
frequencies would give up to the scaling denominator; the full line's denominator is
kept. Breeding values are kept as they are.

Usage:
    python scripts/leakage/make_small_subsets.py 42 7 101 202 303
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
z = np.load(ROOT / "data" / "pic_t5.npz")
for seed in [int(s) for s in sys.argv[1:]]:
    rng = np.random.default_rng(seed)
    sires = rng.choice(np.nonzero(z["sex"] == 1)[0], 25, replace=False)
    dams = rng.choice(np.nonzero(z["sex"] == 0)[0], 75, replace=False)
    k = np.sort(np.concatenate([sires, dams]))
    G = z["G"][np.ix_(k, k)]
    J = np.eye(len(k)) - 1.0 / len(k)
    G = J @ G @ J
    G = 0.5 * (G + G.T)
    out = ROOT / "data" / f"pic_sub_s{seed}.npz"
    np.savez(out, ids=z["ids"][k], sex=z["sex"][k], mu=z["mu"][k], G=G, allele_freq=z["allele_freq"],
             vanraden_denom=z["vanraden_denom"], n_snps=z["n_snps"])
    print(f"saved -> {out}  (25 sires, 75 dams, mean diag G {np.diag(G).mean():.3f})")
