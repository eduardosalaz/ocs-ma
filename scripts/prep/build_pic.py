"""Cohort from the real PIC nucleus pig data of Cleveland, Hickey and Forni (2012, G3 2:429).

Raw data (not redistributed here): data/pic_cleveland2012/FileS1, unzipped from
https://pmc-oa-opendata.s3.amazonaws.com/PMC3337471.1/supp_2.4.429_FileS1.zip
(md5 2226ff19904e1742ebbcdc2c5edb9040). All choices below are made from the data description and the
pedigree, before any optimisation on this cohort.
  Candidates  genotyped animals whose sex is known because they appear in the
              pedigree as a sire or a dam, at or above the median pedigree depth
              of those animals, so that candidates are the recent half.
  Merit       ebv5, the trait with the highest mean EBV reliability, centred and
              scaled to unit SD over the candidates. The centring removes the
              relative-MIP-gap problem of the MoBPS cohorts, whose objective sits
              about 80 times above the gain.
  Reference G VanRaden 1 on all SNPs polymorphic among the candidates.
Writes data/pic_t5.npz and data/pic_cleveland2012/pic_t5_dosage.npy.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "pic_cleveland2012"


def vanraden1(X):
    X = X.astype(np.float64)
    p = X.mean(axis=0) / 2.0
    Z = X - 2.0 * p
    denom = 2.0 * np.sum(p * (1 - p))
    return (Z @ Z.T) / denom


def depth(ped):
    """Pedigree depth; the file lists parents before offspring."""
    g = {}
    for i, s, d in zip(ped.id, ped.s, ped.d):
        g[i] = 1 + max(g.get(s, -1), g.get(d, -1)) if (s > 0 or d > 0) else 0
    return ped.id.map(g)


def bound_range(G, sex, mu, N, cap_d=3):
    """Lowest attainable mean offspring relationship, and the one the unconstrained plan has."""
    sires, dams = np.where(sex == 1)[0], np.where(sex == 0)[0]
    n_dams = N // cap_d
    best = G[np.ix_(sires, dams)].min(axis=0)
    c_min = np.sort(best)[:n_dams].mean()
    top = dams[np.argsort(-mu[dams])[:n_dams]]
    c_free = G[sires[np.argmax(mu[sires])], top].mean()
    return c_min, c_free


def main():
    ped = pd.read_csv(RAW / "FileS1" / "pedigree.txt")
    ped.columns = ["id", "s", "d"]
    ped["g"] = depth(ped)
    eb = pd.read_csv(RAW / "FileS1" / "ebvs.txt").set_index("Id")
    sires, dams = set(ped.s[ped.s > 0]), set(ped.d[ped.d > 0])
    assert not sires & dams
    known = ped[ped.id.isin(eb.index) & (ped.id.isin(sires) | ped.id.isin(dams))]
    cut = known.g.median()
    cand = known[known.g >= cut]
    ids = cand.id.to_numpy()
    sex = cand.id.isin(sires).to_numpy().astype(np.int64)
    print(f"known sex {len(known)}, median depth {cut}, candidates {len(ids)}: {sex.sum()} sires, {(sex == 0).sum()} dams")

    mu = eb.loc[ids, "ebv5"].to_numpy()
    print(f"ebv5 mean {mu.mean():.3f} sd {mu.std():.3f}, mean reliability {eb.loc[ids, 'acc5'].mean():.3f}")
    mu = (mu - mu.mean()) / mu.std()

    g = pd.read_csv(RAW / "FileS1" / "genotypes.txt", index_col=0, dtype=np.float32, engine="c")
    X = g.loc[ids].to_numpy()
    print("raw", g.shape, "non-integer share among candidates", float(np.mean(X != np.round(X))))
    del g
    poly = X.std(axis=0) > 0
    X = X[:, poly]
    print("polymorphic among candidates", X.shape[1])
    G = vanraden1(X)
    p = X.mean(axis=0) / 2.0
    off = G[np.triu_indices_from(G, 1)]
    print(f"diag mean {np.diag(G).mean():.3f}; offdiag mean {off.mean():.4f} sd {off.std():.4f} min {off.min():.3f} max {off.max():.3f}")
    np.save(RAW / "pic_t5_dosage.npy", X)
    np.savez(ROOT / "data" / "pic_t5.npz", ids=ids, sex=sex, mu=mu, G=G, allele_freq=p,
             vanraden_denom=2.0 * np.sum(p * (1 - p)), n_snps=X.shape[1])
    print("c_min, c_free at N = 150:", bound_range(G, sex, mu, 150))


if __name__ == "__main__":
    main()
