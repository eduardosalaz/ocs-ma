"""Compute G-matrix kinship statistics for each dataset .npz.

Produces a manuscript-ready table at results/kinship_stats.csv with the
quantitative meaning of "low/moderate/high kinship" for each of the
three populations (QTLMAS2010, mobps_field_500, mobps_nucleus_500).

Columns:
  population, n, n_sires, n_dams, n_snps, vanraden_denom,
  diag_mean, diag_std, diag_min, diag_max,
  offdiag_mean, offdiag_std, offdiag_min, offdiag_max,
  offdiag_p05, offdiag_p25, offdiag_p50, offdiag_p75, offdiag_p95,
  share_offdiag_negative, share_offdiag_below_n0p05,
  cross_min, cross_p05, cross_mean
where "cross" = sire-dam block of G (relevant for F2's offspring constraint).
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATASETS = ["qtlmas2010", "mobps_field_500", "mobps_nucleus_500",
                    "mobps_small"]


def stats_for(name):
    npz = ROOT / "data" / f"{name}.npz"
    if not npz.exists():
        return None
    d = np.load(npz)
    sex = d["sex"]
    G = d["G"]
    n = G.shape[0]
    n_s = int((sex == 1).sum())
    n_d = int((sex == 0).sum())

    diag = np.diag(G)
    iu = np.triu_indices(n, k=1)
    offdiag = G[iu]

    sire_idx = np.where(sex == 1)[0]
    dam_idx = np.where(sex == 0)[0]
    cross = G[np.ix_(sire_idx, dam_idx)].ravel()

    row = {
        "population": name,
        "n": n,
        "n_sires": n_s,
        "n_dams": n_d,
        "n_snps": int(d["n_snps"]) if "n_snps" in d.files else None,
        "vanraden_denom": float(d["vanraden_denom"]) if "vanraden_denom" in d.files else None,
        "diag_mean": float(diag.mean()),
        "diag_std": float(diag.std()),
        "diag_min": float(diag.min()),
        "diag_max": float(diag.max()),
        "offdiag_mean": float(offdiag.mean()),
        "offdiag_std": float(offdiag.std()),
        "offdiag_min": float(offdiag.min()),
        "offdiag_max": float(offdiag.max()),
        "offdiag_p05": float(np.percentile(offdiag, 5)),
        "offdiag_p25": float(np.percentile(offdiag, 25)),
        "offdiag_p50": float(np.percentile(offdiag, 50)),
        "offdiag_p75": float(np.percentile(offdiag, 75)),
        "offdiag_p95": float(np.percentile(offdiag, 95)),
        "share_offdiag_negative": float((offdiag < 0).mean()),
        "share_offdiag_below_n0p05": float((offdiag < -0.05).mean()),
        "share_offdiag_below_n0p10": float((offdiag < -0.10).mean()),
        "cross_min": float(cross.min()),
        "cross_p05": float(np.percentile(cross, 5)),
        "cross_mean": float(cross.mean()),
        "cross_share_negative": float((cross < 0).mean()),
        "cross_share_below_n0p05": float((cross < -0.05).mean()),
        "cross_share_below_n0p10": float((cross < -0.10).mean()),
    }
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    args = ap.parse_args()

    rows = []
    for name in args.datasets:
        print(f"loading {name}...")
        r = stats_for(name)
        if r is None:
            print(f"  skipped: data/{name}.npz not found")
            continue
        rows.append(r)

    df = pd.DataFrame(rows)
    out = ROOT / "results" / "kinship_stats.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nsaved -> {out}\n")

    # Pretty-print a manuscript-style table of the main numbers
    cols = ["population", "n", "n_sires", "n_dams",
            "offdiag_mean", "offdiag_std", "offdiag_min", "offdiag_max",
            "offdiag_p05", "share_offdiag_negative",
            "cross_min", "cross_share_below_n0p05"]
    print("Kinship-structure summary:")
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
