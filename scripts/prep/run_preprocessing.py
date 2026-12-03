"""Per-dam Pareto preprocessing on QTLMAS2010.

Computes, for each dam, which sires lie on the Pareto frontier in
(mu_s, G[s,d]) space (high merit, low parental relationship). Pairs not
on any dam's frontier can be safely dropped from F2/F4's Cartesian
product *under unconstrained per-sire capacity* without changing the
optimum, see ocs_utils.per_dam_pareto_mask docstring for the proof.

Reports the reduction ratio and saves the kept-pairs mask to
results/preprocessing_pairs.npz.
"""
from pathlib import Path
import time
import numpy as np
import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from ocs_utils import load_data, split_by_sex, per_dam_pareto_mask

ROOT = Path(__file__).resolve().parents[2]
NPZ_DATA = ROOT / "data" / "qtlmas2010.npz"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def main():
    print(f"loading {NPZ_DATA.name}")
    data = load_data(NPZ_DATA)
    sex, mu, G = data["sex"], data["mu"], data["G"]
    sire_pos, dam_pos = split_by_sex(sex)
    G_cross = G[np.ix_(sire_pos, dam_pos)]   # (n_s, n_d)
    mu_s = mu[sire_pos]
    n_s, n_d = G_cross.shape
    n_pairs = n_s * n_d
    print(f"  sires={n_s}  dams={n_d}  pairs={n_pairs:,}")

    print("computing per-dam Pareto frontier")
    t0 = time.time()
    keep = per_dam_pareto_mask(mu_s, G_cross)
    elapsed = time.time() - t0
    n_kept = int(keep.sum())
    print(f"  done in {elapsed:.2f}s")
    print(f"  kept {n_kept:,} of {n_pairs:,} pairs ({100*n_kept/n_pairs:.2f}%)")
    print(f"  reduction factor: {n_pairs/n_kept:.1f}x")

    per_dam = keep.sum(axis=0)
    per_sire = keep.sum(axis=1)
    print(f"\nper-dam frontier size: "
          f"min={per_dam.min()}  median={int(np.median(per_dam))}  "
          f"mean={per_dam.mean():.1f}  max={per_dam.max()}")
    print(f"per-sire dam coverage:  "
          f"min={per_sire.min()}  median={int(np.median(per_sire))}  "
          f"mean={per_sire.mean():.1f}  max={per_sire.max()}")

    sires_with_no_kept = int((per_sire == 0).sum())
    print(f"\nsires that appear in zero kept pairs: {sires_with_no_kept} / {n_s}")
    print(f"(these sires are Pareto-dominated for every dam, can be dropped)")

    out = RESULTS / "preprocessing_pairs.npz"
    np.savez(out, keep=keep, sire_pos=sire_pos, dam_pos=dam_pos,
             n_s=n_s, n_d=n_d, n_kept=n_kept)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
