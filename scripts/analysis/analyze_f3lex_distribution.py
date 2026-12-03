"""Within-plan distribution of pair relationships: F3 vs F3-LEX vs F1-capped.

Reviewer question: F3-LEX minimizes the AVERAGE pair relationship over
the transportation polytope at F3's marginals, does it buy that
average with a heavy right tail (a few high-inbreeding matings), or
does the whole distribution move? This script compares, at the
canonical theta_p = 0.01 on all three populations, the mating-weighted
distribution of G_ij across the plans of:

  - F3 as solved (mating matrix from the saved single-point npz),
  - F3-LEX (transportation ILP at F3's marginals, min sum a_ij x_ij),
  - F1-capped (re-derived via the capped pipeline).

Reported per plan: mean (= realized pair_a), min, weighted median and
P90, max, and the share of matings with G_ij > 0 (i.e. offspring more
related than population average).

Writes results/f3lex_distribution.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from amplpy import AMPL

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from run_pareto_sweep_dataset import build_data
from run_f3_dense_matched import f1_capped_plan

ROOT = Path(__file__).resolve().parents[2]
THETA = 0.01
KAPPA = 3

DATASETS = [
    ("qtlmas2010", "data/qtlmas2010.npz", 150,
     "results/f3_sparse_qtlmas2010.npz"),
    ("mobps_field_500", "data/mobps_field_500.npz", 500,
     "results/mobps_field_500/mobps_field_500_f3.npz"),
    ("mobps_nucleus_500", "data/mobps_nucleus_500.npz", 500,
     "results/mobps_nucleus_500/mobps_nucleus_500_f3.npz"),
]


def weighted_stats(vals, wts):
    """Mating-weighted distribution stats of pair relationships."""
    vals = np.asarray(vals, dtype=float)
    wts = np.asarray(wts, dtype=float)
    order = np.argsort(vals)
    v, w = vals[order], wts[order]
    cum = np.cumsum(w) / w.sum()
    med = v[np.searchsorted(cum, 0.5)]
    p90 = v[np.searchsorted(cum, 0.9)]
    return {
        "mean": float(np.average(vals, weights=wts)),
        "min": float(vals.min()),
        "median_w": float(med),
        "p90_w": float(p90),
        "max": float(vals.max()),
        "share_pos": float(wts[vals > 0].sum() / wts.sum()),
        "matings": int(wts.sum()),
    }


def stats_from_M(M_ds, G_ds):
    """Stats from a dam x sire mating matrix and matching G submatrix."""
    mask = M_ds > 0
    return weighted_stats(G_ds[mask], M_ds[mask])


def orient_M(M, n_d, n_s, G_ds, stored_pair_a):
    """Return M as (dams x sires), inferring orientation if square."""
    if M.shape == (n_d, n_s) and M.shape != (n_s, n_d):
        return M
    if M.shape == (n_s, n_d) and M.shape != (n_d, n_s):
        return M.T
    # square: pick the orientation whose realized pair_a matches
    for cand in (M, M.T):
        pa = float(np.sum(cand * G_ds)) / cand.sum()
        if abs(pa - stored_pair_a) < 1e-9:
            return cand
    raise ValueError("could not orient M against stored avg_pair_a")


def lex_plan(sel_sires, sel_dams, n_s_dict, n_d_dict, G_sub_sd, ids_s, ids_d):
    """Solve the F3-LEX transportation ILP; return dam x sire matrix."""
    a = AMPL()
    a.read(str(ROOT / "models" / "f1_ma.mod"))
    a.set["SIRES_SEL"] = ids_s
    a.set["DAMS_SEL"] = ids_d
    a.param["a"] = {(s, dd): float(G_sub_sd[i, j])
                    for i, s in enumerate(ids_s)
                    for j, dd in enumerate(ids_d)}
    a.param["n_sire"] = n_s_dict
    a.param["n_dam"] = n_d_dict
    a.option["solver"] = "highs"
    a.option["highs_options"] = "outlev=0"
    a.solve()
    assert a.solve_result == "solved", a.solve_result
    x_df = a.get_variable("x").get_values().to_pandas()
    x_df.columns = ["x"]
    si = {s: i for i, s in enumerate(ids_s)}
    di = {dd: j for j, dd in enumerate(ids_d)}
    M = np.zeros((len(ids_d), len(ids_s)), dtype=int)
    for (s, dd), r in x_df.iterrows():
        v = int(round(r["x"]))
        if v > 0:
            M[di[dd], si[s]] = v
    a.close()
    return M


def main():
    rows = []
    for name, npz_rel, N, f3_npz in DATASETS:
        print(f"\n=== {name} (theta_p = {THETA}) ===")
        d = build_data(ROOT / npz_rel)
        G_ds = d["G_ds"]                     # dams x sires
        f3 = np.load(ROOT / f3_npz, allow_pickle=True)
        M3 = orient_M(np.asarray(f3["M"]), d["n_d"], d["n_s"], G_ds,
                      float(f3["avg_pair_a"]))

        # F3 as solved
        s3 = stats_from_M(M3, G_ds)
        rows.append({"population": name, "plan": "F3 (as solved)", **s3})
        print(f"  F3      mean={s3['mean']:+.4f} max={s3['max']:+.4f} "
              f"p90={s3['p90_w']:+.4f} share>0={s3['share_pos']:.1%}")

        # F3-LEX at F3's marginals
        n_d_marg = M3.sum(axis=1)
        n_s_marg = M3.sum(axis=0)
        keep_d = np.where(n_d_marg > 0)[0]
        keep_s = np.where(n_s_marg > 0)[0]
        ids_s = [d["sire_ids"][k] for k in keep_s]
        ids_d = [d["dam_ids"][k] for k in keep_d]
        G_sub_sd = d["G_cross"][np.ix_(keep_s, keep_d)]
        Ml = lex_plan(keep_s, keep_d,
                      dict(zip(ids_s, n_s_marg[keep_s].tolist())),
                      dict(zip(ids_d, n_d_marg[keep_d].tolist())),
                      G_sub_sd, ids_s, ids_d)
        sl = stats_from_M(Ml, G_sub_sd.T)
        rows.append({"population": name, "plan": "F3-LEX", **sl})
        print(f"  F3-LEX  mean={sl['mean']:+.4f} max={sl['max']:+.4f} "
              f"p90={sl['p90_w']:+.4f} share>0={sl['share_pos']:.1%}")

        # F1-capped plan (re-derived)
        plan, gain = f1_capped_plan(d, THETA, N, KAPPA)
        pos = {sid: k for k, sid in enumerate(d["str_ids"])}
        g_vals = [float(d["G"][pos[s], pos[dd]]) for (s, dd) in plan]
        wts = list(plan.values())
        sc = weighted_stats(g_vals, wts)
        rows.append({"population": name, "plan": "F1-capped", **sc})
        print(f"  F1-cap  mean={sc['mean']:+.4f} max={sc['max']:+.4f} "
              f"p90={sc['p90_w']:+.4f} share>0={sc['share_pos']:.1%}")

    df = pd.DataFrame(rows)
    out = ROOT / "results" / "f3lex_distribution.csv"
    df.to_csv(out, index=False)
    print(f"\nsaved -> {out}")
    with pd.option_context("display.max_columns", None, "display.width", 200,
                           "display.float_format", "{:+.4f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
