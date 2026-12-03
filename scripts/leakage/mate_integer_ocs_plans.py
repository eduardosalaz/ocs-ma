"""Minimum-coancestry mating for the integer OCS solutions.

run_f3_marginal.py stores, per budget, the mating counts of the best integer
OCS solution (results/<dataset>/f3_marginal_nominal_n_<theta>.npz). This driver
allocates mates for those counts with models/f1_ma.mod (the transportation
problem of the pipeline's second stage) and records the mean relationship of
mates, so that integer OCS can be drawn next to the pipeline on that axis.
It also solves the same transportation problem with the relationships negated,
which gives the largest mean relationship of mates that plans with the same
counts (and so the same gain and group coancestry) can have.

Usage:
    python scripts/leakage/mate_integer_ocs_plans.py data/qtlmas2010.npz
    python scripts/leakage/mate_integer_ocs_plans.py data/mobps_field_500.npz --tag cap1

Resume-safe: one CSV row per budget, keyed by a checksum of the mating counts;
a budget whose counts have not changed is skipped.

Saves:
    results/<dataset>/f3_marginal_nominal_mating.csv
"""
from pathlib import Path
import argparse
import hashlib
import numpy as np
import pandas as pd
from amplpy import AMPL

import sys as _sys
_sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]
from run_pareto_sweep_dataset import build_data

ROOT = Path(__file__).resolve().parents[2]
THETAS = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    npz_path = Path(args.npz).resolve()
    dataset = npz_path.stem + (f"_{args.tag}" if args.tag else "")
    out_dir = ROOT / "results" / dataset
    out_csv = out_dir / "f3_marginal_nominal_mating.csv"

    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {(round(float(r["theta"]), 6), r["counts_md5"]) for r in rows
            if r.get("status") == "solved" and pd.notna(r.get("avg_pair_a_max"))}

    d = build_data(npz_path)
    G, mu, sex, str_ids = d["G"], d["mu"], d["sex"], d["str_ids"]
    idx = {k: i for i, k in enumerate(str_ids)}
    for theta in THETAS:
        f = out_dir / f"f3_marginal_nominal_n_{str(theta).replace('.', 'p')}.npz"
        if not f.exists():
            print(f"theta={theta}: no counts file, skipped")
            continue
        z = np.load(f, allow_pickle=True)
        n = np.zeros(d["n"], dtype=int)
        for k, v in zip(z["ids"], z["n"]):
            n[idx[str(k)]] = int(v)
        md5 = hashlib.md5(n.tobytes()).hexdigest()
        if (round(theta, 6), md5) in done:
            print(f"theta={theta}: done")
            continue
        rows = [r for r in rows if round(float(r["theta"]), 6) != round(theta, 6)]
        N = int(z["N"])
        ks = np.where((sex == 1) & (n > 0))[0]
        kd = np.where((sex == 0) & (n > 0))[0]
        sel_s = [str_ids[k] for k in ks]
        sel_d = [str_ids[k] for k in kd]
        G_sd = G[np.ix_(ks, kd)]
        a2 = AMPL()
        a2.read(str(ROOT / "models" / "f1_ma.mod"))
        a2.set["SIRES_SEL"] = sel_s
        a2.set["DAMS_SEL"] = sel_d
        a2.param["a"] = {(s, dd): float(G_sd[i, j]) for i, s in enumerate(sel_s) for j, dd in enumerate(sel_d)}
        a2.param["n_sire"] = dict(zip(sel_s, n[ks].tolist()))
        a2.param["n_dam"] = dict(zip(sel_d, n[kd].tolist()))
        a2.option["solver"] = "highs"
        a2.option["highs_options"] = "outlev=0"
        a2.solve()
        row = {"dataset": dataset, "theta": theta, "counts_md5": md5, "status": a2.solve_result}
        if a2.solve_result == "solved":
            x = a2.get_variable("x").get_values().to_pandas()
            x.columns = ["x"]
            si = {s: i for i, s in enumerate(sel_s)}
            di = {dd: j for j, dd in enumerate(sel_d)}
            tot, pair_a = 0, 0.0
            for (s, dd), r in x.iterrows():
                v = int(round(r["x"]))
                tot += v
                pair_a += G_sd[si[s], di[dd]] * v
            w = n / (2.0 * N)
            row.update({"matings": tot, "avg_pair_a": pair_a / N,
                        "genetic_gain": float(mu @ w) - d["pop_mean"],
                        "real_parental": 0.5 * float(w @ G @ w),
                        "sires_used": int(len(ks)), "dams_used": int(len(kd))})
            print(f"theta={theta}: mean relationship of mates {pair_a / N:.4f}, gain {row['genetic_gain']:.4f}")
        if a2.solve_result == "solved":
            a2.param["a"] = {(s_, dd): -float(G_sd[i, j]) for i, s_ in enumerate(sel_s) for j, dd in enumerate(sel_d)}
            a2.solve()
            if a2.solve_result == "solved":
                x = a2.get_variable("x").get_values().to_pandas()
                x.columns = ["x"]
                mx = sum(G_sd[si[s_], di[dd]] * int(round(r["x"])) for (s_, dd), r in x.iterrows())
                row["avg_pair_a_max"] = mx / N
        a2.close()
        rows.append(row)
        pd.DataFrame(rows).sort_values("theta").to_csv(out_csv, index=False)
    print(f"saved -> {out_csv}")


if __name__ == "__main__":
    main()
