"""Dense F3 solved in marginal space, at the stated or the matched theta.

Dense F3 depends on the mating plan only through its integer marginals
(Proposition 1), and over the full pair set every admissible pair of marginal
vectors is realised by some plan. models/f3_marginal.mod therefore solves the
same problem with |SIRES| + |DAMS| integer variables instead of
|SIRES| x |DAMS|. This driver solves it per cell, warm-started from a
sequential plan's marginals, and records incumbent, dual bound and how far the
incumbent improves on that plan.

  nominal   theta = the grid value, start = the theta-safe plan
            (run_f1_thetasafe_sweep.py): sequential against joint at the
            stated budget.
  matched   theta = F1-capped's realised parental coancestry, start = the
            F1-capped marginals.

Usage:
    python scripts/leakage/run_f3_marginal.py data/qtlmas2010.npz --N 150 --mode nominal
    python scripts/leakage/run_f3_marginal.py data/mobps_field_500.npz --N 500 --mode nominal --mipgap 1e-6

Option --start localsearch warm-starts from the plan of local_search_counts.py
and writes f3_marginal_lsstart.csv instead (improvement still measured from the
budget-respecting plan where it exists, and also from the local-search plan).
Option --miqcp-method 0 makes Gurobi solve QCP relaxations at the nodes instead
of an outer approximation, so its bound cannot be weaker than the relaxation.

Resume-safe: one CSV row per finished cell (status solved or limit); finished
cells are skipped.

Saves:
    results/<dataset>/f3_marginal_<mode>.csv
    results/<dataset>/f3_marginal_<mode>_n_<theta>.npz   (integer marginals of the incumbent)
"""
from pathlib import Path
import argparse
import re
import time
import numpy as np
import pandas as pd
from amplpy import AMPL

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from ocs_utils import (
    threshold_and_renormalize, round_to_target, round_to_target_capped, solver_log_path,
)
from run_pareto_sweep_dataset import build_data

ROOT = Path(__file__).resolve().parents[2]
BEST = re.compile(r"Best objective\s+([-+0-9.eE]+),\s+best bound\s+([-+0-9.eE]+)")
RHO = 1e-4


def last_bound(log_path):
    try:
        hits = BEST.findall(Path(log_path).read_text(errors="replace"))
    except OSError:
        return None
    return float(hits[-1][1]) if hits else None


def capped_marginals(d, theta, N, kappa):
    """Integer marginals of the F1-capped plan (stage 1 + cap-respecting rounding)."""
    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs_capped.mod"))
    a1.set["SIRES"] = d["sire_ids"]
    a1.set["DAMS"] = d["dam_ids"]
    a1.param["mu"] = dict(zip(d["str_ids"], d["mu"].tolist()))
    a1.get_parameter("A").set_values(pd.DataFrame(d["G"], index=d["str_ids"], columns=d["str_ids"]))
    a1.param["w_ub"] = {**{s: 0.5 for s in d["sire_ids"]},
                        **{dd: kappa / (2.0 * N) for dd in d["dam_ids"]}}
    a1.option["solver"] = "gurobi"
    a1.option["gurobi_options"] = "outlev=0 timelimit=600"
    a1.param["c_bar"] = 2.0 * theta
    a1.solve()
    assert a1.solve_result == "solved", a1.solve_result
    w_df = a1.get_variable("w").get_values().to_pandas()
    w_df.columns = ["c"]
    c = w_df["c"].reindex(d["str_ids"]).to_numpy()
    a1.close()
    sex = d["sex"]
    c_post = threshold_and_renormalize(c, sex, RHO)
    sel_s = np.where((sex == 1) & (c_post > 0))[0]
    sel_d = np.where((sex == 0) & (c_post > 0))[0]
    n = np.zeros(d["n"], dtype=int)
    n[sel_s] = round_to_target(c_post[sel_s] * 2.0 * N, N)
    n[sel_d] = round_to_target_capped(c_post[sel_d] * 2.0 * N, N, kappa)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="path to dataset .npz")
    ap.add_argument("--N", type=int, required=True, help="total matings")
    ap.add_argument("--kappa", type=int, default=3, help="max matings per dam")
    ap.add_argument("--mode", choices=["nominal", "matched"], required=True)
    ap.add_argument("--time-limit", type=int, default=1800)
    ap.add_argument("--threads", type=int, default=0, help="Gurobi threads (0 = default)")
    ap.add_argument("--mipgap", type=float, default=None, help="relative MIP gap (default 1e-4)")
    ap.add_argument("--thetas", nargs="*", type=float, default=None)
    ap.add_argument("--start", choices=["thetasafe", "localsearch"], default="thetasafe")
    ap.add_argument("--miqcp-method", type=int, default=None, help="Gurobi MIQCPMethod (0 = QCP relaxations at nodes)")
    ap.add_argument("--center-mu", action="store_true",
                    help="centre breeding values on the candidate mean before the solve, so the relative gap "
                         "applies to the gain and not to gain plus trait mean; rows solved without it are redone")
    ap.add_argument("--tag", default="", help="suffix for the results folder, e.g. cap1 -> results/<dataset>_cap1 (keeps runs with another --kappa apart)")
    ap.add_argument("--stem-suffix", default="",
                    help="appended to the output file names, e.g. _long -> f3_marginal_lsstart_long.csv "
                         "(keeps a longer diagnostic solve apart from the sweep)")
    ap.add_argument("--sire-cap", type=int, default=0, help="max matings per sire (0 = no limit)")
    args = ap.parse_args()

    npz_path = Path(args.npz).resolve()
    dataset = npz_path.stem
    if args.tag:
        dataset = f"{dataset}_{args.tag}"
    out_dir = ROOT / "results" / dataset
    stem = f"f3_marginal_{args.mode}" if args.start == "thetasafe" else "f3_marginal_lsstart"
    stem += args.stem_suffix
    out_csv = out_dir / f"{stem}.csv"
    N, kappa = args.N, args.kappa

    rows, done = [], set()
    if out_csv.exists():
        rows = [r for r in pd.read_csv(out_csv).to_dict("records") if r.get("status") in ("solved", "limit")]
        if args.center_mu:
            rows = [r for r in rows if str(r.get("centered")) == "True"]
        done = {round(float(r["theta_grid"]), 6) for r in rows}
        print(f"resume: {sorted(done)} done")

    if args.start == "localsearch":
        ls = pd.read_csv(out_dir / "local_search.csv")
        ls = ls[ls.status == "ok"]
        tsp = out_dir / "f1_thetasafe_sweep.csv"
        tsg = {}
        if tsp.exists():
            t_ = pd.read_csv(tsp)
            tsg = {round(float(r["theta"]), 6): float(r["genetic_gain"]) for _, r in t_[t_.status == "solved"].iterrows()}
        todo = [(float(r["theta"]), float(r["theta"]), tsg.get(round(float(r["theta"]), 6), float("nan")))
                for _, r in ls.iterrows()
                if round(float(r["theta"]), 6) not in done and (args.thetas is None or float(r["theta"]) in args.thetas)]
    else:
        src = out_dir / ("f1_thetasafe_sweep.csv" if args.mode == "nominal" else "f1_capped_sweep.csv")
        f1 = pd.read_csv(src)
        f1 = f1[f1["status"] == "solved"]
        todo = [(float(r["theta"]), float(r["theta"]) if args.mode == "nominal" else float(r["real_parental"]),
                 float(r["genetic_gain"]))
                for _, r in f1.iterrows()
                if round(float(r["theta"]), 6) not in done
                and (args.thetas is None or float(r["theta"]) in args.thetas)]
    if not todo:
        print("all cells done")
        return

    d = build_data(npz_path)
    G, mu, str_ids = d["G"], d["mu"], d["str_ids"]
    idx = {k: i for i, k in enumerate(str_ids)}
    t0 = time.time()
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f3_marginal.mod"))
    ampl.set["SIRES"] = d["sire_ids"]
    ampl.set["DAMS"] = d["dam_ids"]
    shift = d["pop_mean"] if args.center_mu else 0.0
    ampl.param["mu"] = dict(zip(str_ids, (mu - shift).tolist()))
    ampl.get_parameter("A").set_values(pd.DataFrame(G, index=str_ids, columns=str_ids))
    ampl.param["N"] = N
    ampl.param["Cap_s"] = args.sire_cap or N
    ampl.param["Cap_d"] = kappa
    ampl.option["solver"] = "gurobi"
    print(f"marginal F3 on {dataset}: {d['n']} integer variables, setup {time.time() - t0:.1f}s")

    for theta_grid, theta_used, start_gain_csv in todo:
        print(f"\n--- marginal F3 ({args.mode}): grid theta={theta_grid}, constraint theta={theta_used:.6f} ---")
        if args.start == "localsearch":
            z = np.load(out_dir / f"local_search_n_{str(theta_grid).replace('.', 'p')}.npz", allow_pickle=True)
            n0 = np.zeros(d["n"], dtype=int)
            for k, v in zip(z["ids"], z["n"]):
                n0[idx[str(k)]] = int(v)
        elif args.mode == "nominal":
            z = np.load(out_dir / f"f1_thetasafe_plan_{str(theta_grid).replace('.', 'p')}.npz", allow_pickle=True)
            n0 = np.zeros(d["n"], dtype=int)
            for s, dd, c in zip(z["sire"], z["dam"], z["count"]):
                n0[idx[str(s)]] += int(c)
                n0[idx[str(dd)]] += int(c)
        else:
            n0 = capped_marginals(d, theta_grid, N, kappa)
        w0 = n0 / (2.0 * N)
        start_gain = float(mu @ w0) - d["pop_mean"]
        start_real = 0.5 * float(w0 @ G @ w0)
        ref_gain = start_gain_csv if np.isfinite(start_gain_csv) else start_gain
        if args.start == "thetasafe" and abs(start_gain - start_gain_csv) > 1e-6:
            print(f"  note: start gain {start_gain:.6f} vs CSV {start_gain_csv:.6f}")

        log = solver_log_path(f"{dataset}_{stem}", theta_grid)
        Path(log).unlink(missing_ok=True)  # the bound is read from this solve's log only
        opts = f"outlev=0 timelimit={args.time_limit} logfile={log}"
        if args.threads:
            opts += f" threads={args.threads}"
        if args.mipgap is not None:
            opts += f" mipgap={args.mipgap}"
        if args.miqcp_method is not None:
            opts += f" miqcpmethod={args.miqcp_method}"
        ampl.option["gurobi_options"] = opts
        ampl.param["theta"] = theta_used
        ampl.eval("let {k in CANDIDATES} n[k] := 0;")
        for i in np.nonzero(n0)[0]:
            ampl.eval(f"let n['{str_ids[i]}'] := {int(n0[i])};")

        t0 = time.time()
        ampl.solve()
        elapsed = time.time() - t0
        result = ampl.solve_result
        row = {"dataset": dataset, "mode": args.mode, "theta_grid": theta_grid, "theta_used": theta_used,
               "status": result, "solve_time": elapsed, "centered": bool(args.center_mu),
               "start": args.start, "miqcp_method": args.miqcp_method,
               "start_gain": start_gain, "ref_gain": ref_gain,
               "start_real_parental": start_real}
        if result in ("solved", "limit"):
            n_df = ampl.get_variable("n").get_values().to_pandas()
            n_df.columns = ["n"]
            n1 = np.rint(n_df["n"].reindex(str_ids).to_numpy()).astype(int)
            w1 = n1 / (2.0 * N)
            gain = float(mu @ w1) - d["pop_mean"]
            real = 0.5 * float(w1 @ G @ w1)
            bound = last_bound(log)
            bound_gain = bound / N - (d["pop_mean"] - shift) if bound is not None else np.nan
            sex = d["sex"]
            row.update({
                "f3_gain": gain, "f3_bound_gain": bound_gain, "f3_real_parental": real,
                "surplus_found": gain - ref_gain, "surplus_ceiling": bound_gain - ref_gain,
                "found_over_start": gain - start_gain,
                "sires_used": int(((n1 > 0) & (sex == 1)).sum()), "dams_used": int(((n1 > 0) & (sex == 0)).sum()),
                "max_dam_use": int(n1[sex == 0].max()),
                "feasible": bool(real <= theta_used and n1[sex == 0].max() <= kappa and n1[sex == 1].max() <= (args.sire_cap or N)
                                 and n1[sex == 1].sum() == N and n1[sex == 0].sum() == N),
            })
            np.savez(out_dir / f"{stem}_n_{str(theta_grid).replace('.', 'p')}.npz",
                     ids=np.array(str_ids), n=n1, theta=theta_used, N=N, kappa=kappa)
            print(f"  [{result}] start {start_gain:.4f}  incumbent {gain:.4f}  bound {bound_gain:.4f}  "
                  f"found {gain - start_gain:+.4f}  ceiling {bound_gain - start_gain:.4f}  "
                  f"theta_p {real:.6f}  ({elapsed:.0f}s)")
        else:
            print(f"  FAILED: {result}")
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    ampl.close()
    print(f"\nsaved -> {out_csv}")


if __name__ == "__main__":
    main()
