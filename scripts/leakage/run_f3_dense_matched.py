"""F3-dense at F1-capped's realised theta on QTLMAS2010: the >= certificate.

By Proposition 1, full (dense) F3 at theta = F1-capped's realised
parental coancestry contains the F1-capped plan in its feasible set,
so its optimum is >= F1-capped's gain. This run seeks that certificate
empirically per cell: Gurobi stops early (mip:bestobjstop) as soon as
the incumbent reaches F1-capped's objective, since that is all the
decomposition argument needs. Cells where the sparse matched re-solve
proved a bound below F1-capped's gain are exactly where the dense
incumbent should exceed the sparse one, isolating the pair-set
restriction cost.

Resume support via the output CSV.

With --warmstart, the F1-capped plan itself (re-derived via the capped
pipeline, stage 2 included) is passed to Gurobi as a MIP start. Since
the plan is dense-F3-feasible by construction, the incumbent equals
F1-capped's gain from second zero, the >= certificate holds trivially,
and any improvement measures the strict joint-optimisation surplus.
Warm-started cells are written with status suffix and re-run even if a
cold cell exists (they overwrite that cell's row in the CSV).

Usage:
    python scripts/leakage/run_f3_dense_matched.py
    python scripts/leakage/run_f3_dense_matched.py --time-limit 7200
    python scripts/leakage/run_f3_dense_matched.py --warmstart --only-uncertified

Saves:
    results/f3_dense_matched.csv
"""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from ocs_utils import (
    threshold_and_renormalize, round_to_target, round_to_target_capped,
    solver_log_path,
)
from run_pareto_sweep_dataset import build_data
from amplpy import AMPL

RHO = 1e-4


def f1_capped_plan(d, theta, N, kappa):
    """Re-derive the F1-capped mating plan (stage 1 + rounding + stage 2).

    Returns (pairs, gain): pairs is a dict {(sire_id, dam_id): count}.
    """
    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs_capped.mod"))
    a1.set["SIRES"] = d["sire_ids"]
    a1.set["DAMS"] = d["dam_ids"]
    a1.param["mu"] = dict(zip(d["str_ids"], d["mu"].tolist()))
    a1.get_parameter("A").set_values(
        pd.DataFrame(d["G"], index=d["str_ids"], columns=d["str_ids"]))
    a1.param["w_ub"] = {**{s: 0.5 for s in d["sire_ids"]},
                        **{dd: kappa / (2.0 * N) for dd in d["dam_ids"]}}
    a1.option["solver"] = "gurobi"
    a1.option["gurobi_options"] = "outlev=0 timelimit=600"
    a1.param["c_bar"] = 2.0 * theta
    a1.solve()
    assert a1.solve_result == "solved", f"stage1 {a1.solve_result}"
    w_df = a1.get_variable("w").get_values().to_pandas()
    w_df.columns = ["c"]
    c = w_df["c"].reindex(d["str_ids"]).to_numpy()
    a1.close()

    sex = d["sex"]
    c_post = threshold_and_renormalize(c, sex, RHO)
    sel_s = np.where((sex == 1) & (c_post > 0))[0]
    sel_d = np.where((sex == 0) & (c_post > 0))[0]
    n_s_int = round_to_target(c_post[sel_s] * 2.0 * N, N)
    n_d_int = round_to_target_capped(c_post[sel_d] * 2.0 * N, N, kappa)
    keep_s = sel_s[n_s_int > 0]
    keep_d = sel_d[n_d_int > 0]
    n_s_int = n_s_int[n_s_int > 0]
    n_d_int = n_d_int[n_d_int > 0]

    sel_sires_c = [d["str_ids"][k] for k in keep_s]
    sel_dams_c = [d["str_ids"][k] for k in keep_d]
    G_sub_sd = d["G"][np.ix_(keep_s, keep_d)]
    a2 = AMPL()
    a2.read(str(ROOT / "models" / "f1_ma.mod"))
    a2.set["SIRES_SEL"] = sel_sires_c
    a2.set["DAMS_SEL"] = sel_dams_c
    a2.param["a"] = {(s, dd): float(G_sub_sd[i, j])
                     for i, s in enumerate(sel_sires_c)
                     for j, dd in enumerate(sel_dams_c)}
    a2.param["n_sire"] = dict(zip(sel_sires_c, n_s_int.tolist()))
    a2.param["n_dam"] = dict(zip(sel_dams_c, n_d_int.tolist()))
    a2.option["solver"] = "highs"
    a2.option["highs_options"] = "outlev=0"
    a2.solve()
    assert a2.solve_result == "solved", f"stage2 {a2.solve_result}"
    x_df = a2.get_variable("x").get_values().to_pandas()
    x_df.columns = ["x"]
    pairs = {}
    for (s, dd), r in x_df.iterrows():
        v = int(round(r["x"]))
        if v > 0:
            pairs[(s, dd)] = v
    a2.close()

    mu_map = dict(zip(d["str_ids"], d["mu"]))
    gain = (sum((mu_map[s] + mu_map[dd]) / 2.0 * v
                for (s, dd), v in pairs.items()) / N) - d["pop_mean"]
    return pairs, gain

ROOT = Path(__file__).resolve().parents[2]
DATASET = "qtlmas2010"
NPZ = "data/qtlmas2010.npz"
N = 150


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappa", type=int, default=3)
    ap.add_argument("--time-limit", type=int, default=7200)
    ap.add_argument("--warmstart", action="store_true",
                    help="pass the F1-capped plan as a MIP start")
    ap.add_argument("--only-uncertified", action="store_true",
                    help="only re-run cells whose existing row has "
                         "certificate_reached == False")
    ap.add_argument("--pic", action="store_true",
                    help="real-genotype cohort, written to results/pic_t5/")
    ap.add_argument("--thetas", nargs="*", type=float, default=None,
                    help="only these grid thetas (default all)")
    args = ap.parse_args()

    global DATASET, NPZ
    if args.pic:
        DATASET, NPZ = "pic_t5", "data/pic_t5.npz"
    out_csv = ROOT / "results" / ("pic_t5/f3_dense_matched.csv" if args.pic else "f3_dense_matched.csv")
    rows = []
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done = {round(float(r["theta_grid"]), 6) for r in rows
                if r.get("status") in ("solved", "limit")}
        if args.only_uncertified:
            certified = {round(float(r["theta_grid"]), 6) for r in rows
                         if r.get("certificate_reached") in (True, "True")}
            done = certified
            rows = [r for r in rows
                    if round(float(r["theta_grid"]), 6) in certified]
        print(f"resume: {len(done)} cells kept")

    f1 = pd.read_csv(ROOT / "results" / DATASET / "f1_capped_sweep.csv")
    f1 = f1[f1["status"] == "solved"]
    todo = [(float(r["theta"]), float(r["real_parental"]),
             float(r["genetic_gain"]))
            for _, r in f1.iterrows()
            if round(float(r["theta"]), 6) not in done
            and (args.thetas is None or float(r["theta"]) in args.thetas)]
    if not todo:
        print("all cells done")
        return

    print(f"building dense F3 on {DATASET} (full Cartesian pair set)")
    t0 = time.time()
    d = build_data(ROOT / NPZ)
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f3_joint.mod"))
    ampl.set["SIRES"] = d["sire_ids"]
    ampl.set["DAMS"] = d["dam_ids"]
    ampl.param["mu_s"] = dict(zip(d["sire_ids"], d["mu_s"].tolist()))
    ampl.param["mu_d"] = dict(zip(d["dam_ids"], d["mu_d"].tolist()))
    ampl.get_parameter("A").set_values(
        pd.DataFrame(d["G"], index=d["str_ids"], columns=d["str_ids"]))
    ampl.param["N"] = N
    ampl.param["Cap_s"] = {s: N for s in d["sire_ids"]}
    ampl.param["Cap_d"] = {dd: args.kappa for dd in d["dam_ids"]}
    ampl.option["solver"] = "gurobi"
    print(f"  setup: {time.time() - t0:.1f}s "
          f"({d['n_s']}x{d['n_d']} = {d['n_s']*d['n_d']:,} integer vars)")

    def flush():
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    for theta_grid, theta_matched, f1_gain in todo:
        # stop as soon as the incumbent certifies F3-dense >= F1-capped
        f1_obj = (f1_gain + d["pop_mean"]) * N
        stop_at = f1_obj - 1e-4
        print(f"\n--- F3-dense matched: grid theta={theta_grid} -> "
              f"theta_p={theta_matched:.6f}  "
              f"(certificate objective {f1_obj:.4f}) ---")
        tag = "_ws" if args.warmstart else ""
        log = solver_log_path(f"{DATASET}_f3_dense_matched{tag}", theta_grid)
        opts = (f"outlev=0 timelimit={args.time_limit} logfile={log}")
        if not args.warmstart:
            # cold start races toward the certificate; stop when reached
            opts += f" mip:bestobjstop={stop_at}"
        ampl.option["gurobi_options"] = opts
        ampl.param["theta"] = theta_matched
        if args.warmstart:
            plan, plan_gain = f1_capped_plan(d, theta_grid, N, args.kappa)
            if abs(plan_gain - f1_gain) > 1e-6:
                print(f"  note: re-derived plan gain {plan_gain:.6f} vs "
                      f"CSV {f1_gain:.6f}")
            ampl.eval("let {i in SIRES, j in DAMS} x[i,j] := 0;")
            for (s, dd), v in plan.items():
                ampl.eval(f"let x['{s}','{dd}'] := {v};")
            # w must be set consistently with x: stale w values from a
            # previous cell's solve are otherwise passed in the MIP start
            # and violate the linking constraints by 1/(2N) per mating,
            # making Gurobi reject the start outright.
            marg = {}
            for (s, dd), v in plan.items():
                marg[s] = marg.get(s, 0) + v
                marg[dd] = marg.get(dd, 0) + v
            ampl.eval("let {k in CANDIDATES} w[k] := 0;")
            for k, v in marg.items():
                ampl.eval(f"let w['{k}'] := {v / (2.0 * N)!r};")
            print(f"  MIP start loaded: {len(plan)} pairs, "
                  f"{len(marg)} parents, gain {plan_gain:.4f}")
        t0 = time.time()
        ampl.solve()
        elapsed = time.time() - t0
        result = ampl.solve_result
        if result not in ("solved", "limit"):
            print(f"  FAILED: {result}")
            rows.append({"dataset": DATASET, "theta_grid": theta_grid,
                         "theta_matched": theta_matched, "status": result,
                         "solve_time": elapsed, "f1_capped_gain": f1_gain})
            flush()
            continue
        obj = ampl.get_objective("Genetic_Gain").value()
        gain = obj / N - d["pop_mean"]
        certified = gain >= f1_gain - 1e-3
        rows.append({
            "dataset": DATASET, "theta_grid": theta_grid,
            "theta_matched": theta_matched, "status": result,
            "solve_time": elapsed,
            "f1_capped_gain": f1_gain, "f3_dense_gain": gain,
            "f3dense_minus_f1capped": gain - f1_gain,
            "certificate_reached": certified,
        })
        flush()
        print(f"  F3-dense gain={gain:.4f}  vs F1-capped {f1_gain:.4f}  "
              f"diff={gain - f1_gain:+.4f}  certificate="
              f"{'YES' if certified else 'no'}  ({elapsed:.1f}s) [{result}]")
    ampl.close()

    df = pd.DataFrame(rows)
    print(f"\nsaved -> {out_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
