"""Cap_d sensitivity on QTLMAS2010 at theta_p = 0.01, c_bar_o = -0.10.

Reviewer request: the headline leakage magnitudes, F3's free-axis
width, and F2's degeneracy all plausibly depend on the dam capacity,
held at Cap_d = 3 throughout the study. For Cap_d in {2, 3, 5, 10}
this script reports:

  - leakage of the (cap-blind, hence Cap_d-independent) uncapped
    F1-clean plan measured against each cap: dams over cap, max dam
    use, matings above cap;
  - F1-capped at that Cap_d: gain and realized parental coancestry;
  - F3-sparse at that Cap_d: gain, final status, and the free-axis
    width at the incumbent marginals (min/max of sum a_ij x_ij over
    the transportation polytope, f3_isolation.mod-style, per-dam cap
    implicit in the marginals);
  - F2-sparse at c_bar_o = -0.10 with that Cap_d: gain, sires used,
    max single-sire share.

Usage:
    python scripts/crosspop/run_capd_sensitivity.py

Writes results/capd_sensitivity.csv (resume-safe per Cap_d).
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from amplpy import AMPL

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from ocs_utils import (
    threshold_and_renormalize, round_to_target, round_to_target_capped,
    solver_log_path,
)
from run_pareto_sweep_dataset import (
    build_data, setup_f2, setup_f3, extract_M, realized,
)

ROOT = Path(__file__).resolve().parents[2]
THETA = 0.01
CBAR_O = -0.10
N = 150
RHO = 1e-4
CAPS = [2, 3, 5, 10]


def free_axis_width(d, M, N):
    """Min/max of sum a_ij x_ij over the transportation polytope at M's
    marginals (full selected grid). Returns (min_a, max_a) per mating."""
    n_d_marg = M.sum(axis=1)
    n_s_marg = M.sum(axis=0)
    keep_d = np.where(n_d_marg > 0)[0]
    keep_s = np.where(n_s_marg > 0)[0]
    ids_s = [d["sire_ids"][k] for k in keep_s]
    ids_d = [d["dam_ids"][k] for k in keep_d]
    G_sub = d["G_cross"][np.ix_(keep_s, keep_d)]
    out = {}
    for sign, tag in ((-1, "min"), (1, "max")):
        a = AMPL()
        a.read(str(ROOT / "models" / "f3_isolation.mod"))
        a.set["SIRES_SEL"] = ids_s
        a.set["DAMS_SEL"] = ids_d
        a.param["a"] = {(s, dd): float(G_sub[i, j])
                        for i, s in enumerate(ids_s)
                        for j, dd in enumerate(ids_d)}
        a.param["n_sire"] = dict(zip(ids_s, n_s_marg[keep_s].tolist()))
        a.param["n_dam"] = dict(zip(ids_d, n_d_marg[keep_d].tolist()))
        a.param["obj_sign"] = sign
        a.option["solver"] = "highs"
        a.option["highs_options"] = "outlev=0"
        a.solve()
        assert a.solve_result == "solved", a.solve_result
        out[tag] = sign * a.get_objective("Free_Axis_Probe").value() / N
        a.close()
    return out["min"], out["max"]


def main():
    out_csv = ROOT / "results" / "capd_sensitivity.csv"
    rows = []
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        rows = prev.to_dict("records")
        done = {int(r["cap_d"]) for r in rows}
        print(f"resume: caps {sorted(done)} done")

    d = build_data(ROOT / "data" / "qtlmas2010.npz")
    sex, mu, G = d["sex"], d["mu"], d["G"]
    str_ids = d["str_ids"]

    # Uncapped stage 1 once: the F1-clean plan is cap-blind, so its
    # leakage against each cap is a recount on the same marginals.
    print("stage 1 (uncapped) once")
    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs.mod"))
    a1.set["SIRES"] = d["sire_ids"]
    a1.set["DAMS"] = d["dam_ids"]
    a1.param["mu"] = dict(zip(str_ids, mu.tolist()))
    a1.get_parameter("A").set_values(
        pd.DataFrame(G, index=str_ids, columns=str_ids))
    a1.option["solver"] = "gurobi"
    a1.option["gurobi_options"] = "outlev=0 timelimit=600"
    a1.param["c_bar"] = 2.0 * THETA
    a1.solve()
    assert a1.solve_result == "solved"
    w_df = a1.get_variable("w").get_values().to_pandas()
    w_df.columns = ["c"]
    c_unc = w_df["c"].reindex(str_ids).to_numpy()
    a1.close()
    c_post_unc = threshold_and_renormalize(c_unc, sex, RHO)
    sel_d_unc = np.where((sex == 0) & (c_post_unc > 0))[0]
    n_d_unc = round_to_target(c_post_unc[sel_d_unc] * 2.0 * N, N)

    # Capped stage-1 model built once, w_ub swapped per cap.
    a1c = AMPL()
    a1c.read(str(ROOT / "models" / "f1_ocs_capped.mod"))
    a1c.set["SIRES"] = d["sire_ids"]
    a1c.set["DAMS"] = d["dam_ids"]
    a1c.param["mu"] = dict(zip(str_ids, mu.tolist()))
    a1c.get_parameter("A").set_values(
        pd.DataFrame(G, index=str_ids, columns=str_ids))
    a1c.option["solver"] = "gurobi"
    a1c.param["c_bar"] = 2.0 * THETA

    for cap in CAPS:
        if cap in done:
            continue
        print(f"\n=== Cap_d = {cap} ===")
        row = {"cap_d": cap}

        # (a) leakage of the uncapped plan vs this cap
        row["f1clean_dams_over"] = int((n_d_unc > cap).sum())
        row["f1clean_max_dam"] = int(n_d_unc.max())
        row["f1clean_excess"] = int(
            (n_d_unc[n_d_unc > cap] - cap).sum())

        # (b) F1-capped at this cap
        log = solver_log_path("capd_f1_capped", cap)
        a1c.option["gurobi_options"] = (
            f"outlev=0 timelimit=600 logfile={log}")
        a1c.param["w_ub"] = {**{s: 0.5 for s in d["sire_ids"]},
                             **{dd: cap / (2.0 * N) for dd in d["dam_ids"]}}
        a1c.solve()
        assert a1c.solve_result == "solved"
        wc = a1c.get_variable("w").get_values().to_pandas()
        wc.columns = ["c"]
        cc = wc["c"].reindex(str_ids).to_numpy()
        cp = threshold_and_renormalize(cc, sex, RHO)
        ss = np.where((sex == 1) & (cp > 0))[0]
        sd = np.where((sex == 0) & (cp > 0))[0]
        ns = round_to_target(cp[ss] * 2.0 * N, N)
        nd = round_to_target_capped(cp[sd] * 2.0 * N, N, cap)
        w_int = np.zeros(len(sex))
        w_int[ss] = ns / (2.0 * N)
        w_int[sd] = nd / (2.0 * N)
        row["f1capped_gain"] = (float(mu[ss] @ ns + mu[sd] @ nd)
                                / (2.0 * N)) - d["pop_mean"]
        row["f1capped_real_theta"] = 0.5 * float(w_int @ G @ w_int)
        print(f"  F1-capped: gain={row['f1capped_gain']:.4f} "
              f"real_theta={row['f1capped_real_theta']:.5f}")

        # (c) F3-sparse at this cap + free-axis width
        a3 = setup_f3(d, N, cap)
        a3.option["solver"] = "gurobi"
        log = solver_log_path("capd_f3_sparse", cap)
        a3.option["gurobi_options"] = (
            f"outlev=0 timelimit=1800 logfile={log}")
        a3.param["theta"] = THETA
        t0 = time.time()
        a3.solve()
        row["f3_status"] = a3.solve_result
        row["f3_time"] = time.time() - t0
        if a3.solve_result in ("solved", "limit"):
            M3 = extract_M(a3, d)
            stats = realized(M3, d["G_ds"], d["mu_d"], d["mu_s"],
                             d["pop_mean"])
            row["f3_gain"] = stats["genetic_gain"]
            amin, amax = free_axis_width(d, M3, N)
            row["f3_freeaxis_min"] = amin
            row["f3_freeaxis_max"] = amax
            row["f3_freeaxis_width"] = amax - amin
            print(f"  F3: gain={stats['genetic_gain']:.4f} "
                  f"[{a3.solve_result}] free-axis width="
                  f"{amax - amin:.3f} ({row['f3_time']:.0f}s)")
        a3.close()

        # (d) F2-sparse at this cap
        a2 = setup_f2(d, N, cap)
        a2.option["solver"] = "gurobi"
        log = solver_log_path("capd_f2_sparse", cap)
        a2.option["gurobi_options"] = (
            f"outlev=0 timelimit=600 logfile={log}")
        a2.param["c_bar"] = CBAR_O
        a2.solve()
        if a2.solve_result in ("solved", "limit"):
            M2 = extract_M(a2, d)
            stats = realized(M2, d["G_ds"], d["mu_d"], d["mu_s"],
                             d["pop_mean"])
            row["f2_gain"] = stats["genetic_gain"]
            row["f2_sires"] = stats["sires_used"]
            row["f2_max_share_pct"] = (
                100.0 * stats["max_sire_use"] / stats["total_matings"])
            print(f"  F2: gain={stats['genetic_gain']:.4f} "
                  f"sires={stats['sires_used']} "
                  f"max_share={row['f2_max_share_pct']:.0f}%")
        a2.close()

        rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    a1c.close()

    df = pd.DataFrame(rows)
    print(f"\nsaved -> {out_csv}")
    with pd.option_context("display.max_columns", None,
                           "display.width", 250):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
