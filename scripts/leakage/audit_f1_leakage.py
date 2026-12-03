"""Audit F1-clean constraint leakage vs F3's feasible set (referee step 1).

By Proposition 1, F3 maximises gain over integer-marginal w subject to
theta_p, Cap_d, Cap_s. F1-clean's final plan is integer-marginal on the
same 1/(2N) grid, so F1-clean dominance in Table 4 is only possible if
its plans violate F3's feasible set. Two channels:

  (a) realised 0.5 w'Gw > theta_p after threshold + renormalise + round;
  (b) dam usage n_j^d > Cap_d (= 3), which stage 1 and the rounding
      step never see.

Everything downstream of rounding is determined by the marginals alone
(gain and realised parental both factor through w), so this audit re-runs
stage 1 + threshold + rounding per cell and needs no stage-2 ILP solves.

Per cell it reports:
  - realised 0.5 c'Gc at three pipeline points: stage-1 continuous,
    post-threshold-renormalise, post-rounding (the integer plan);
  - overshoot vs theta, decomposed into threshold-step and rounding-step;
  - dam-usage distribution: max, count > kappa, matings on violating dams;
  - gain recomputed from marginals, checked against the published sweep CSV.

Writes results/f1_leakage_audit.csv.

Usage:
    python scripts/leakage/audit_f1_leakage.py
"""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from amplpy import AMPL

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from ocs_utils import (
    load_data, split_by_sex, threshold_and_renormalize,
    round_to_target, solver_log_path,
)

ROOT = Path(__file__).resolve().parents[2]
THETA_VALUES = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]
RHO = 1e-4
KAPPA_D = 3

DATASETS = [
    # (npz path, N matings, sweep CSV with published F1-clean rows)
    ("data/qtlmas2010.npz", 150, "results/pareto_sweep.csv"),
    ("data/mobps_field_500.npz", 500, "results/mobps_field_500/f1_pareto_sweep.csv"),
    ("data/mobps_nucleus_500.npz", 500, "results/mobps_nucleus_500/f1_pareto_sweep.csv"),
]


def published_f1_rows(csv_path):
    df = pd.read_csv(ROOT / csv_path)
    df = df[(df["formulation"] == "F1-clean") & (df["status"] == "solved")]
    return {float(r["theta"]): r for _, r in df.iterrows()}


def audit_dataset(npz_rel, N, sweep_csv):
    npz_path = ROOT / npz_rel
    dataset = npz_path.stem
    print(f"\n=== {dataset}  (N={N}, kappa_d={KAPPA_D}) ===")
    d = load_data(npz_path)
    sex, mu, G = d["sex"], d["mu"], d["G"]
    pop_mean = float(mu.mean())
    n = len(sex)
    str_ids = [f"i{int(k)}" for k in d["ids"]]
    sire_pos, dam_pos = split_by_sex(sex)

    published = published_f1_rows(sweep_csv)

    t0 = time.time()
    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs.mod"))
    a1.set["SIRES"] = [str_ids[k] for k in sire_pos]
    a1.set["DAMS"] = [str_ids[k] for k in dam_pos]
    a1.param["mu"] = dict(zip(str_ids, mu.tolist()))
    a1.get_parameter("A").set_values(pd.DataFrame(G, index=str_ids, columns=str_ids))
    a1.option["solver"] = "gurobi"
    print(f"  stage-1 model setup: {time.time() - t0:.1f}s")

    rows = []
    for theta in THETA_VALUES:
        log = solver_log_path(f"audit_f1_{dataset}", theta)
        a1.option["gurobi_options"] = f"outlev=0 timelimit=600 logfile={log}"
        a1.param["c_bar"] = 2.0 * theta
        t0 = time.time()
        a1.solve()
        et1 = time.time() - t0
        if a1.solve_result != "solved":
            print(f"  theta={theta}: stage1 {a1.solve_result}, skipped")
            rows.append({"dataset": dataset, "theta": theta,
                         "status": f"stage1_{a1.solve_result}"})
            continue

        w_df = a1.get_variable("w").get_values().to_pandas()
        w_df.columns = ["c"]
        c = w_df["c"].reindex(str_ids).to_numpy()

        # Pipeline point 1: stage-1 continuous solution.
        par_stage1 = 0.5 * float(c @ G @ c)

        # Pipeline point 2: threshold at rho, renormalise per sex.
        c_post = threshold_and_renormalize(c, sex, RHO)
        par_post = 0.5 * float(c_post @ G @ c_post)

        # Pipeline point 3: largest-residual rounding to integer matings.
        sel_s = np.where((sex == 1) & (c_post > 0))[0]
        sel_d = np.where((sex == 0) & (c_post > 0))[0]
        n_s_int = round_to_target(c_post[sel_s] * 2.0 * N, N)
        n_d_int = round_to_target(c_post[sel_d] * 2.0 * N, N)
        w_int = np.zeros(n)
        w_int[sel_s] = n_s_int / (2.0 * N)
        w_int[sel_d] = n_d_int / (2.0 * N)
        par_round = 0.5 * float(w_int @ G @ w_int)

        # Channel (a): theta overshoot, decomposed by pipeline step.
        overshoot = par_round - theta
        # Channel (b): dam-cap violations.
        viol_mask = n_d_int > KAPPA_D
        dam_viol_count = int(viol_mask.sum())
        dam_viol_matings = int((n_d_int[viol_mask] - KAPPA_D).sum())
        # Sire usage for completeness (Cap_s = N, never binding).
        max_sire = int(n_s_int.max()) if len(n_s_int) else 0

        # Gain from marginals (factor-through-w identity).
        gain = (float(mu[sel_s] @ n_s_int + mu[sel_d] @ n_d_int)
                / (2.0 * N)) - pop_mean

        pub = published.get(theta)
        pub_gain = float(pub["genetic_gain"]) if pub is not None else np.nan

        row = {
            "dataset": dataset, "theta": theta, "status": "ok",
            "stage1_time": round(et1, 1),
            "par_stage1": par_stage1,
            "par_post_threshold": par_post,
            "par_rounded": par_round,
            "overshoot_abs": overshoot,
            "overshoot_rel_pct": 100.0 * overshoot / theta,
            "overshoot_from_threshold": par_post - par_stage1,
            "overshoot_from_rounding": par_round - par_post,
            "dams_used": int((n_d_int > 0).sum()),
            "min_dams_needed": int(np.ceil(N / KAPPA_D)),
            "max_dam_use": int(n_d_int.max()) if len(n_d_int) else 0,
            "dams_over_cap": dam_viol_count,
            "excess_matings_over_cap": dam_viol_matings,
            "max_sire_use": max_sire,
            "gain_from_marginals": gain,
            "gain_published": pub_gain,
            "gain_repro_diff": gain - pub_gain,
        }
        rows.append(row)
        print(f"  theta={theta}: par(1/2/3)="
              f"{par_stage1:.5f}/{par_post:.5f}/{par_round:.5f}  "
              f"overshoot={overshoot:+.5f} ({row['overshoot_rel_pct']:+.2f}%)  "
              f"max_dam={row['max_dam_use']}  over_cap={dam_viol_count}  "
              f"gain={gain:.4f} (pub {pub_gain:.4f})")
    a1.close()
    return rows


def main():
    pic = "--pic" in sys.argv       # real-genotype cohort, written apart from the paper's three
    datasets = [("data/pic_t5.npz", 150, "results/pic_t5/f1_pareto_sweep.csv")] if pic else DATASETS
    all_rows = []
    for npz_rel, N, sweep_csv in datasets:
        all_rows.extend(audit_dataset(npz_rel, N, sweep_csv))
    df = pd.DataFrame(all_rows)
    out = ROOT / "results" / ("pic_t5/f1_leakage_audit.csv" if pic else "f1_leakage_audit.csv")
    df.to_csv(out, index=False)
    print(f"\nsaved -> {out}")
    with pd.option_context("display.max_columns", None, "display.width", 250,
                           "display.float_format", "{:.5f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
