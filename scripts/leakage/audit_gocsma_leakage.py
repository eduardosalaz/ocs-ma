"""Audit GOCSMA-style stage 2 for realized parental-coancestry drift.

The GOCSMA MA stage (Waldmann 2025; f1_ma_gocsma.mod) minimises an
OC-weighted coancestry over M with a per-dam cap only: no fixed total
and no per-sire/per-dam marginal targets from stage 1. The realised
contribution vector of its plan can therefore drift from the stage-1
OCS solution, and with it the realised parental coancestry 0.5 w'Gw
that the stage-1 constraint bounded at theta. GOCSMA reports realised
pair-based future coancestry, not realised w'Gw, so this drift is
invisible in its published outputs.

For each theta this script runs stage 1 (uncapped f1_ocs.mod, exactly
as GOCSMA does), thresholds + renormalises, then solves both GOCSMA
variants (binary M_cap=1, integer M_cap=3) and reports the realised
0.5 w'Gw of each plan against theta, plus dam-cap compliance (holds by
construction here) and plan size.

Writes results/gocsma_leakage_audit.csv.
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
    load_data, split_by_sex, threshold_and_renormalize, solver_log_path,
)

ROOT = Path(__file__).resolve().parents[2]
THETA_VALUES = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]
RHO = 1e-4
KAPPA_D = 3


def main():
    d = load_data(ROOT / "data" / "qtlmas2010.npz")
    sex, mu, G = d["sex"], d["mu"], d["G"]
    pop_mean = float(mu.mean())
    str_ids = [f"i{int(k)}" for k in d["ids"]]
    sire_pos, dam_pos = split_by_sex(sex)

    print("building F1 stage 1 (uncapped, GOCSMA convention)")
    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs.mod"))
    a1.set["SIRES"] = [str_ids[k] for k in sire_pos]
    a1.set["DAMS"] = [str_ids[k] for k in dam_pos]
    a1.param["mu"] = dict(zip(str_ids, mu.tolist()))
    a1.get_parameter("A").set_values(
        pd.DataFrame(G, index=str_ids, columns=str_ids))
    a1.option["solver"] = "gurobi"

    rows = []
    for theta in THETA_VALUES:
        log = solver_log_path("audit_gocsma_stage1", theta)
        a1.option["gurobi_options"] = f"outlev=0 timelimit=600 logfile={log}"
        a1.param["c_bar"] = 2.0 * theta
        t0 = time.time()
        a1.solve()
        if a1.solve_result != "solved":
            print(f"theta={theta}: stage1 {a1.solve_result}")
            continue
        w_df = a1.get_variable("w").get_values().to_pandas()
        w_df.columns = ["c"]
        c = w_df["c"].reindex(str_ids).to_numpy()
        c_post = threshold_and_renormalize(c, sex, RHO)
        sel_s = np.where((sex == 1) & (c_post > 0))[0]
        sel_d = np.where((sex == 0) & (c_post > 0))[0]
        sel_sires = [str_ids[k] for k in sel_s]
        sel_dams = [str_ids[k] for k in sel_d]
        G_sub_ds = G[np.ix_(sel_d, sel_s)]
        print(f"theta={theta}: stage1 {time.time()-t0:.1f}s, "
              f"sel {len(sel_s)}+{len(sel_d)}")

        for m_cap, variant in ((1, "GOCSMA-bin"), (3, "GOCSMA-int")):
            a2 = AMPL()
            a2.read(str(ROOT / "models" / "f1_ma_gocsma.mod"))
            a2.set["DAMS_SEL"] = sel_dams
            a2.set["SIRES_SEL"] = sel_sires
            a2.param["H"] = {(dd, s): float(G_sub_ds[i, j])
                             for i, dd in enumerate(sel_dams)
                             for j, s in enumerate(sel_sires)}
            a2.param["c_d"] = {str_ids[k]: float(c_post[k]) for k in sel_d}
            a2.param["c_s"] = {str_ids[k]: float(c_post[k]) for k in sel_s}
            a2.param["kappa_d"] = KAPPA_D
            a2.param["M_cap"] = m_cap
            log2 = solver_log_path(f"audit_gocsma_ma_{variant}", theta)
            a2.option["solver"] = "highs"
            a2.option["highs_options"] = f"outlev=0 logfile={log2}"
            a2.solve()
            if a2.solve_result != "solved":
                print(f"  {variant}: {a2.solve_result}")
                a2.close()
                continue
            M_df = a2.get_variable("M").get_values().to_pandas()
            M_df.columns = ["M"]
            ssi = {s: j for j, s in enumerate(sel_sires)}
            ddi = {dd: i for i, dd in enumerate(sel_dams)}
            M = np.zeros((len(sel_dams), len(sel_sires)), dtype=int)
            for (dd, s), r in M_df.iterrows():
                v = int(round(r["M"]))
                if v > 0:
                    M[ddi[dd], ssi[s]] = v
            a2.close()

            total = int(M.sum())
            if total == 0:
                continue
            w = np.zeros(len(sex))
            w[sel_s] = M.sum(axis=0) / (2.0 * total)
            w[sel_d] = M.sum(axis=1) / (2.0 * total)
            real_parental = 0.5 * float(w @ G @ w)
            pair_a = float(np.sum(G_sub_ds * M)) / total
            gain = (float(np.sum(
                (mu[sel_d][:, None] + mu[sel_s][None, :]) / 2.0 * M))
                / total) - pop_mean
            rows.append({
                "variant": variant, "theta": theta,
                "total_matings": total,
                "real_parental": real_parental,
                "drift_abs": real_parental - theta,
                "drift_rel_pct": 100.0 * (real_parental - theta) / theta,
                "avg_pair_a": pair_a,
                "genetic_gain": gain,
                "sires_used": int((M.sum(axis=0) > 0).sum()),
                "max_sire_use": int(M.sum(axis=0).max()),
                "dams_used": int((M.sum(axis=1) > 0).sum()),
                "max_dam_use": int(M.sum(axis=1).max()),
            })
            print(f"  {variant}: total={total}  real_par={real_parental:.5f} "
                  f"(drift {100*(real_parental-theta)/theta:+.1f}%)  "
                  f"gain={gain:.4f}  max_dam={int(M.sum(axis=1).max())}")
    a1.close()

    df = pd.DataFrame(rows)
    out = ROOT / "results" / "gocsma_leakage_audit.csv"
    df.to_csv(out, index=False)
    print(f"\nsaved -> {out}")
    with pd.option_context("display.max_columns", None, "display.width", 250,
                           "display.float_format", "{:.5f}".format):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
