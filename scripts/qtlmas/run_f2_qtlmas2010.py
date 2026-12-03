"""F2 on QTLMAS2010: joint OCS + MA via linear MIP.

Maximizes expected genetic merit over all 3226 candidates jointly with
mate allocation, subject to a linear offspring-coancestry bound. No
sequential rounding step, selection and allocation are decided together.

Compared head-to-head against F1 stage 2 at the same coancestry budget.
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
from ocs_utils import solver_log_path

ROOT = Path(__file__).resolve().parents[2]
NPZ_DATA = ROOT / "data" / "qtlmas2010.npz"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

N_MATINGS = 150     # total matings (matches F1 setup)
KAPPA_D = 3         # max matings per dam (matches GOCSMA convention)
C_BAR = -0.10       # offspring relationship bound (matches F1-GOCSMA-bin realized -0.106)


def main():
    print(f"loading {NPZ_DATA.name}")
    data = np.load(NPZ_DATA)
    ids, sex, mu, G = data["ids"], data["sex"], data["mu"], data["G"]
    pop_mean = float(mu.mean())
    str_ids = [str(int(i)) for i in ids]

    sire_pos = np.where(sex == 1)[0]
    dam_pos = np.where(sex == 0)[0]
    sire_ids = [str_ids[k] for k in sire_pos]
    dam_ids = [str_ids[k] for k in dam_pos]
    n_s, n_d = len(sire_ids), len(dam_ids)
    print(f"  sires={n_s}  dams={n_d}  pairs={n_s*n_d:,}")

    G_cross = G[np.ix_(sire_pos, dam_pos)]   # (sires, dams)
    mu_s = mu[sire_pos]
    mu_d = mu[dam_pos]

    print("building AMPL F2 model")
    t0 = time.time()
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f2_joint.mod"))
    ampl.set["SIRES"] = sire_ids
    ampl.set["DAMS"] = dam_ids
    ampl.param["mu_s"] = dict(zip(sire_ids, mu_s.tolist()))
    ampl.param["mu_d"] = dict(zip(dam_ids, mu_d.tolist()))

    print(f"  loading cross G ({n_s} x {n_d}) into param a")
    t1 = time.time()
    df_a = pd.DataFrame(G_cross, index=sire_ids, columns=dam_ids)
    ampl.get_parameter("a").set_values(df_a)
    print(f"  a loaded in {time.time()-t1:.1f}s")

    ampl.param["N"] = N_MATINGS
    ampl.param["c_bar"] = C_BAR
    ampl.param["Cap_s"] = {s: N_MATINGS for s in sire_ids}   # effectively no per-sire cap
    ampl.param["Cap_d"] = {d: KAPPA_D for d in dam_ids}

    print(f"setup time: {time.time()-t0:.1f}s")
    print(f"solving F2 (N={N_MATINGS}, c_bar={C_BAR}, kappa_d={KAPPA_D})")

    log = solver_log_path("f2", C_BAR)
    ampl.option["solver"] = "gurobi"
    ampl.option["gurobi_options"] = f"outlev=1 timelimit=1800 logfile={log}"
    print(f"  log -> {log}")

    t0 = time.time()
    ampl.solve()
    elapsed = time.time() - t0
    print(f"solve_time={elapsed:.1f}s  result={ampl.solve_result}")
    if ampl.solve_result not in ("solved", "limit"):
        raise SystemExit(f"unexpected result {ampl.solve_result}")

    obj = ampl.get_objective("Genetic_Gain").value()

    # Pull only nonzero x via AMPL filter, avoids materializing 2.6M zeros
    nz_df = ampl.get_data("{(i,j) in {SIRES,DAMS}: x[i,j] > 0.5} x[i,j]").to_pandas()
    nz_df.columns = ["x"]

    s_idx = {s: i for i, s in enumerate(sire_ids)}
    d_idx = {d: i for i, d in enumerate(dam_ids)}
    M = np.zeros((n_d, n_s), dtype=int)
    for (s, d), row in nz_df.iterrows():
        M[d_idx[d], s_idx[s]] = int(round(row["x"]))

    G_ds = G_cross.T
    total_matings = int(M.sum())
    sum_a = float(np.sum(G_ds * M))
    avg_pair_a = sum_a / total_matings
    avg_F = avg_pair_a / 2.0
    bv_sum = float(np.sum((mu_d[:, None] + mu_s[None, :]) / 2.0 * M))
    avg_bv = bv_sum / total_matings
    genetic_gain = avg_bv - pop_mean
    sires_used = int((M.sum(axis=0) > 0).sum())
    dams_used = int((M.sum(axis=1) > 0).sum())

    print()
    print(f"obj sum ((mu_s+mu_d)/2 * x)  = {obj:.4f}")
    print(f"avg offspring BV             = {avg_bv:.4f}")
    print(f"avg pair relationship a      = {avg_pair_a:.6f}   (bound <= {C_BAR})")
    print(f"avg offspring inbreeding F   = {avg_F:.6f}")
    print(f"genetic gain                 = {genetic_gain:.4f}")
    print(f"total matings                = {total_matings}")
    print(f"sires used                   = {sires_used} / {n_s}")
    print(f"dams used                    = {dams_used} / {n_d}")

    out = RESULTS / "f2_qtlmas2010.npz"
    np.savez(out, M=M, sire_ids=np.array(sire_ids), dam_ids=np.array(dam_ids),
             obj=obj, avg_pair_a=avg_pair_a, avg_F=avg_F, avg_bv=avg_bv,
             genetic_gain=genetic_gain, total_matings=total_matings,
             sires_used=sires_used, dams_used=dams_used,
             solve_time=elapsed, c_bar=C_BAR, N=N_MATINGS, kappa_d=KAPPA_D)
    print(f"saved -> {out}")

    f1_path = RESULTS / "f1_stage2_qtlmas2010.npz"
    if f1_path.exists():
        f1 = np.load(f1_path)
        print()
        print("=" * 80)
        print(f"Comparison at c_bar={C_BAR}, N={N_MATINGS}, kappa_d={KAPPA_D}")
        print("=" * 80)
        rows = []
        for variant in ["F1-clean", "F1-GOCSMA-bin", "F1-GOCSMA-int"]:
            rows.append({
                "variant": variant,
                "avg_pair_a": float(f1[f"{variant}_avg_pair_a"]),
                "genetic_gain": float(f1[f"{variant}_genetic_gain"]),
                "matings": int(f1[f"{variant}_total_matings"]),
            })
        rows.append({
            "variant": "F2",
            "avg_pair_a": avg_pair_a,
            "genetic_gain": genetic_gain,
            "matings": total_matings,
        })
        df = pd.DataFrame(rows)
        print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
