"""F2 sensitivity to per-sire cap on QTLMAS2010.

Tests whether F2's joint advantage over F1 survives when sire concentration
is bounded. Sweeps Cap_s in {5, 10, 15, 25, no-cap} at fixed c_bar=-0.10,
N=150, kappa_d=3. The model is built once; only Cap_s is updated each round.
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

N_MATINGS = 150
KAPPA_D = 3
C_BAR = -0.10
CAP_S_VALUES = [5, 10, 15, 25, N_MATINGS]   # last entry => effectively no cap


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

    G_cross = G[np.ix_(sire_pos, dam_pos)]
    mu_s = mu[sire_pos]
    mu_d = mu[dam_pos]
    G_ds = G_cross.T

    print("building AMPL F2 model (one-time setup)")
    t0 = time.time()
    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f2_joint.mod"))
    ampl.set["SIRES"] = sire_ids
    ampl.set["DAMS"] = dam_ids
    ampl.param["mu_s"] = dict(zip(sire_ids, mu_s.tolist()))
    ampl.param["mu_d"] = dict(zip(dam_ids, mu_d.tolist()))
    df_a = pd.DataFrame(G_cross, index=sire_ids, columns=dam_ids)
    ampl.get_parameter("a").set_values(df_a)
    ampl.param["N"] = N_MATINGS
    ampl.param["c_bar"] = C_BAR
    ampl.param["Cap_d"] = {d: KAPPA_D for d in dam_ids}
    print(f"  setup time: {time.time()-t0:.1f}s")

    ampl.option["solver"] = "gurobi"

    s_idx = {s: i for i, s in enumerate(sire_ids)}
    d_idx = {d: i for i, d in enumerate(dam_ids)}

    rows = []
    for cap in CAP_S_VALUES:
        label = "no cap" if cap == N_MATINGS else f"Cap_s={cap}"
        print(f"\n--- F2 with {label} ---")
        log = solver_log_path("f2_capsweep", cap)
        ampl.option["gurobi_options"] = f"outlev=0 timelimit=1800 logfile={log}"
        ampl.param["Cap_s"] = {s: cap for s in sire_ids}
        t0 = time.time()
        ampl.solve()
        elapsed = time.time() - t0
        print(f"  solve_time={elapsed:.1f}s  result={ampl.solve_result}")
        if ampl.solve_result not in ("solved", "limit"):
            print(f"  SKIP: {ampl.solve_result}")
            continue

        nz_df = ampl.get_data("{(i,j) in {SIRES,DAMS}: x[i,j] > 0.5} x[i,j]").to_pandas()
        nz_df.columns = ["x"]
        M = np.zeros((n_d, n_s), dtype=int)
        for (s, d), row in nz_df.iterrows():
            M[d_idx[d], s_idx[s]] = int(round(row["x"]))

        total_matings = int(M.sum())
        sum_a = float(np.sum(G_ds * M))
        avg_pair_a = sum_a / total_matings if total_matings else float("nan")
        bv_sum = float(np.sum((mu_d[:, None] + mu_s[None, :]) / 2.0 * M))
        avg_bv = bv_sum / total_matings if total_matings else float("nan")
        genetic_gain = avg_bv - pop_mean
        sire_use = M.sum(axis=0)
        dam_use = M.sum(axis=1)
        # realised parental coancestry 0.5 w'Gw of the plan
        w = np.zeros(len(sex))
        w[sire_pos] = sire_use / (2.0 * total_matings)
        w[dam_pos] = dam_use / (2.0 * total_matings)
        real_parental = 0.5 * float(w @ G @ w)

        rows.append({
            "real_parental": real_parental,
            "Cap_s": "inf" if cap == N_MATINGS else cap,
            "matings": total_matings,
            "avg_pair_a": avg_pair_a,
            "genetic_gain": genetic_gain,
            "sires_used": int((sire_use > 0).sum()),
            "max_sire_use": int(sire_use.max()),
            "dams_used": int((dam_use > 0).sum()),
            "solve_time": elapsed,
        })
        print(f"  gain={genetic_gain:.4f}  pair_a={avg_pair_a:.4f}  "
              f"sires_used={int((sire_use>0).sum())}  max_sire_use={int(sire_use.max())}")

    print()
    print("=" * 90)
    print(f"F2 per-sire cap sensitivity at c_bar={C_BAR}, N={N_MATINGS}, kappa_d={KAPPA_D}")
    print("=" * 90)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    f1_path = RESULTS / "f1_stage2_qtlmas2010.npz"
    if f1_path.exists():
        f1 = np.load(f1_path)
        print()
        print("F1 reference (same N=150):")
        for v in ["F1-clean", "F1-GOCSMA-bin", "F1-GOCSMA-int"]:
            print(f"  {v:<16} gain={float(f1[f'{v}_genetic_gain']):.4f}  "
                  f"pair_a={float(f1[f'{v}_avg_pair_a']):.4f}")

    out_csv = RESULTS / "f2_capsire_sweep.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nsaved -> {out_csv}")


if __name__ == "__main__":
    main()
