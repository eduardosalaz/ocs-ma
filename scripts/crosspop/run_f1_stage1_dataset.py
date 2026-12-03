"""F1 stage 1 (continuous OCS QCQP) on any dataset .npz.

Usage:
    python scripts/crosspop/run_f1_stage1_dataset.py data/mobps_small.npz [--theta 0.01]

Solves the same problem optiSel does:
    max  mu' c   s.t.  0.5 c' G c <= theta,
                       sum_S c = 0.5, sum_D c = 0.5,  c >= 0.
Saves results/f1_stage1_<dataset>.npz with c, obj, half_coanc.
"""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd
from amplpy import AMPL

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]  # shared helpers and cross-imported drivers
from ocs_utils import load_data, solver_log_path

ROOT = Path(__file__).resolve().parents[2]
RHO = 1e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="path to dataset .npz")
    ap.add_argument("--theta", type=float, default=0.01)
    args = ap.parse_args()

    npz_path = Path(args.npz).resolve()
    dataset = npz_path.stem
    print(f"loading {npz_path}")
    d = load_data(npz_path)
    sex, mu, G = d["sex"], d["mu"], d["G"]
    pop_mean = float(mu.mean())
    n = len(sex)
    str_ids = [f"i{int(k)}" for k in d["ids"]]
    sire_ids = [str_ids[k] for k in range(n) if sex[k] == 1]
    dam_ids = [str_ids[k] for k in range(n) if sex[k] == 0]
    print(f"  n={n}  sires={len(sire_ids)}  dams={len(dam_ids)}  pop_mean={pop_mean:.4f}")

    ampl = AMPL()
    ampl.read(str(ROOT / "models" / "f1_ocs.mod"))
    ampl.set["SIRES"] = sire_ids
    ampl.set["DAMS"] = dam_ids
    ampl.param["mu"] = dict(zip(str_ids, mu.tolist()))
    df_A = pd.DataFrame(G, index=str_ids, columns=str_ids)
    ampl.get_parameter("A").set_values(df_A)
    ampl.param["c_bar"] = 2.0 * args.theta

    log = solver_log_path("f1_stage1_dataset", dataset, args.theta)
    ampl.option["solver"] = "gurobi"
    ampl.option["gurobi_options"] = f"outlev=1 timelimit=1800 logfile={log}"
    print(f"  log -> {log}")

    t0 = time.time()
    ampl.solve()
    elapsed = time.time() - t0
    if ampl.solve_result != "solved":
        raise SystemExit(f"solver returned {ampl.solve_result}")

    obj = ampl.get_objective("Genetic_Gain").value()
    w_df = ampl.get_variable("w").get_values().to_pandas()
    w_df.columns = ["c"]
    c = w_df["c"].reindex(str_ids).to_numpy()
    half_coanc = 0.5 * float(c @ G @ c)
    sum_sires = float(c[sex == 1].sum())
    sum_dams = float(c[sex == 0].sum())
    sel = c > RHO
    print()
    print(f"obj mu'c          = {obj:.4f}")
    print(f"selection diff    = {obj - pop_mean:.4f}")
    print(f"0.5 c'Gc          = {half_coanc:.6f}  (target <= {args.theta})")
    print(f"sum sires/dams    = {sum_sires:.6f} / {sum_dams:.6f}")
    print(f"max c             = {c.max():.6f}")
    print(f"selected (rho={RHO}) = {sel.sum()}  ({(sel & (sex==1)).sum()} sires, {(sel & (sex==0)).sum()} dams)")
    print(f"solve_time        = {elapsed:.1f}s")

    out = ROOT / "results" / f"f1_stage1_{dataset}.npz"
    np.savez(out, ids=d["ids"], sex=sex, c=c, theta=args.theta, rho=RHO,
             obj=obj, half_coanc=half_coanc, solve_time=elapsed)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
