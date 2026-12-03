"""Rounding of continuous OCS contributions with optiSel's own function noffspring().

For each budget theta, stage 1 (continuous OCS with the limits per animal, the same
model as the bounded pipeline) is solved once. Its contributions are rounded by
optiSel's noffspring(), deterministically (random = FALSE) and with the package
default (random = TRUE, n_draws seeds), through MoBPS/optisel_noffspring.R. Each
rounded plan is evaluated on the mating counts: gain, group coancestry, matings of
the most used dam, and the relaxation bound on what any plan in whole matings could
add at the group coancestry the plan realizes.

The bound at a coancestry c other than theta is the Lagrangian bound of
relaxation_ceilings.py evaluated at c with the multiplier and the point of the
solve at theta. Weak duality holds for any multiplier, so the bound is valid for
every c; it is exact to first order near theta and loose far from it.

Usage:
    python scripts/leakage/optisel_rounding.py data/qtlmas2010.npz --N 150
    python scripts/leakage/optisel_rounding.py data/qtlmas2010.npz --N 30 --tag n30

Saves (resume-safe by theta):
    results/<dataset>[_tag]/optisel_rounding.csv        one row per theta and draw
"""
from pathlib import Path
import argparse
import os
import subprocess
import tempfile
import numpy as np
import pandas as pd
from amplpy import AMPL

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[2] / "scripts" / _d)
                 for _d in ("lib", "crosspop", "leakage")]
from ocs_utils import solver_log_path
from run_pareto_sweep_dataset import build_data
from relaxation_ceilings import lagrangian_bound, THETAS

ROOT = Path(__file__).resolve().parents[2]
RSCRIPT = os.environ.get("OCS_RSCRIPT", r"C:\Program Files\R\R-4.6.0\bin\Rscript.exe")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--kappa", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--draws", type=int, default=100)
    args = ap.parse_args()

    npz_path = Path(args.npz).resolve()
    dataset = npz_path.stem + (f"_{args.tag}" if args.tag else "")
    out_dir = ROOT / "results" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "optisel_rounding.csv"
    N, kappa = args.N, args.kappa

    rows, done = [], set()
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        rows = old.to_dict("records")
        done = {round(float(t), 6) for t in old.theta.unique()}
    todo = [t for t in THETAS if round(t, 6) not in done]
    if not todo:
        print("all thetas done")
        return

    d = build_data(npz_path)
    G, sex, ids = d["G"], d["sex"], d["str_ids"]
    mu_c = d["mu"] - d["pop_mean"]
    ub = np.where(sex == 0, kappa / (2.0 * N), 0.5)
    eig_neg = max(0.0, -float(np.linalg.eigvalsh(G)[0]))
    sex_lab = np.where(sex == 0, "female", "male")
    pos = {k: i for i, k in enumerate(ids)}

    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs_capped.mod"))
    a1.set["SIRES"] = d["sire_ids"]
    a1.set["DAMS"] = d["dam_ids"]
    a1.param["mu"] = dict(zip(ids, mu_c.tolist()))
    a1.get_parameter("A").set_values(pd.DataFrame(G, index=ids, columns=ids))
    a1.param["w_ub"] = {**{s: 0.5 for s in d["sire_ids"]}, **{dd: kappa / (2.0 * N) for dd in d["dam_ids"]}}
    a1.option["solver"] = "gurobi"

    for theta in todo:
        log = solver_log_path(f"{dataset}_optisel_rounding", theta)
        Path(log).unlink(missing_ok=True)
        a1.option["gurobi_options"] = f"outlev=0 timelimit=900 barqcptol=1e-10 qcpdual=1 logfile={log}"
        a1.param["c_bar"] = 2.0 * theta
        a1.solve()
        if a1.solve_result not in ("solved", "solved?"):
            print(f"  theta={theta}: stage 1 {a1.solve_result}")
            continue
        wdf = a1.get_variable("w").get_values().to_pandas()
        wdf.columns = ["w"]
        w0 = np.clip(wdf["w"].reindex(ids).to_numpy(), 0.0, ub)
        lam = abs(float(a1.get_constraint("Coancestry_Bound").dual()))
        cont_gain = float(mu_c @ w0)

        with tempfile.TemporaryDirectory() as td:
            fin, fout = Path(td) / "in.csv", Path(td) / "out.csv"
            pd.DataFrame({"theta": theta, "Indiv": ids, "Sex": sex_lab, "oc": w0}).to_csv(fin, index=False)
            subprocess.run([RSCRIPT, str(ROOT / "MoBPS" / "optisel_noffspring.R"), str(fin), str(fout),
                            str(N), str(args.draws)], check=True, capture_output=True, text=True)
            cnt = pd.read_csv(fout)

        for draw, g in cnt.groupby("draw"):
            n = np.zeros(len(ids))
            n[[pos[k] for k in g.Indiv]] = g.nOff.to_numpy()
            assert n[sex == 0].sum() == N and n[sex == 1].sum() == N, "counts do not sum to N per sex"
            w = n / (2.0 * N)
            coanc = 0.5 * float(w @ G @ w)
            gain = float(mu_c @ w)
            bound_real = lagrangian_bound(mu_c, G, w0, lam, 2.0 * coanc, sex, ub, eig_neg)
            bound_theta = lagrangian_bound(mu_c, G, w0, lam, 2.0 * theta, sex, ub, eig_neg)
            rows.append({"dataset": dataset, "N": N, "theta": theta, "draw": int(draw),
                         "rule": "deterministic" if draw == 0 else "random",
                         "coancestry": coanc, "excess_pct": 100.0 * (coanc - theta) / theta,
                         "gain": gain, "continuous_gain": cont_gain, "multiplier": lam,
                         "relaxation_gain_theta": bound_theta, "relaxation_gain_realized": bound_real,
                         "bound_realized_pct": 100.0 * (bound_real - gain) / gain,
                         "bound_theta_pct": 100.0 * (bound_theta - gain) / gain if coanc <= theta else float("nan"),
                         "max_dam_use": int(n[sex == 0].max()), "dams_used": int((n[sex == 0] > 0).sum()),
                         "sires_used": int((n[sex == 1] > 0).sum())})
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        det = [r for r in rows if r["theta"] == theta and r["draw"] == 0][0]
        rnd = pd.DataFrame([r for r in rows if r["theta"] == theta and r["draw"] > 0])
        print(f"  theta={theta}: deterministic {det['excess_pct']:+.1f}% of theta, bound at realized "
              f"{det['bound_realized_pct']:.2f}%; random {rnd.excess_pct.min():+.1f} to {rnd.excess_pct.max():+.1f}%, "
              f"over budget in {100 * (rnd.excess_pct > 0).mean():.0f}% of draws, bound at realized up to "
              f"{rnd.bound_realized_pct.max():.2f}%; max dam use {int(max(det['max_dam_use'], rnd.max_dam_use.max()))}")
    a1.close()
    print(f"saved -> {out_csv}")


if __name__ == "__main__":
    main()
