"""Certified ceiling on the dense-F3 surplus over F1-capped (QTLMAS2010).

run_f3_dense_matched.py certifies F3-dense >= F1-capped by warm-starting
dense F3 at the matched theta with the F1-capped plan. In the cells that
end at the time limit the reported surplus (incumbent minus F1-capped) is
a lower bound on the true surplus. This script extracts the final Gurobi
dual bound from every solve of the same model (the cold pass with
mip:bestobjstop and the warm-started pass; identical f3_joint.mod, N,
caps and theta_matched, so each bound is valid for the cell) and turns
the tightest one into a certified ceiling:

    ceiling = (best_bound / N - mean_TBV) - F1-capped gain.

Writes results/f3_dense_matched_bounds.csv and prints the table used in
the manuscript (matched comparison table, dense columns, and the
"surplus at most ..." sentences).
"""
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
LOGS = R / "logs"
N = 150

d = np.load(ROOT / "data" / "qtlmas2010.npz", allow_pickle=True)
mean_tbv = float(d["tbv"].mean()) if "tbv" in d.files else float(d["mu"].mean())

dm = pd.read_csv(R / "f3_dense_matched.csv")
pat = re.compile(r"Best objective ([0-9.e+-]+), best bound ([0-9.e+-]+), gap ([0-9.]+)%")
rows = []
for _, r in dm.iterrows():
    tag = f"{r.theta_grid:g}".replace(".", "p")
    bounds = {}
    for suffix in ("", "_ws"):
        f = LOGS / f"qtlmas2010_f3_dense_matched{suffix}_{tag}.log"
        if not f.exists():
            continue
        found = pat.findall(f.read_text(errors="ignore"))
        if found:
            # one log may hold several solve blocks (a rejected start, then
            # the accepted one); every block solves the same model, so every
            # final bound is valid. Keep the tightest.
            bounds[suffix or "cold"] = min(float(b) for _, b, _ in found)
    if not bounds:
        sys.exit(f"no bound found for theta {r.theta_grid}")
    best_bound = min(bounds.values())
    src = min(bounds, key=bounds.get)
    bound_gain = best_bound / N - mean_tbv
    ceiling = bound_gain - r.f1_capped_gain
    rows.append({"theta_grid": r.theta_grid, "theta_matched": r.theta_matched,
                 "status": r.status, "f1_capped_gain": r.f1_capped_gain,
                 "f3_dense_gain": r.f3_dense_gain,
                 "surplus_found": r.f3dense_minus_f1capped,
                 "best_bound_obj": best_bound, "bound_source": src,
                 "f3_dense_bound_gain": bound_gain,
                 "surplus_ceiling": ceiling})
out = pd.DataFrame(rows)
out.to_csv(R / "f3_dense_matched_bounds.csv", index=False)
pd.set_option("display.width", 200)
print(f"mean TBV {mean_tbv:.6f}, N = {N}")
print(out[["theta_grid", "status", "f1_capped_gain", "f3_dense_gain", "surplus_found",
           "f3_dense_bound_gain", "surplus_ceiling", "bound_source"]].to_string(index=False))
print(f"\nmax surplus found: {out.surplus_found.max():.4f}; "
      f"max certified ceiling: {out.surplus_ceiling.max():.4f}")
