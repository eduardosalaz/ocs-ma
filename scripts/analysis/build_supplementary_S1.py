"""Build supplementary Table S1: per-cell F3 incumbents/bounds + worst-case
F1-clean dominance margins.

For each (population, theta_p) cell of the F1-vs-F3 matched-parental
sweep, computes:
  - F3-sparse incumbent (best_obj from solver log)
  - F3-sparse best_bound (from solver log)
  - F3 final gap %
  - max_gain_rise = (best_bound - best_obj) / N  (the most F3 could improve)
  - F1-clean gain (from f1_pareto_sweep.csv / pareto_sweep.csv)
  - F3-sparse gain (already in pareto sweep CSVs)
  - F1 - F3 dominance (Table 4 entries)
  - worst-case margin = (F1 - F3) - max_gain_rise

Reads:
  results/f3_qtlmas_sweep_gaps.csv
  results/f3_field_sweep_gaps.csv
  results/f3_nucleus_sweep_gaps.csv
  results/f1_vs_f3_matched_parental.csv

Writes:
  results/supplementary_S1_f3_bounds.csv   (clean tabular form)
  prints LaTeX-ready table body to stdout
"""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

THETA_RE = re.compile(r"_(\d+p\d+)\.log$")

POPS = [
    ("qtlmas2010",        "f3_qtlmas_sweep_gaps.csv",   150),
    ("mobps_field_500",   "f3_field_sweep_gaps.csv",    500),
    ("mobps_nucleus_500", "f3_nucleus_sweep_gaps.csv",  500),
]


def theta_from_logname(name):
    m = THETA_RE.search(name)
    if not m:
        return None
    return float(m.group(1).replace("p", "."))


def main():
    matched = pd.read_csv(RESULTS / "f1_vs_f3_matched_parental.csv")
    matched = matched[matched.F3_match].copy()

    rows = []
    for pop, gap_csv, N in POPS:
        g = pd.read_csv(RESULTS / gap_csv)
        g["theta"] = g["log_file"].apply(theta_from_logname)
        g = g.dropna(subset=["theta"]).sort_values("theta")

        for _, r in g.iterrows():
            theta = float(r["theta"])
            m = matched[(matched.population == pop) &
                        (matched.theta.between(theta - 1e-6, theta + 1e-6))]
            if len(m) == 0:
                continue
            mr = m.iloc[0]
            best_obj = float(r["best_obj"])
            best_bnd = float(r["best_bound"])
            max_rise = (best_bnd - best_obj) / N
            f1_gain = float(mr["F1_gain"])
            f3_gain = float(mr["F3_gain"])
            dominance = f1_gain - f3_gain
            worst_margin = dominance - max_rise
            rows.append({
                "population": pop,
                "theta_p": theta,
                "N": N,
                "termination": r["status"],
                "F3_incumbent": best_obj,
                "F3_best_bound": best_bnd,
                "gap_pct": float(r["final_gap_pct"]),
                "max_gain_rise": max_rise,
                "F1_gain": f1_gain,
                "F3_gain": f3_gain,
                "F1_minus_F3": dominance,
                "worst_case_margin": worst_margin,
            })

    df = pd.DataFrame(rows)
    out = RESULTS / "supplementary_S1_f3_bounds.csv"
    df.to_csv(out, index=False)
    print(f"saved -> {out}")
    print()
    with pd.option_context("display.float_format", "{:.4f}".format,
                           "display.width", 200):
        print(df.to_string(index=False))

    # find smallest worst-case margin per population
    print("\n=== Smallest worst-case dominance margin per population ===")
    for pop in df["population"].unique():
        sub = df[df.population == pop]
        idx = sub["worst_case_margin"].idxmin()
        r = sub.loc[idx]
        print(f"  {pop}: {r['worst_case_margin']:.3f} TBV at theta_p={r['theta_p']:.4f}")


if __name__ == "__main__":
    main()
