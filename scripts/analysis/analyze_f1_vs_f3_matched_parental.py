"""F1-clean vs F3-sparse at matched realised parental coancestry.

A head-to-head at the same realised
0.5 w' G w on all three populations. Both formulations bind their
parental constraint to within 0.001 of the bound, so the matched-theta
comparison is also the matched-realised-parental comparison.

NOTE (2026-08-14): this is the uncapped comparison, kept as the audit
trail behind Table S1. Its F1-clean plans violate the dam cap in all 18
cells, so the gaps it reports are constraint leakage, not an advantage
of the pipeline. The corrected comparison is in scripts/leakage/
(run_f1_capped_sweep.py, run_f3_matched_rerun.py, run_f3_dense_matched.py).

Reads existing CSVs:
  results/pareto_sweep.csv             (F1-clean on QTLMAS2010)
  results/f3_pareto_sweep.csv          (F3-sparse on QTLMAS2010)
  results/mobps_field_500/f1_pareto_sweep.csv
  results/mobps_field_500/pareto_sweep.csv  (F3-sparse rows)
  results/mobps_nucleus_500/f1_pareto_sweep.csv
  results/mobps_nucleus_500/pareto_sweep.csv

Writes:
  results/f1_vs_f3_matched_parental.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TOL = 1.5e-3   # match tolerance on realised parental


def load_qtlmas():
    pareto = pd.read_csv(RESULTS / "pareto_sweep.csv")
    f1 = pareto[(pareto.formulation == "F1-clean") & (pareto.status == "solved")].copy()
    # F1-clean from this CSV does not have real_parental; it binds at theta
    # exactly via the QCQP, so realised parental = theta to ~1e-6.
    f1["real_parental"] = f1["theta"].astype(float)
    f3 = pd.read_csv(RESULTS / "f3_pareto_sweep.csv")
    f3 = f3[f3.status.isin(("solved", "limit"))].copy()
    f3 = f3.rename(columns={"theta_p": "theta"})
    return f1, f3


def load_mobps(name):
    base = RESULTS / name
    f1 = pd.read_csv(base / "f1_pareto_sweep.csv")
    f1 = f1[f1.status == "solved"].copy()
    pareto = pd.read_csv(base / "pareto_sweep.csv")
    f3 = pareto[
        (pareto.formulation == "F3-sparse")
        & (pareto.status.isin(("solved", "limit")))
    ].copy()
    # In the MoBPS pareto_sweep the parameter column is named `param`
    # and equals theta_p for F3 rows. Rename for join consistency.
    f3 = f3.rename(columns={"param": "theta"})
    return f1, f3


def matched_join(f1, f3, pop_label):
    """Return per-theta matched comparison rows."""
    out = []
    for _, r1 in f1.iterrows():
        theta_target = float(r1["real_parental"])
        # nearest F3 row by realised parental (should be ~theta exactly,
        # since F3 binds at its bound to ~1e-3)
        f3_real = f3.copy()
        f3_real["dist"] = np.abs(f3_real["real_parental"].astype(float)
                                  - theta_target)
        f3_match = f3_real[f3_real["dist"] <= TOL]
        if len(f3_match) == 0:
            out.append({
                "population": pop_label, "theta": float(r1["theta"]),
                "F1_real_parental": theta_target,
                "F1_gain": float(r1["genetic_gain"]),
                "F1_pair_a": float(r1["avg_pair_a"]),
                "F1_sires_used": int(r1["sires_used"]),
                "F3_match": False,
            })
            continue
        r3 = f3_match.iloc[f3_match["dist"].argmin()]
        out.append({
            "population": pop_label, "theta": float(r1["theta"]),
            "F1_real_parental": theta_target,
            "F3_real_parental": float(r3["real_parental"]),
            "F1_gain": float(r1["genetic_gain"]),
            "F3_gain": float(r3["genetic_gain"]),
            "gain_diff_F1_minus_F3": float(r1["genetic_gain"]) - float(r3["genetic_gain"]),
            "rel_diff_pct": (float(r1["genetic_gain"]) - float(r3["genetic_gain"]))
                            / float(r3["genetic_gain"]) * 100.0,
            "F1_pair_a": float(r1["avg_pair_a"]),
            "F3_pair_a": float(r3["avg_pair_a"]),
            "F1_sires_used": int(r1["sires_used"]),
            "F3_sires_used": int(r3["sires_used"]),
            "F3_match": True,
        })
    return out


def main():
    rows = []
    f1, f3 = load_qtlmas()
    rows.extend(matched_join(f1, f3, "qtlmas2010"))
    f1, f3 = load_mobps("mobps_field_500")
    rows.extend(matched_join(f1, f3, "mobps_field_500"))
    f1, f3 = load_mobps("mobps_nucleus_500")
    rows.extend(matched_join(f1, f3, "mobps_nucleus_500"))

    df = pd.DataFrame(rows)
    out = RESULTS / "f1_vs_f3_matched_parental.csv"
    df.to_csv(out, index=False)
    print(f"saved -> {out}")
    print()

    # pretty-print
    cols = ["population", "theta",
            "F1_real_parental", "F3_real_parental",
            "F1_gain", "F3_gain",
            "gain_diff_F1_minus_F3", "rel_diff_pct",
            "F1_pair_a", "F3_pair_a",
            "F1_sires_used", "F3_sires_used"]
    cols = [c for c in cols if c in df.columns]
    with pd.option_context("display.float_format", "{:.4f}".format,
                           "display.max_columns", None,
                           "display.width", 200):
        print(df[cols].to_string(index=False))

    # per-population summary
    print("\n=== Per-population summary (F1-clean - F3-sparse, TBV units) ===")
    summ = (df[df.F3_match]
            .groupby("population")
            .agg(theta_count=("theta", "count"),
                 mean_diff=("gain_diff_F1_minus_F3", "mean"),
                 min_diff=("gain_diff_F1_minus_F3", "min"),
                 max_diff=("gain_diff_F1_minus_F3", "max"),
                 mean_rel_pct=("rel_diff_pct", "mean")))
    print(summ.to_string())


if __name__ == "__main__":
    main()
