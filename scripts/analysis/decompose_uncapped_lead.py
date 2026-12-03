"""Per-cell decomposition of the uncapped pipeline's lead over F3-sparse.

The uncapped F1-clean recipe lands ahead of F3-sparse in all 18 cells of
the sweep. This script splits that lead, cell by cell, into

  cap_cost            F1-clean minus F1-capped: what enforcing the dam cap
                      removes from the pipeline (the dam-cap channel);
  sparse_deficit      F1-capped minus the best F3-sparse incumbent at the
                      matched theta: pair-set restriction plus residual gap
                      of the matched solve;
  grid_remainder      what is left: F3-sparse's grid-theta incumbent against
                      its matched-theta one (theta mismatch and the residual
                      gap of the grid solve).

No solves; reads existing result files.

Usage:
    python scripts/analysis/decompose_uncapped_lead.py

Reads:  results/f1_vs_f3_matched_parental.csv, results/<dataset>/f1_capped_sweep.csv,
        results/f3_matched_bounds.csv
Writes: results/uncapped_lead_decomposition.csv
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"


def main():
    old = pd.read_csv(R / "f1_vs_f3_matched_parental.csv")
    mb = pd.read_csv(R / "f3_matched_bounds.csv")
    rows = []
    for ds in ["qtlmas2010", "mobps_field_500", "mobps_nucleus_500"]:
        cap = pd.read_csv(R / ds / "f1_capped_sweep.csv").set_index("theta")
        o = old[old.population == ds].set_index("theta")
        b = mb[mb.dataset == ds].set_index("theta_grid")
        for th in cap.index:
            lead = float(o.loc[th, "gain_diff_F1_minus_F3"])
            cap_cost = float(o.loc[th, "F1_gain"] - cap.loc[th, "genetic_gain"])
            deficit = float(b.loc[th, "f1_capped_gain"] - b.loc[th, "f3_sparse_best_gain"])
            rows.append({
                "dataset": ds, "theta": th,
                "uncapped_lead": lead,
                "cap_cost": cap_cost,
                "sparse_deficit_matched": deficit,
                "grid_remainder": lead - cap_cost - deficit,
                "cap_share_pct": 100.0 * cap_cost / lead,
            })
    df = pd.DataFrame(rows)
    df.to_csv(R / "uncapped_lead_decomposition.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(f"\nsaved -> {R / 'uncapped_lead_decomposition.csv'}")


if __name__ == "__main__":
    main()
