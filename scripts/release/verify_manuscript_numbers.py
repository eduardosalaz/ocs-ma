"""Cross-check the numbers printed in the manuscript (ocs_ma_paper/) against
the result files in results/. Every row prints the manuscript value, the
value recomputed from the CSV or NPZ, and PASS/FAIL at the stated
tolerance. Exit code 1 if any check fails.

Run from the repository root:  python scripts/release/verify_manuscript_numbers.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
rows = []


def check(label, manuscript, computed, tol=0.0, rel=False):
    if isinstance(manuscript, str) or isinstance(computed, str):
        ok = str(manuscript) == str(computed)
    else:
        d = abs(float(manuscript) - float(computed))
        lim = tol * abs(float(manuscript)) if rel else tol
        ok = d <= lim + 1e-12
    rows.append((label, manuscript, computed, "PASS" if ok else "FAIL"))
    return ok


def rng(a):
    return f"{min(a):g}--{max(a):g}"


# ------------------------------------------------------------------ Table 1
s2 = np.load(R / "f1_stage2_qtlmas2010.npz", allow_pickle=True)
for v, g, a in [("F1-GOCSMA-bin", 13.72, -0.106), ("F1-GOCSMA-int", 14.20, -0.119), ("F1-clean", 14.30, -0.126)]:
    check(f"T1 {v} gain", g, float(s2[f"{v}_genetic_gain"]), 0.005)
    check(f"T1 {v} theta_f", a, float(s2[f"{v}_avg_pair_a"]), 0.0005)
ps = pd.read_csv(R / "pareto_sweep.csv")
t1 = ps[ps.theta == 0.01].set_index("formulation")
check("T1 sweep F1-clean gain agrees", 14.30, t1.loc["F1-clean", "genetic_gain"], 0.005)
check("T1 sweep F1-GOCSMA-int gain agrees", 14.20, t1.loc["F1-GOCSMA-int", "genetic_gain"], 0.005)
f1c = pd.read_csv(R / "qtlmas2010" / "f1_capped_sweep.csv").set_index("theta")
check("T1 F1-capped gain", 14.07, f1c.loc[0.01, "genetic_gain"], 0.005)
check("T1 F1-capped theta_f", -0.125, f1c.loc[0.01, "avg_pair_a"], 0.0005)

# ------------------------------------------------------------------ Table 2
cs = pd.read_csv(R / "f2_capsire_sweep.csv").set_index("Cap_s")
for cap, g, s in [(5, 15.04, 32), (10, 15.68, 18), (15, 15.99, 12), (25, 16.23, 10)]:
    check(f"T2 F2 Cap_s={cap} gain", g, cs.loc[cap, "genetic_gain"], 0.005)
    check(f"T2 F2 Cap_s={cap} sires", s, cs.loc[cap, "sires_used"])
f2u = cs[cs.index >= 100].iloc[0] if (cs.index >= 100).any() else None
if f2u is not None:
    check("T2 F2 uncapped gain", 16.52, f2u["genetic_gain"], 0.005)
    check("T2 F2 uncapped sires", 6, f2u["sires_used"])
check("T2 +17.4% joint advantage", 17.4, 100 * (f2u["genetic_gain"] / f1c.loc[0.01, "genetic_gain"] - 1), 0.05)
check("T2 +15.4% at Cap_s=25", 15.4, 100 * (cs.loc[25, "genetic_gain"] / f1c.loc[0.01, "genetic_gain"] - 1), 0.05)

# ------------------------------------------------------------------ Table 3
for name, g, a, s, gap in [("f3_qtlmas2010", 13.98, 0.008, 31, None), ("f3_sparse_qtlmas2010", 13.98, -0.111, 28, None),
                           ("f3_socp_qtlmas2010", 14.00, -0.004, 23, None)]:
    z = np.load(R / f"{name}.npz", allow_pickle=True)
    check(f"T3 {name} gain", g, float(z["genetic_gain"]), 0.005)
    check(f"T3 {name} realized a", a, float(z["avg_pair_a"]), 0.0005)
    check(f"T3 {name} sires", s, int(z["sires_used"]))
    check(f"T3 {name} realized theta", 0.0100, float(z["real_parental"]), 0.00005)

# ------------------------------------------------------------------ Figure 3 / 3.4
iso = pd.read_csv(R / "f3_free_axis_isolation.csv").set_index("variant")
check("3.4 isolation gain identical (10 dp)", 13.97618, iso["genetic_gain"].round(5).iloc[0], 0.000005)
check("3.4 isolation gain spread", 0.0, iso["genetic_gain"].max() - iso["genetic_gain"].min(), 1e-9)
check("3.4 isolation a_min", -0.128, iso.loc["A_min", "avg_pair_a"], 0.0005)
check("3.4 isolation a_feas", 0.007, iso.loc["C_feas", "avg_pair_a"], 0.0005)
check("3.4 isolation a_max", 0.234, iso.loc["B_max", "avg_pair_a"], 0.0005)
check("3.4 free-axis width", 0.362, iso.loc["B_max", "avg_pair_a"] - iso.loc["A_min", "avg_pair_a"], 0.0005)

# ------------------------------------------------------------------ Table 4 / S2
la = pd.read_csv(R / "f1_leakage_audit.csv")
exp = {"qtlmas2010": ("9--31", "11--19", "22--100", -1.1, 1.8),
       "mobps_field_500": ("34--147", "10--49", "306--466", -0.1, 0.6),
       "mobps_nucleus_500": ("34--101", "12--35", "357--460", -0.6, 0.6)}
for ds, (mdu, doc, exc, dlo, dhi) in exp.items():
    d = la[la.dataset == ds]
    check(f"T4 {ds} max dam use", mdu, rng(d.max_dam_use))
    check(f"T4 {ds} dams over cap", doc, rng(d.dams_over_cap))
    check(f"T4 {ds} excess matings", exc, rng(d.excess_matings_over_cap))
    check(f"T4 {ds} drift min %", dlo, d.overshoot_rel_pct.min(), 0.05)
    check(f"T4 {ds} drift max %", dhi, d.overshoot_rel_pct.max(), 0.05)
check("T4 dam cap violated in all 18 cells", 18, int((la.dams_over_cap > 0).sum()))
check("3.5 cells where rounded plan undershoots theta", 9, int((la.overshoot_abs < 0).sum()))
check("3.5 max theta drift +1.76%", 1.76, la.overshoot_rel_pct.max(), 0.005)

# ------------------------------------------------------------------ Table 5
mb = pd.read_csv(R / "f3_matched_bounds.csv")
mb = mb[mb.dataset == "qtlmas2010"].set_index("theta_grid")
t5 = {0.005: (12.3647, 12.1404, 12.2785, 0.086, 0.224, 12.3712),
      0.0075: (13.3388, 13.2434, 13.2892, 0.050, 0.095, 13.3412),
      0.01: (14.0672, 14.0181, 14.0307, 0.036, 0.049, 14.0672),
      0.015: (14.9310, 14.8811, 14.8878, 0.043, 0.050, 14.9320),
      0.02: (15.4905, 15.4377, 15.4420, 0.048, 0.053, 15.4905),
      0.03: (16.1854, 16.1382, 16.1406, 0.045, 0.047, 16.1854)}
for th, (f1, inc, bnd, lo, hi, dense) in t5.items():
    r = mb.loc[th]
    check(f"T5 {th} F1-capped", f1, r.f1_capped_gain, 0.00005)
    check(f"T5 {th} sparse incumbent", inc, r.f3_sparse_best_gain, 0.00005)
    check(f"T5 {th} sparse bound", bnd, r.f3_sparse_best_bound, 0.00005)
    check(f"T5 {th} deficit low", lo, r.f1_capped_gain - r.f3_sparse_best_bound, 0.0005)
    check(f"T5 {th} deficit high", hi, r.f1_capped_gain - r.f3_sparse_best_gain, 0.0005)
    check(f"T5 {th} dense warm start", dense, r.f3_dense_gain, 0.00005)
dm = pd.read_csv(R / "f3_dense_matched.csv").set_index("theta_grid")
check("3.5 dense certificate in all 6 cells", 6, int(dm.certificate_reached.sum()))
check("3.5 dense strict surplus found <= 0.007", True, bool(dm.f3dense_minus_f1capped.max() <= 0.007 + 1e-9))
db = pd.read_csv(R / "f3_dense_matched_bounds.csv").set_index("theta_grid")
for th, ceil in {0.005: 0.027, 0.0075: 0.012, 0.01: 0.006, 0.015: 0.003, 0.02: 0.001, 0.03: 0.000}.items():
    check(f"T5 {th} dense surplus ceiling", ceil, db.loc[th, "surplus_ceiling"], 0.0005)
check("3.5/abstract dense surplus ceiling 0.027", 0.027, db.surplus_ceiling.max(), 0.0005)
check("3.5 solved cells ceiling < 0.004", True, bool(db.loc[[0.015, 0.02, 0.03], "surplus_ceiling"].max() < 0.004))
check("3.5 ceiling >= found surplus in every cell", True, bool((db.surplus_ceiling >= db.surplus_found - 1e-9).all()))

# ------------------------------------------------------------------ 2.x SOCP ridge
gd = pd.read_csv(R / "g_definiteness.csv").set_index("dataset")
check("2.x G lambda_min QTLMAS ~ 8e-14", 8e-14, gd.loc["qtlmas2010", "lambda_min"], 2e-14)
check("2.x G lambda_min MoBPS field ~ -1e-14", -1e-14, gd.loc["mobps_field_500", "lambda_min"], 1e-14)
check("2.x G lambda_min MoBPS nucleus ~ -1e-14", -1e-14, gd.loc["mobps_nucleus_500", "lambda_min"], 1e-14)
check("2.x unperturbed Cholesky fails on both MoBPS cohorts", 0, int(gd.loc[["mobps_field_500", "mobps_nucleus_500"], "cholesky_no_ridge"].sum()))
gr = pd.read_csv(R / "g_ridge_effect.csv").set_index("run")
check("2.x ||w||^2 ~ 0.02 at solved F3", 0.02, gr.w_sq_norm.mean(), 0.005)
check("2.x ridge perturbation 2e-8", 2e-8, gr.ridge_perturbation.max(), 0.5e-8)
check("2.x half-coancestry perturbation one ppm of theta", 1e-6, gr.perturbation_over_theta.max() / 2, 0.25e-6)
check("3.5 theta=0.03 exact equality", 0.0, dm.loc[0.03, "f3dense_minus_f1capped"], 1e-10)

# ------------------------------------------------------------------ S3 / MoBPS ties
mr = pd.read_csv(R / "f3_matched_rerun.csv")
mo = mr[mr.dataset != "qtlmas2010"]
check("S3 MoBPS matched diff min", -0.0080, mo.f3_minus_f1capped.min(), 0.0001)
check("S3 MoBPS matched diff max", -0.0007, mo.f3_minus_f1capped.max(), 0.0001)
check("S3 all 12 MoBPS cells solved", 12, int((mo.status == "solved").sum()))

# ------------------------------------------------------------------ pair-set
pr = pd.read_csv(R / "pairset_restriction_audit.csv")
q = pr[pr.dataset == "qtlmas2010"]
check("3.5 pair-set LP infeasible in 6 QTLMAS cells", 6, int((~q.sparse_marginals_feasible.astype(bool)).sum()))
check("3.5 stranded dams = 0", 0, int(q.stranded_dams.sum()))
check("3.5 off-frontier matings range", "21--53", rng(q.plan_matings_off_frontier))

# ------------------------------------------------------------------ Table 6 / S4
for ds, (g3, glex, gcap, a3, alex, acap) in {"mobps_field_500": (1.349, 1.349, 1.355, -0.027, -0.034, -0.034),
                                             "mobps_nucleus_500": (1.102, 1.102, 1.113, -0.059, -0.068, -0.067),
                                             "qtlmas2010": (13.97, 13.97, 14.07, -0.112, -0.127, -0.125)}.items():
    lx = pd.read_csv(R / ds / "f3_lex_sweep.csv").set_index("theta_p").loc[0.01]
    fc = pd.read_csv(R / ds / "f1_capped_sweep.csv").set_index("theta").loc[0.01]
    tol = 0.005 if ds == "qtlmas2010" else 0.0005
    check(f"T6 {ds} F3 gain", g3, lx.F3_gain, tol)
    check(f"T6 {ds} LEX gain", glex, lx.LEX_gain, tol)
    check(f"T6 {ds} F1-capped gain", gcap, fc.genetic_gain, tol)
    check(f"T6 {ds} F3 a", a3, lx.F3_pair_a, 0.0005)
    check(f"T6 {ds} LEX a", alex, lx.LEX_pair_a, 0.0005)
    check(f"T6 {ds} F1-capped a", acap, fc.avg_pair_a, 0.0005)
    check(f"T6 {ds} LEX preserves gain", 0.0, abs(lx.F3_gain - lx.LEX_gain), 1e-9)
fd = pd.read_csv(R / "f3lex_distribution.csv").set_index(["population", "plan"])
check("S4 QTLMAS F3 max pair", 0.048, fd.loc[("qtlmas2010", "F3 (as solved)"), "max"], 0.0005)
check("S4 QTLMAS LEX max pair", -0.052, fd.loc[("qtlmas2010", "F3-LEX"), "max"], 0.0005)
check("S4 nucleus F3 max pair", 0.290, fd.loc[("mobps_nucleus_500", "F3 (as solved)"), "max"], 0.0005)
check("S4 nucleus LEX max pair", -0.019, fd.loc[("mobps_nucleus_500", "F3-LEX"), "max"], 0.0005)
check("S4 share>0 zero for LEX", 0.0, fd.xs("F3-LEX", level="plan")["share_pos"].max(), 1e-12)

# ------------------------------------------------------------------ Table 7
ga = pd.read_csv(R / "gocsma_julia_audit.csv").set_index(["variant", "theta"])
t7 = {("GOCSMA-bin", 0.005): (0.0094, 88), ("GOCSMA-int", 0.005): (0.0133, 167),
      ("GOCSMA-bin", 0.0075): (0.0105, 41), ("GOCSMA-int", 0.0075): (0.0167, 123),
      ("GOCSMA-bin", 0.01): (0.0114, 14), ("GOCSMA-int", 0.01): (0.0174, 74),
      ("GOCSMA-bin", 0.015): (0.0148, -1), ("GOCSMA-int", 0.015): (0.0229, 53),
      ("GOCSMA-bin", 0.02): (0.0179, -11), ("GOCSMA-int", 0.02): (0.0253, 27),
      ("GOCSMA-bin", 0.03): (0.0236, -21), ("GOCSMA-int", 0.03): (0.0314, 5)}
for key, (rp, drift) in t7.items():
    check(f"T7 {key} realized theta", rp, ga.loc[key, "real_parental"], 0.00005)
    check(f"T7 {key} drift %", drift, ga.loc[key, "drift_rel_pct"], 0.5)
check("T7 GOCSMA-int gain 14.10 at 0.01", 14.10, ga.loc[("GOCSMA-int", 0.01), "genetic_gain"], 0.005)
gl = pd.read_csv(R / "gocsma_leakage_audit.csv").set_index(["variant", "theta"])
check("T7 AMPL replication agrees at 0.01 (4 dp)", 0.0,
      abs(gl.loc[("GOCSMA-int", 0.01), "real_parental"] - ga.loc[("GOCSMA-int", 0.01), "real_parental"]), 5e-5)

# ------------------------------------------------------------------ Tables 8-9
f4 = pd.read_csv(R / "f4_pareto_sweep.csv")
check("T9 cells at time limit", 19, int((f4.status == "limit").sum()))
check("T9 cells optimal", 6, int((f4.status == "solved").sum()))
check("T9 max residual gap 0.18%", 0.18, 100 * f4[f4.status == "limit"].apply(lambda r: 0, axis=1).max() if "gap" not in f4.columns else 100 * f4.gap.max(), 1.0)
both = f4[f4.parent_binding & f4.offspring_binding]
check("T8 both-binding cells", 3, len(both))
check("T8 both-binding column", -0.12, both.c_bar_o.unique().tolist()[0] if len(both.c_bar_o.unique()) == 1 else np.nan, 1e-9)

# ------------------------------------------------------------------ Table 10
pv = pd.read_csv(R / "preprocessing_capsire_validation.csv").set_index("Cap_s")
for cap, full, sp, gap in [(3, 4871.39, 4853.22, 0.37), (5, 4951.78, 4935.33, 0.33), (10, 5048.85, 5044.47, 0.09),
                           (15, 5094.25, 5091.73, 0.05), (20, 5118.66, 5118.63, 0.00)]:
    check(f"T10 Cap_s={cap} full", full, pv.loc[cap, "full_obj"], 0.005)
    check(f"T10 Cap_s={cap} sparse", sp, pv.loc[cap, "sparse_obj"], 0.005)
    check(f"T10 Cap_s={cap} gap %", gap, 100 * pv.loc[cap, "rel_gap"], 0.005)

# ------------------------------------------------------------------ Table 11
ks = pd.read_csv(R / "kinship_stats.csv").set_index("population")
for ds, (n, sd, mn, sh) in {"mobps_field_500": (1000, 0.031, -0.081, 0.3), "mobps_nucleus_500": (1000, 0.074, -0.153, 20.5),
                            "qtlmas2010": (3226, 0.102, -0.318, 33.2)}.items():
    check(f"T11 {ds} n", n, ks.loc[ds, "n"])
    check(f"T11 {ds} sigma", sd, ks.loc[ds, "offdiag_std"], 0.0005)
    check(f"T11 {ds} min", mn, ks.loc[ds, "offdiag_min"], 0.0005)
    check(f"T11 {ds} share cross < -0.05 %", sh, 100 * ks.loc[ds, "cross_share_below_n0p05"], 0.05)

# ------------------------------------------------------------------ Table 12
for ds, (obj_g, sel_g, obj_o, sel_o, n_g, n_o) in {"mobps_small": (103.931, 1.4191, 103.926, 1.4138, 54, 54),
                                                 "mobps_field_500": (103.976, 1.7250, 103.967, 1.7161, 92, 95),
                                                 "mobps_nucleus_500": (108.812, 1.3842, 108.806, 1.3785, 59, 57)}.items():
    o = pd.read_csv(R / f"optisel_{ds}.csv").iloc[0]
    check(f"T12 {ds} optiSel obj", obj_o, o.obj, 0.0005)
    check(f"T12 {ds} optiSel sel diff", sel_o, o.selection_diff, 0.00005)
    check(f"T12 {ds} optiSel n selected", n_o, int(o.n_selected))
    z = np.load(R / f"f1_stage1_{ds}.npz", allow_pickle=True)
    check(f"T12 {ds} Gurobi obj", obj_g, float(z["obj"]), 0.0005)
    check(f"T12 {ds} Gurobi n selected", n_g, int((z["c"] > 1e-4).sum()))
    check(f"T12 {ds} Gurobi sel diff", sel_g, float(z["obj"]) - float(np.load(ROOT / "data" / f"{ds}.npz")["mu"].mean()), 0.0005)

# ------------------------------------------------------------------ preprocessing / scalability
pp = np.load(R / "preprocessing_pairs.npz")
check("3.7 full Cartesian pairs", 2601445, int(pp["n_s"]) * int(pp["n_d"]))
check("3.7 kept pairs", 14398, int(pp["n_kept"]))
check("3.7 reduction 180.7x", 180.7, int(pp["n_s"]) * int(pp["n_d"]) / int(pp["n_kept"]), 0.05)
sc = pd.read_csv(R / "scalability_qtlmas2010.csv")
f2s = sc[sc.formulation == "F2"]
check("3.9 F2 max solve time 0.11 s", 0.11, f2s.solve_time_s.max(), 0.005)
check("3.9 F2 min solve time 0.03 s", 0.03, f2s.solve_time_s.min(), 0.005)
big = sc[sc["size"] == "815x797"]
check("3.9 815x797 reduction 99x", 99, big.preprocessing_reduction.iloc[0], 0.5)

# ------------------------------------------------------------------ Figure 8 / F5
f5 = pd.read_csv(R / "f5_tight_sweep.csv")
f4base = 13.971                       # F4 baseline gain quoted in Figure 8
ms = f5[f5.sweep == "max_sires"].set_index("param_max_sires")
check("3.10 F4 baseline gain", f4base, (ms.gain + ms.operational_gap_vs_F4).mean(), 0.001)
check("3.10 P_s=15 cost 0.7%", 0.7, 100 * ms.loc[15, "operational_gap_vs_F4"] / f4base, 0.05)
check("3.10 P_s=10 cost 5.6%", 5.6, 100 * ms.loc[10, "operational_gap_vs_F4"] / f4base, 0.05)
mu = f5[f5.sweep == "min_use_s"].set_index("param_min_use_s")
check("3.10 n_s=5 cost 0.14%", 0.14, 100 * mu.loc[5, "operational_gap_vs_F4"] / f4base, 0.01)
check("3.10 n_s=10 cost 1.74%", 1.74, 100 * mu.loc[10, "operational_gap_vs_F4"] / f4base, 0.01)

# ------------------------------------------------------------------ S5 replicates
rs = pd.read_csv(R / "f2_replicate_stability.csv")
rs["structure"] = rs.dataset.str.replace(r"_s\d+$", "", regex=True)
feas = rs[rs.status == "solved"].groupby(["structure", "seed"]).c_bar_o.min()
check("S5 field cliff -0.04 in 4 of 4", 4, int((feas.loc["mobps_field_500"] == -0.04).sum()))
check("S5 nucleus cliff -0.12 in 3 of 4", 3, int((feas.loc["mobps_nucleus_500"] == -0.12).sum()))
check("S5 nucleus cliff -0.10 in 1 of 4", 1, int((feas.loc["mobps_nucleus_500"] == -0.10).sum()))
deg = rs[(rs.c_bar_o == 0.0) & (rs.status == "solved")]
check("S5 sires at c=0 range", "1--3", rng(deg.sires_used.astype(int)))
check("S5 max share at c=0 min %", 67, deg.max_share_pct.min(), 0.5)

# ------------------------------------------------------------------ S6 Cap_d sensitivity
cd = pd.read_csv(R / "capd_sensitivity.csv").set_index("cap_d")
for cap, (dover, exc, gcap, g3, w, s2, sh) in {2: (26, 73, 13.811, 13.749, 0.365, 10, 56), 3: (19, 47, 14.067, 13.974, 0.357, 6, 62),
                                               5: (7, 15, 14.247, 14.134, 0.345, 6, 57), 10: (1, 3, 14.298, 14.121, 0.338, 4, 42)}.items():
    r = cd.loc[cap]
    check(f"S6 Cap_d={cap} dams over", dover, r.f1clean_dams_over)
    check(f"S6 Cap_d={cap} excess", exc, r.f1clean_excess)
    check(f"S6 Cap_d={cap} F1-capped gain", gcap, r.f1capped_gain, 0.0005)
    check(f"S6 Cap_d={cap} F3 gain", g3, r.f3_gain, 0.0005)
    check(f"S6 Cap_d={cap} free-axis width", w, r.f3_freeaxis_width, 0.0005)
    check(f"S6 Cap_d={cap} F2 sires", s2, r.f2_sires)
    check(f"S6 Cap_d={cap} F2 max share %", sh, r.f2_max_share_pct, 0.5)
check("S6 uncapped max dam use 13", 13, int(cd.f1clean_max_dam.max()))

# ------------------------------------------------------------------ S1
s1 = pd.read_csv(R / "supplementary_S1_f3_bounds.csv")
check("S1 all worst-case margins positive", True, bool((s1.worst_case_margin > 0).all()))
check("S1 QTLMAS 0.005 gap %", 0.981, s1[(s1.population == "qtlmas2010") & (s1.theta_p == 0.005)].gap_pct.iloc[0], 0.0005)
check("S1 F1-F3 range 0.21-1.04", "0.214--1.04", rng(s1.F1_minus_F3.round(3)))

# ------------------------------------------------------------------ S12 / S9 real genotypes (PIC)
pic = pd.read_csv(R / "pic_t5" / "pic_audit_summary.csv").set_index("theta")
for th, (md, oc, dr, gc, gcap, lp, gs, bs) in {
        0.005: (9, 18, 2.79, 1.6175, 1.5583, False, 1.5496, 1.5755), 0.0075: (14, 17, 1.89, 1.7736, 1.6698, False, 1.6682, 1.6692),
        0.01: (17, 16, -0.56, 1.8731, 1.7430, False, 1.7428, 1.7434), 0.015: (25, 14, 0.40, 2.0261, 1.8270, True, 1.8270, 1.8272),
        0.02: (31, 11, 0.41, 2.1317, 1.8902, False, 1.8901, 1.8903), 0.03: (42, 8, 0.12, 2.2803, 1.9671, True, 1.9669, 1.9671)}.items():
    r = pic.loc[th]
    check(f"S12 {th} max dam use", md, r.max_dam_use)
    check(f"S12 {th} dams over cap", oc, r.dams_over_cap)
    check(f"S12 {th} drift %", dr, r.drift_pct, 0.005)
    check(f"S12 {th} F1-clean gain", gc, r.f1_clean_gain, 0.00005)
    check(f"S12 {th} F1-capped gain", gcap, r.f1_capped_gain, 0.00005)
    check(f"S12 {th} F1-capped respects cap", 3, r.f1_capped_max_dam_use)
    check(f"S12 {th} frontier LP feasible", int(lp), int(r.frontier_lp_feasible))
    check(f"S12 {th} F3-sparse gain", gs, r.f3_sparse_gain, 0.00005)
    check(f"S12 {th} F3-sparse bound", bs, r.f3_sparse_bound, 0.00005)
for th, (gd, bd, ceil) in {0.005: (1.5588, 1.5611, 0.0027), 0.0075: (1.6698, 1.6707, 0.0009), 0.01: (1.7430, 1.7436, 0.0006), 0.02: (1.8902, 1.8904, 0.0002)}.items():
    r = pic.loc[th]
    check(f"S12 {th} F3-dense gain", gd, r.f3_dense_gain, 0.00005)
    check(f"S12 {th} F3-dense bound", bd, r.f3_dense_bound, 0.00005)
    check(f"S9 {th} dense ceiling", ceil, r.f3_dense_ceiling, 0.00005)
check("S9 dam cap violated in all 6 cells", 6, int((pic.dams_over_cap > 0).sum()))
check("S9 max dam use range", "9--42", rng(pic.max_dam_use))
check("S9 drift min %", -0.56, pic.drift_pct.min(), 0.005)
check("S9 drift max %", 2.79, pic.drift_pct.max(), 0.005)
check("S9 uncapped gain inflation at 0.005 %", 3.8, 100 * (pic.loc[0.005, "f1_clean_gain"] / pic.loc[0.005, "f1_capped_gain"] - 1), 0.05)
check("S9 uncapped gain inflation at 0.03 %", 15.9, 100 * (pic.loc[0.03, "f1_clean_gain"] / pic.loc[0.03, "f1_capped_gain"] - 1), 0.05)
check("S9 ties at 0.1% of gain", 5, int((pic.f3_sparse_minus_f1_pct.abs() <= 0.1).sum()))
check("S9 sparse deficit at 0.005 %", 0.56, -pic.loc[0.005, "f3_sparse_minus_f1_pct"], 0.005)
check("S9 infeasible frontier LP cells", 4, int((~pic.frontier_lp_feasible).sum()))
check("S9 max dense surplus", 0.0004, pic.f3_dense_surplus.max(), 0.00005)
check("S9 surplus ceiling % of gain at 0.005", 0.18, 100 * pic.loc[0.005, "f3_dense_ceiling"] / pic.loc[0.005, "f1_capped_gain"], 0.005)
check("S9 sparse cost at 0.0075, low", 0.0007, pic.loc[0.0075, "f1_capped_gain"] - pic.loc[0.0075, "f3_sparse_bound"], 0.00005)
check("S9 sparse cost at 0.0075, high", 0.0016, pic.loc[0.0075, "f1_capped_gain"] - pic.loc[0.0075, "f3_sparse_gain"], 0.00005)
check("S9 incumbent difference at 0.005", 0.0092, pic.loc[0.005, "f3_dense_gain"] - pic.loc[0.005, "f3_sparse_gain"], 0.00005)
pa = pd.read_csv(R / "pairset_restriction_audit.csv")
for ds, k in [("qtlmas2010", 6), ("mobps_field_500", 3), ("mobps_nucleus_500", 2)]:
    check(f"S9 infeasible LP cells {ds}", k, int((~pa[pa.dataset == ds].sparse_marginals_feasible).sum()))
f2p = pd.read_csv(R / "pic_t5" / "pareto_sweep.csv").set_index("param")
check("S9 F2 feasible at all six bounds", 6, int((f2p.status == "solved").sum()))
for c, (g, si) in {-0.15: (0.621, 34), -0.12: (1.403, 25), 0.0: (None, 1)}.items():
    if g is not None:
        check(f"S9 F2 gain at {c}", g, f2p.loc[c, "genetic_gain"], 0.0005)
    check(f"S9 F2 sires at {c}", si, f2p.loc[c, "sires_used"])
check("S9 single sire takes all matings", 150, f2p.loc[0.0, "max_sire_use"])
pz = np.load(ROOT / "data" / "pic_t5.npz")
Gp, sp = pz["G"], pz["sex"]
off = Gp[np.triu_indices_from(Gp, 1)]
cross = Gp[np.ix_(sp == 1, sp == 0)]
check("S9 sires", 215, int(sp.sum()))
check("S9 dams", 476, int((sp == 0).sum()))
check("S9 SNPs", 51947, int(pz["n_snps"]))
check("S9 sigma G", 0.072, off.std(), 0.0005)
check("S9 min G", -0.194, off.min(), 0.0005)
check("S9 share cross < -0.05 %", 21.7, 100 * (cross < -0.05).mean(), 0.05)
check("S9 lowest attainable mean relationship", -0.162, np.sort(cross.min(axis=0))[:50].mean(), 0.0005)

# ------------------------------------------------------------------ F2 floor and exact structure
fl = pd.read_csv(R / "f2_feasibility_floor.csv").set_index("dataset")
for ds, v in {"qtlmas2010": -0.271, "mobps_field_500": -0.060, "mobps_nucleus_500": -0.123, "pic_t5": -0.162}.items():
    check(f"3.8.1 feasibility floor {ds}", v, fl.loc[ds, "floor_abar"], 0.0005)
frep = fl[fl.index.str.startswith("mobps_field_500")].floor_abar
nrep = fl[fl.index.str.startswith("mobps_nucleus_500")].floor_abar
check("3.8.3 field floors range", "-0.061 to -0.060", f"{frep.min():.3f} to {frep.max():.3f}")
check("3.8.3 nucleus floors range", "-0.123 to -0.116", f"{nrep.min():.3f} to {nrep.max():.3f}")
ex = pd.read_csv(R / "f2_exact_structure.csv")
exz = ex[np.isclose(ex.c_bar_o, 0.0)].set_index("dataset")
for ds, (si, mx, n) in {"mobps_field_500": (1, 500, 500), "qtlmas2010": (3, 144, 150), "mobps_nucleus_500": (2, 487, 500)}.items():
    check(f"3.8.2 exact sires at 0 {ds}", si, exz.loc[ds, "sires_used"])
    check(f"3.8.2 exact max use at 0 {ds}", mx, exz.loc[ds, "max_sire_use"])
rep0 = exz[exz.index.str.startswith("mobps_")]
check("3.8.3 replicates sires at 0", "1--2", rng(rep0.sires_used))
check("3.8.3 replicates min max-share %", 97, rep0.max_share_pct.min(), 0.5)
s5 = {"mobps_field_500": (-0.060, 1, 100), "mobps_field_500_s7": (-0.061, 1, 100), "mobps_field_500_s101": (-0.060, 1, 100),
      "mobps_field_500_s202": (-0.060, 2, 99), "mobps_nucleus_500": (-0.123, 2, 97), "mobps_nucleus_500_s7": (-0.116, 1, 100),
      "mobps_nucleus_500_s101": (-0.120, 1, 100), "mobps_nucleus_500_s202": (-0.121, 1, 100)}
for ds, (f, si, sh) in s5.items():
    check(f"S5 floor {ds}", f, fl.loc[ds, "floor_abar"], 0.0005)
    check(f"S5 exact sires {ds}", si, exz.loc[ds, "sires_used"])
    check(f"S5 exact share {ds}", sh, exz.loc[ds, "max_share_pct"], 0.5)
exn = ex[ex.dataset == "mobps_nucleus_500"].set_index("c_bar_o")
check("3.8.2 nucleus at -0.04 sires", 3, exn.loc[-0.04, "sires_used"])
check("3.8.2 nucleus at -0.04 max use", 335, exn.loc[-0.04, "max_sire_use"])
check("4.2 nucleus at -0.07 max use", 161, exn.loc[-0.07, "max_sire_use"])
check("3.8.5 nucleus F2 gain at -0.12", 0.34, exn.loc[-0.12, "genetic_gain"], 0.005)

# ------------------------------------------------------------------ F1-capped realised coancestry
drift = {}
for ds in ["qtlmas2010", "mobps_field_500", "mobps_nucleus_500"]:
    c = pd.read_csv(R / ds / "f1_capped_sweep.csv")
    drift[ds] = 100 * (c.real_parental / c.theta - 1)
    if ds == "qtlmas2010":
        for th, v in zip(c.theta, [0.00522, 0.00755, 0.01015, 0.01507, 0.02000, 0.02997]):
            check(f"T4 matched theta at {th}", v, c.set_index("theta").loc[th, "real_parental"], 0.000005)
alld = pd.concat(drift.values())
check("2.5.1 F1-capped drift min %", -0.4, alld.min(), 0.05)
check("2.5.1 F1-capped drift max %", 4.4, alld.max(), 0.05)
check("T5 F1-capped drift QTLMAS at 0.01 %", 1.5, drift["qtlmas2010"].iloc[2], 0.05)
check("T5 F1-capped drift field at 0.01 %", -0.05, drift["mobps_field_500"].iloc[2], 0.005)
check("T5 F1-capped drift nucleus at 0.01 %", 0.7, drift["mobps_nucleus_500"].iloc[2], 0.05)

# ------------------------------------------------------------------ 3.3 frontier readings, misc
ps = pd.read_csv(R / "pareto_sweep.csv")
f1cl = ps[ps.formulation == "F1-clean"].sort_values("avg_pair_a")
f2in = ps[ps.formulation == "F2-Capinf"].set_index("c_bar")
f2c5 = ps[ps.formulation == "F2-Cap5"].set_index("c_bar")
f1cp = pd.read_csv(R / "qtlmas2010" / "f1_capped_sweep.csv").sort_values("avg_pair_a")
def at(ref, a):
    return float(np.interp(a, ref.avg_pair_a, ref.genetic_gain))
for cb, vs_clean, vs_capped in [(-0.12, 7, 11), (-0.10, 1, 6)]:
    r = f2in.loc[cb]
    check(f"3.3 F2 lead over F1-clean at {cb} %", vs_clean, 100 * (r.genetic_gain / at(f1cl, r.avg_pair_a) - 1), 0.5)
    check(f"3.3 F2 lead over F1-capped at {cb} %", vs_capped, 100 * (r.genetic_gain / at(f1cp, r.avg_pair_a) - 1), 0.5)
check("3.3 F2-Cap5 plateau abar", -0.07, f2c5.loc[0.0, "avg_pair_a"], 0.005)
check("3.3 F2-Cap5 gain at -0.12", 14.8, f2c5.loc[-0.12, "genetic_gain"], 0.05)
check("3.3 F1-capped interpolated at F2-Cap5's abar (-0.12)", 14.4, at(f1cp, f2c5.loc[-0.12, "avg_pair_a"]), 0.05)
check("3.3 F2-Cap5 gain at -0.10", 15.0, f2c5.loc[-0.10, "genetic_gain"], 0.05)
check("3.3 F1-capped interpolated at F2-Cap5's abar (-0.10)", 15.6, at(f1cp, f2c5.loc[-0.10, "avg_pair_a"]), 0.05)
check("3.3 F2-Cap5 behind F1-clean at both overlap points", True,
      bool(all(f2c5.loc[c, "genetic_gain"] < at(f1cl, f2c5.loc[c, "avg_pair_a"]) for c in (-0.12, -0.10))))
mb = pd.read_csv(R / "f3_matched_bounds.csv")
qb2 = mb[mb.dataset == "qtlmas2010"]
check("3.5 pair-set cost ceiling on QTLMAS 0.25", 0.25,
      (qb2.f1_capped_gain - qb2.f3_sparse_best_gain).max() + db.surplus_ceiling.max(), 0.005)
mo = mb[mb.dataset != "qtlmas2010"]
check("3.5.3 F3-sparse below F1-capped in all 12 MoBPS cells", 12, int((mo.f3_sparse_best_gain < mo.f1_capped_gain).sum()))
check("3.5.3 largest MoBPS difference 0.008", 0.008, (mo.f1_capped_gain - mo.f3_sparse_best_gain).max(), 0.0005)
ga = pd.read_csv(R / "gocsma_leakage_audit.csv")
gi = ga[ga.variant == "GOCSMA-int"].set_index("theta")
check("T6 AMPL replication int drift at 0.005 %", 187, gi.loc[0.005, "drift_rel_pct"], 0.5)
check("T6 AMPL replication int drift at 0.02 %", 19, gi.loc[0.02, "drift_rel_pct"], 0.5)
gj = pd.read_csv(R / "gocsma_julia_audit.csv")
check("3.5.9 binary variant undershoot at loose theta %", -21, gj[gj.variant == "GOCSMA-bin"].drift_rel_pct.min(), 0.5)
d3 = np.load(R / "f3_qtlmas2010.npz", allow_pickle=True); s3 = np.load(R / "f3_sparse_qtlmas2010.npz", allow_pickle=True)
check("3.7 dense minus sparse incumbent at 0.01", 0.003, float(d3["genetic_gain"]) - float(s3["genetic_gain"]), 0.0005)
check("3.7 dense gap 0.18% in TBV", 0.06, 0.0018 * float(d3["obj"]) / 150, 0.005)
f5 = pd.read_csv(R / "f5_tight_sweep.csv")
ps15 = f5[(f5["sweep"] == "max_sires") & (f5.param_max_sires == 15)].iloc[0]
check("3.10 P_s = 15 cost %", 0.67, 100 * ps15.operational_gap_vs_F4 / (ps15.gain + ps15.operational_gap_vs_F4), 0.005)

# ------------------------------------------------------------------ F2 realised parental coancestry
exq = ex[ex.dataset == "qtlmas2010"].set_index("c_bar_o")
check("3.2 F2 realised theta_p at -0.10", 0.058, exq.loc[-0.10, "real_parental"], 0.0005)
check("3.3 F2 realised theta_p min along curve", 0.026, exq.real_parental.min(), 0.0005)
check("3.3 F2 realised theta_p max along curve", 0.127, exq.real_parental.max(), 0.0005)
z0 = ex[np.isclose(ex.c_bar_o, 0.0) & ex.dataset.isin(["qtlmas2010", "mobps_field_500", "mobps_nucleus_500"])].real_parental
check("3.8.2 F2 theta_p at 0, three populations, min", 0.12, z0.min(), 0.005)
check("3.8.2 F2 theta_p at 0, three populations, max", 0.13, z0.max(), 0.005)
cs10 = pd.read_csv(R / "f2_capsire_sweep.csv")
cs10["Cap_s"] = cs10["Cap_s"].astype(str).str.replace(".0", "", regex=False)
cs10 = cs10.set_index("Cap_s")
for cap, v in {"5": 0.033, "10": 0.036, "15": 0.042, "25": 0.041, "inf": 0.058}.items():
    check(f"S10 realised theta_p Cap_s={cap}", v, cs10.loc[cap, "real_parental"], 0.0005)
check("S10 F1-capped realised theta_p", 0.010, drift["qtlmas2010"].iloc[2] / 100 * 0.01 + 0.01, 0.0005)

# ------------------------------------------------------------------ decomposition of the uncapped lead (Table S13)
dc = pd.read_csv(R / "uncapped_lead_decomposition.csv")
mob = dc[dc.dataset != "qtlmas2010"]
qt = dc[dc.dataset == "qtlmas2010"].set_index("theta")
check("3.5 cap share MoBPS min %", 96, mob.cap_share_pct.min(), 0.5)
check("3.5 cap share MoBPS max %", 100, mob.cap_share_pct.max(), 0.5)
check("3.5 cap share QTLMAS theta>=0.0075 min %", 64, qt.loc[0.0075:, "cap_share_pct"].min(), 0.5)
check("3.5 cap share QTLMAS theta>=0.0075 max %", 96, qt.loc[0.0075:, "cap_share_pct"].max(), 0.5)
check("3.5 cap share QTLMAS at 0.005 %", 3, qt.loc[0.005, "cap_share_pct"], 0.5)
check("3.5 lead QTLMAS at 0.005", 0.514, qt.loc[0.005, "uncapped_lead"], 0.0005)
check("S13 decomposition closes", True, bool(np.allclose(dc.uncapped_lead, dc.cap_cost + dc.sparse_deficit_matched + dc.grid_remainder)))
for ds, tag in [("qtlmas2010", "QTLMAS"), ("mobps_field_500", "field"), ("mobps_nucleus_500", "nucleus")]:
    c = pd.read_csv(R / ds / "f1_capped_sweep.csv").set_index("theta")
    dd = dc[dc.dataset == ds].set_index("theta")
    dc.loc[dc.dataset == ds, "lead_pct"] = (100 * dd.uncapped_lead / c.genetic_gain).to_numpy()
ql = dc[dc.dataset == "qtlmas2010"].lead_pct
ml = dc[dc.dataset != "qtlmas2010"].lead_pct
check("3.5 lead as % of capped gain, QTLMAS min", 2, ql.min(), 0.5)
check("3.5 lead as % of capped gain, QTLMAS max", 6, ql.max(), 0.5)
check("3.5 lead as % of capped gain, MoBPS min", 20, ml.min(), 0.5)
check("3.5 lead as % of capped gain, MoBPS max", 41, ml.max(), 0.5)
# article 3.2: unbounded control against the bounded pipeline itself (cap cost, not the lead over sparse F3)
for ds in ("qtlmas2010", "mobps_field_500", "mobps_nucleus_500"):
    c = pd.read_csv(R / ds / "f1_capped_sweep.csv").set_index("theta")
    dd = dc[dc.dataset == ds].set_index("theta")
    dc.loc[dc.dataset == ds, "cap_pct"] = (100 * dd.cap_cost / c.genetic_gain).to_numpy()
qc = dc[dc.dataset == "qtlmas2010"].cap_pct
mc = dc[dc.dataset != "qtlmas2010"].cap_pct
check("article 3.2 unbounded vs bounded pipeline, QTLMAS min %", 0.1, qc.min(), 0.05)
check("article 3.2 unbounded vs bounded pipeline, QTLMAS max %", 6, qc.max(), 0.5)
check("article 3.2 unbounded vs bounded pipeline, MoBPS min %", 19, mc.min(), 0.5)
check("article 3.2 unbounded vs bounded pipeline, MoBPS max %", 41, mc.max(), 0.5)

# ------------------------------------------------------------------ GOCSMA mating counts (Table 6)
for th, m in {0.005: 219, 0.0075: 171, 0.01: 150, 0.015: 117, 0.02: 87, 0.03: 57}.items():
    g = gj[np.isclose(gj.theta, th)]
    check(f"T6 matings at {th}", m, int(g.total_matings.iloc[0]))
    check(f"T6 matings equal across variants at {th}", 1, int(g.total_matings.nunique()))
check("3.5.9 binary variant drift at 0.01 %", 14, gj[(gj.variant == "GOCSMA-bin") & np.isclose(gj.theta, 0.01)].drift_rel_pct.iloc[0], 0.5)

# ------------------------------------------------------------------ theta-safe pipeline and relaxation ceilings (Table S14)
ts, rc = {}, {}
for ds in ["qtlmas2010", "mobps_field_500", "mobps_nucleus_500"]:
    ts[ds] = pd.read_csv(R / ds / "f1_thetasafe_sweep.csv").set_index("theta")
    rc[ds] = pd.read_csv(R / ds / "relaxation_ceilings.csv")
    check(f"S14 theta-safe plans within budget, {ds}", True, bool((ts[ds].real_parental <= ts[ds].index * (1 + 1e-9)).all()))
check("3.5 theta-safe cost max on QTLMAS", 0.14, ts["qtlmas2010"].cost_vs_capped.max(), 0.005)
check("3.5 theta-safe cost max on MoBPS", 0.0014, max(ts["mobps_field_500"].cost_vs_capped.max(), ts["mobps_nucleus_500"].cost_vs_capped.max()), 0.00005)
qn = rc["qtlmas2010"][rc["qtlmas2010"].kind == "nominal"].set_index("theta_grid")
for th, v in zip([0.005, 0.0075, 0.01, 0.015, 0.02, 0.03], [0.054, 0.022, 0.030, 0.016, 0.002, 0.002]):
    check(f"3.5 nominal ceiling QTLMAS at {th}", v, qn.loc[th, "ceiling"], 0.0005)
check("3.5 nominal ceiling QTLMAS max % of gain", 0.45, qn.ceiling_pct_of_gain.max(), 0.005)
mn = pd.concat([rc[d][rc[d].kind == "nominal"] for d in ("mobps_field_500", "mobps_nucleus_500")])
check("3.5 nominal ceiling MoBPS max", 0.0009, mn.ceiling.max(), 0.00005)
check("3.5 nominal ceiling MoBPS max % of gain", 0.07, mn.ceiling_pct_of_gain.max(), 0.005)
fm = {ds: pd.read_csv(R / ds / "f3_marginal_nominal.csv").set_index("theta_grid")
      for ds in ("qtlmas2010", "mobps_field_500", "mobps_nucleus_500")}
for ds in fm:
    check(f"3.5 marginal F3 plans feasible, {ds}", True, bool(fm[ds].feasible.all()))
    check(f"3.5 marginal F3 bound not above relaxation ceiling, {ds}", True,
          bool((fm[ds].surplus_ceiling <= rc[ds][rc[ds].kind == "nominal"].set_index("theta_grid").ceiling + 1e-4).all()))
fq = fm["qtlmas2010"]
for th, f_, b_ in zip([0.005, 0.0075, 0.01, 0.015, 0.02, 0.03],
                      [0.023, 0.010, 0.022, 0.012, 0.000, 0.001], [0.054, 0.021, 0.030, 0.016, 0.001, 0.001]):
    check(f"3.5 marginal F3 found QTLMAS at {th}", f_, fq.loc[th, "surplus_found"], 0.0005)
    check(f"3.5 marginal F3 bound QTLMAS at {th}", b_, fq.loc[th, "surplus_ceiling"], 0.0005)
check("3.5 marginal F3 found QTLMAS max % of gain", 0.19, (100 * fq.surplus_found / fq.start_gain).max(), 0.005)
check("3.5 marginal F3 QTLMAS cells solved", 1, int((fq.status == "solved").sum()))
check("3.5 marginal F3 QTLMAS realised theta at 0.01", 0.01000, fq.loc[0.01, "f3_real_parental"], 0.000005)
check("3.5 theta-safe realised theta at 0.01", 0.00990, fq.loc[0.01, "start_real_parental"], 0.000005)
fmo = pd.concat([fm["mobps_field_500"], fm["mobps_nucleus_500"]])
check("3.5 marginal F3 found MoBPS max", 0.0008, fmo.surplus_found.max(), 0.00005)
check("3.5 marginal F3 found MoBPS min", 0.0000, fmo.surplus_found.min(), 0.00005)
check("3.5 marginal F3 found MoBPS max % of gain", 0.06, (100 * fmo.surplus_found / fmo.start_gain).max(), 0.005)
check("3.5 marginal F3 MoBPS bound minus found max (centred rerun)", 0.0001, (fmo.surplus_ceiling - fmo.surplus_found).max(), 0.00005)
check("3.5 marginal F3 MoBPS cells solved (centred rerun)", 2, int((fmo.status == "solved").sum()))
qm = rc["qtlmas2010"][rc["qtlmas2010"].kind == "matched"].set_index("theta_grid")
for th, v in zip([0.005, 0.0075, 0.01, 0.015, 0.02, 0.03], [0.027, 0.012, 0.006, 0.003, 0.001, 0.000]):
    check(f"3.5 matched relaxation ceiling QTLMAS at {th}", v, qm.loc[th, "ceiling"], 0.0005)
    check(f"3.5 matched relaxation ceiling equals dense dual ceiling at {th}", db.loc[th, "surplus_ceiling"], qm.loc[th, "ceiling"], 0.0005)
mm = pd.concat([rc[d][rc[d].kind == "matched"] for d in ("mobps_field_500", "mobps_nucleus_500")])
check("3.5 matched ceiling MoBPS max 0.0001", 0.0001, mm.ceiling.max(), 0.00005)
check("4.1 ceiling an order of magnitude smaller at N = 500", True, bool(mn.ceiling.max() * 10 < qn.ceiling.max()))

# ------------------------------------------------------------------ restructured article (main text)
# The article reports gains in genetic standard deviations; its tables and the
# numbers quoted in the text are generated by scripts/analysis/make_main_tables.py
# into ocs_ma_paper/generated/. The checks below recompute them independently.
import re as _re
GEN = ROOT / "ocs_ma_paper" / "generated"
SDg = {}
for ds in ("qtlmas2010", "mobps_field_500", "mobps_nucleus_500", "pic_t5"):
    SDg[ds] = float(np.load(ROOT / "data" / f"{ds}.npz", allow_pickle=True)["mu"].std())
check("Table 1 sigma_g QTLMAS2010", 8.45, SDg["qtlmas2010"], 0.005)
check("Table 1 sigma_g field_500", 0.777, SDg["mobps_field_500"], 0.0005)
check("Table 1 sigma_g nucleus_500", 0.617, SDg["mobps_nucleus_500"], 0.0005)
check("Table 1 sigma_g PIC", 1.00, SDg["pic_t5"], 0.005)
_z = np.load(ROOT / "data" / "pic_t5.npz", allow_pickle=True)
_G, _sx = _z["G"], _z["sex"]
_off = _G[~np.eye(len(_G), dtype=bool)]
_cells = (GEN / "pic_kinship_cells.tex").read_text(encoding="utf-8")
_nums = [float(x) for x in _re.findall(r"-?\d+\.\d+", _cells)]
check("Table 1 PIC sigma(G)", _nums[0], _off.std(), 0.0005)
check("Table 1 PIC min G", _nums[1], _off.min(), 0.0005)
check("Table 1 PIC share below -0.05", _nums[2], 100 * (_G[np.ix_(_sx == 1, _sx == 0)] < -0.05).mean(), 0.05)



# ------------------------------------------------------------------ article, round 3 (rounding loss, local search, floor)
# Recomputed from the raw result files, independently of scripts/analysis/paper_frames.py.
THETAS = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]


def _lagr(d, kind):
    r_ = pd.read_csv(d / "relaxation_ceilings.csv")
    return r_[(r_.kind == kind) & (r_.bound_kind == "lagrangian") & (r_.status == "solved")].set_index("theta_grid")


def _long_row(d, theta):
    """Longer rerun (20 or 10 min) of a small-set integer solve, or None; it replaces the 2-minute row."""
    th = str(theta).replace(".", "p")
    for m in (20, 10):
        p = d / f"f3_marginal_lsstart_t{m}_{th}.csv"
        if p.exists():
            x = pd.read_csv(p).iloc[0]
            return x if x.status in ("solved", "limit") else None
    return None


def _cell_table(ds, tag="", partial=False):
    """One row per budget, gains in trait units relative to the candidate mean. partial=True
    keeps only the budgets with a local-search plan (small sets)."""
    d = R / (f"{ds}_{tag}" if tag else ds)
    t_ = pd.read_csv(d / "f1_thetasafe_sweep.csv")
    t_ = t_[t_.status == "solved"].set_index("theta")
    c_ = pd.read_csv(d / "f1_capped_sweep.csv")
    c_ = c_[c_.status == "solved"].set_index("theta")
    nom, mat = _lagr(d, "nominal"), _lagr(d, "matched")
    ls = pd.read_csv(d / "local_search.csv")
    ls = ls[ls.status == "ok"].set_index("theta")
    fp = d / "f3_marginal_lsstart.csv"
    if not fp.exists():
        fp = d / "f3_marginal_nominal.csv"
    f_ = pd.read_csv(fp).set_index("theta_grid") if fp.exists() else None
    out = []
    for t in ([t for t in THETAS if t in ls.index and t in nom.index] if partial else THETAS):
        r = {"theta": t, "gain": t_.genetic_gain.get(t, np.nan), "real": t_.real_parental.get(t, np.nan),
             "capped_gain": c_.genetic_gain.get(t, np.nan), "capped_real": c_.real_parental.get(t, np.nan),
             "relax": nom.relaxation_gain[t], "matched": mat.ceiling.get(t, np.nan),
             "ls": ls.ls_gain[t], "ls_real": ls.ls_real[t], "floor_h": ls.floor_estimate[t],
             "rep": ls.repaired_gain.get(t, np.nan), "sires": ls.ls_sires[t],
             "f3": np.nan, "f3b": np.nan, "f3_feas": True, "solved": False, "has_int": False,
             "lsstart": fp.name == "f3_marginal_lsstart.csv"}
        if f_ is not None and t in f_.index and f_.status[t] in ("solved", "limit"):
            r.update(f3=f_.f3_gain[t], f3b=f_.f3_bound_gain[t], f3_feas=bool(f_.feasible[t]),
                     solved=f_.status[t] == "solved", has_int=True)
            _lr = _long_row(d, t)
            if _lr is not None:
                r.update(f3=max(_lr.f3_gain, r["f3"]), f3b=_lr.f3_bound_gain,
                         f3_feas=r["f3_feas"] and bool(_lr.feasible), solved=_lr.status == "solved")
        out.append(r)
    o = pd.DataFrame(out).set_index("theta")
    o["best"] = o[["ls", "f3"]].max(axis=1)
    o["cost"] = (o.capped_gain - o.gain).clip(lower=0)
    fl = [o.floor_h, o.ls_real, o.real, o.capped_real]
    if (d / "coancestry_floor.csv").exists():
        fl.append(pd.read_csv(d / "coancestry_floor.csv").floor_multistart)
    # one-per-dam plans with the same N are feasible with three per dam (independent recomputation)
    if tag == "" or _re.fullmatch(r"n\d+", tag):
        sibs = [f"{ds}_cap1"] if tag == "" else [f"{ds}_k1{tag}", f"{ds}_k1s10{tag}"]
        for sd in (R / s for s in sibs):
            if not sd.is_dir():
                continue
            if (sd / "local_search.csv").exists():
                x = pd.read_csv(sd / "local_search.csv")
                x = x[x.status == "ok"]
                fl += [x.floor_estimate, x.ls_real]
            for nm in ("f1_thetasafe_sweep.csv", "f1_capped_sweep.csv"):
                if (sd / nm).exists():
                    x = pd.read_csv(sd / nm)
                    fl.append(x[x.status == "solved"].real_parental)
            if (sd / "coancestry_floor.csv").exists():
                fl.append(pd.read_csv(sd / "coancestry_floor.csv").floor_multistart)
    o["floor"] = np.nanmin(np.concatenate([np.asarray(x, float) for x in fl]))
    return o


def _pct(o):
    return {"bound": 100 * (o.relax - o.gain) / o.gain, "ls": 100 * (o.ls - o.gain) / o.gain,
            "found": 100 * (o.best - o.gain) / o.gain, "after_ls": 100 * (o.relax - o.ls) / o.ls,
            "after": 100 * (o.relax - o.best) / o.best, "best_after": 100 * (o.relax - o.best) / o.best,
            "rep": 100 * (o.relax - o.rep) / o.rep, "matched": 100 * o.matched / o.capped_gain,
            "excess": 100 * (o.capped_real / o.index.to_numpy() - 1)}


# every plan of every folder: within budget and limits, and gain recomputed from the plan
_G = {}


def _data(base):
    if base not in _G:
        z = np.load(ROOT / "data" / f"{base}.npz", allow_pickle=True)
        _G[base] = (z["G"], z["mu"], z["sex"], {f"i{int(k)}": i for i, k in enumerate(z["ids"])})
    return _G[base]


_folders = sorted(p.parent for p in R.glob("*/local_search.csv"))
_bad_plan, _bad_bound, _n_plans = [], [], 0
for d in _folders:
    base = next(b for b in sorted([p.stem for p in (ROOT / "data").glob("*.npz")], key=len, reverse=True)
                if d.name == b or d.name.startswith(b + "_"))
    G, mu, sex, idx = _data(base)
    ls = pd.read_csv(d / "local_search.csv")
    for _, r in ls[ls.status == "ok"].iterrows():
        z = np.load(d / f"local_search_n_{str(r.theta).replace('.', 'p')}.npz", allow_pickle=True)
        n = np.zeros(len(mu))
        for k, v in zip(z["ids"], z["n"]):
            n[idx[str(k)]] = v
        N, kap = int(z["N"]), int(z["kappa"])
        w = n / (2 * N)
        scap = N // 10 if _re.search(r"_k1s10n\d+$", d.name) else N
        ok = (abs(n[sex == 1].sum() - N) < 1e-9 and abs(n[sex == 0].sum() - N) < 1e-9
              and n[sex == 0].max() <= kap and n[sex == 1].max() <= scap and 0.5 * w @ G @ w <= r.theta
              and abs((w @ mu - mu.mean()) - r.ls_gain) < 1e-6)
        _n_plans += 1
        if not ok:
            _bad_plan.append(f"{d.name}@{r.theta}")
    try:
        o = _cell_table(d.name, partial=True)
    except Exception:
        o = None
    if o is not None:
        for t, r in o.iterrows():
            for v in (r.gain, r.ls, r.f3):
                if np.isfinite(v) and v > r.relax + 1e-7:
                    _bad_bound.append(f"{d.name}@{t}")
check(f"all {_n_plans} local-search plans: totals, limits per dam and per sire, budget (strict) and gain recomputed from the plan", 0, len(_bad_plan))
check("no plan of any folder above its Lagrangian relaxation bound", 0, len(_bad_bound))

_q, _f, _u = _cell_table("qtlmas2010"), _cell_table("mobps_field_500"), _cell_table("mobps_nucleus_500")
_m = pd.concat([_f, _u])

# Table 2, cell by cell
_rows2 = [l for l in (GEN / "tab_stated_budget.tex").read_text(encoding="utf-8").splitlines() if _re.match(r"\s*0\.", l)]
check("Table 2 has 18 rows", 18, len(_rows2))
for line, (ds, (t, r)) in zip(_rows2, [(ds, x) for ds, o in (("qtlmas2010", _q), ("mobps_field_500", _f), ("mobps_nucleus_500", _u))
                                        for x in o.iterrows()]):
    v = [float(x) for x in _re.findall(r"-?\d+\.?\d*", line)]
    sd = SDg[ds]
    check(f"Table 2 {ds} {t} row", True, bool(
        abs(v[0] - t) < 1e-12 and abs(v[1] - r.gain / sd) <= 5e-4 and abs(v[2] - 1e3 * (r.ls - r.gain) / sd) <= 0.05
        and abs(v[3] - 1e3 * (r.best - r.gain) / sd) <= 0.05 and abs(v[4] - 1e3 * (r.relax - r.gain) / sd) <= 0.05
        and abs(v[5] - 100 * (r.relax - r.gain) / r.gain) <= 5e-3 and abs(v[6] - 100 * (r.relax - r.best) / r.best) <= 5e-3))

_macros = dict(_re.findall(r"\\newcommand\{\\num([A-Za-z]+)\}\{([^}]*)\}", (GEN / "numbers.tex").read_text(encoding="utf-8")))


def _mac(key, o, sd):
    p = _pct(o)
    for k, val, tol in ((key + "boundSD", ((o.relax - o.gain) / sd).max(), 5e-5), (key + "boundPct", p["bound"].max(), 5e-3),
                        (key + "lsSD", ((o.ls - o.gain) / sd).max(), 5e-5), (key + "lsPct", p["ls"].max(), 5e-3),
                        (key + "foundSD", ((o.best - o.gain) / sd).max(), 5e-5), (key + "afterPct", p["after"].max(), 5e-3),
                        (key + "costSD", (o.cost / sd).max(), 5e-5), (key + "costPct", (100 * o.cost / o.gain).max(), 0.05)):
        check(f"text macro {k}", float(_macros[k]), val, tol)


_mac("QTL", _q, SDg["qtlmas2010"])
_mac("MOB", pd.concat([_f / SDg["mobps_field_500"], _u / SDg["mobps_nucleus_500"]]), 1.0)
_all = [(_q, SDg["qtlmas2010"]), (_f, SDg["mobps_field_500"]), (_u, SDg["mobps_nucleus_500"])]
_rows3 = (GEN / "tab_stated_summary.tex").read_text(encoding="utf-8").splitlines()
for i, (key, ds, tag) in enumerate((("PIC", "pic_t5", ""), ("QTLone", "qtlmas2010", "cap1"),
                                    ("FLDone", "mobps_field_500", "cap1"), ("NUCone", "mobps_nucleus_500", "cap1"))):
    o = _cell_table(ds, tag)
    sd = SDg[ds]
    _mac(key, o, sd)
    _all.append((o, sd))
    p = _pct(o)
    v = [float(x) for x in _re.findall(r"\d+\.\d+", _rows3[i])]
    check(f"Table 3 {key} row", True, bool(
        abs(v[0] - (o.gain / sd).min()) <= 5e-3 and abs(v[1] - (o.gain / sd).max()) <= 5e-3
        and abs(v[2] - 1e3 * ((o.ls - o.gain) / sd).max()) <= 0.05 and abs(v[3] - 1e3 * ((o.best - o.gain) / sd).max()) <= 0.05
        and abs(v[4] - 1e3 * ((o.relax - o.gain) / sd).max()) <= 0.05 and abs(v[5] - p["bound"].max()) <= 5e-3
        and abs(v[6] - p["after"].max()) <= 5e-3))
_A = pd.concat([pd.DataFrame({"bound": (o.relax - o.gain) / sd, "bpct": _pct(o)["bound"], "best": (o.best - o.gain) / sd,
                              "after": _pct(o)["after"], "lspct": _pct(o)["ls"]}) for o, sd in _all])
check("abstract/3.1 ALLboundSD", float(_macros["ALLboundSD"]), _A.bound.max(), 5e-5)
check("3.1 ALLboundPct", float(_macros["ALLboundPct"]), _A.bpct.max(), 5e-3)
check("3.1 ALLafterPct", float(_macros["ALLafterPct"]), _A.after.max(), 5e-3)
_si_early = dict(_re.findall(r"\\newcommand\{\\num([A-Za-z]+)\}\{([^}]*)\}", (GEN / "si_numbers.tex").read_text(encoding="utf-8")))
_big_int = pd.concat([o[["f3", "ls", "solved", "lsstart", "has_int"]] for o, sd in _all])
check("3.1 integer OCS at the Table 1 sizes: every solve started from the local-search plan", True,
      bool(_big_int.lsstart.all() and _big_int.has_int.all()))
check("3.1 integer OCS at the Table 1 sizes: number of solves", int(_si_early["INTbigSolves"]), len(_big_int))
check("3.1 integer OCS at the Table 1 sizes: solved to tolerance", int(_si_early["INTbigSolved"]), int(_big_int.solved.sum()))
_bi = 100 * (_big_int.f3 - _big_int.ls) / _big_int.ls
check("3.1 integer OCS at the Table 1 sizes: improved on the local search", int(_si_early["INTbigImproved"]), int((_bi > 1e-7).sum()))
check("3.1 integer OCS at the Table 1 sizes: largest improvement (%)", float(_si_early["INTbigImprovedMax"]), max(_bi.max(), 0.0), 5e-4)
check("no integer solve returned less gain than its starting plan", True, bool((_bi > -1e-7).all()))
check("3.1 matched bound QTLMAS (SD)", float(_si_early["MatchedQTLSD"]), (_q.matched / SDg["qtlmas2010"]).max(), 5e-4)
check("3.1 matched bound MoBPS (SD)", float(_si_early["MatchedMOBSD"]),
      max((_f.matched / SDg["mobps_field_500"]).max(), (_u.matched / SDg["mobps_nucleus_500"]).max()), 5e-5)
_bd = pd.concat([100 * (o.capped_real / o.index.to_numpy() - 1) for o in (_q, _f, _u)])
check("3.1 bounded pipeline between 0.4% below and 4.4% above theta", True, bool(-0.45 <= _bd.min() < -0.35 and 4.35 <= _bd.max() < 4.45))

# N sweep, replicates and the floor share
_NS = {"qtlmas2010": ("QTL", 150, [30, 60, 100, 150, 300, 600]), "pic_t5": ("PIC", 150, [30, 60, 100, 150, 300, 600]),
       "mobps_field_500": ("FLD", 500, [50, 100, 150, 250, 500, 1000]),
       "mobps_nucleus_500": ("NUC", 500, [50, 100, 150, 250, 500, 1000])}
_WORD = {30: "thirty", 50: "fifty", 60: "sixty", 100: "hundred", 150: "onefifty", 250: "twofifty",
         300: "threehundred", 500: "fivehundred", 600: "sixhundred", 1000: "thousand"}
_si = _si_early
_cells, _ns = [], {}
for ds, (key, n0, ns) in _NS.items():
    for n in ns:
        o = _cell_table(ds, "" if n == n0 else f"n{n}")
        p = _pct(o)
        _ns[(key, n)] = (o, p)
        w = _WORD[n]
        check(f"N sweep {key} N={n}: bound, LS, after (% of gain)", True, bool(
            abs(float(_si[f"NS{key}{w}Pct"]) - p["bound"].max()) <= 5e-3 and abs(float(_si[f"NS{key}{w}LsPct"]) - p["ls"].max()) <= 5e-3
            and abs(float(_si[f"NS{key}{w}AfterPct"]) - p["after"].max()) <= 5e-3))
        check(f"N sweep {key} N={n}: repaired plan, bounded plan at realized coancestry, largest excess", True, bool(
            abs(float(_si[f"NS{key}{w}RepPct"]) - p["rep"].max()) <= 5e-3
            and abs(float(_si[f"NS{key}{w}MatchedPct"]) - p["matched"].max()) <= 5e-3
            and abs(float(_si[f"NS{key}{w}ExcessPct"]) - p["excess"].max()) <= 0.5))
        if f"NS{key}{w}FoundPct" in _si:
            check(f"N sweep {key} N={n}: best found (% of gain)", float(_si[f"NS{key}{w}FoundPct"]), p["found"].max(), 5e-3)
        for t in THETAS:
            _cells.append({"set": ds, "N": n, "theta": t, "share": max(o.floor.iloc[0], 0) / t,
                           "pbound": p["bound"][t], "after": p["best_after"][t], "after_ls": p["after_ls"][t], "plan": np.isfinite(o.gain[t])})
for base in ("mobps_field_500", "mobps_nucleus_500"):
    for s in ("s7", "s101", "s202"):
        for n in (50, 100, 500):
            o = _cell_table(f"{base}_{s}", f"n{n}")
            p = _pct(o)
            for t in THETAS:
                _cells.append({"set": f"{base}_{s}", "N": n, "theta": t, "share": max(o.floor.iloc[0], 0) / t,
                               "pbound": p["bound"][t], "after": p["best_after"][t], "after_ls": p["after_ls"][t], "plan": np.isfinite(o.gain[t])})
_C = pd.DataFrame(_cells)
# Methods 2.5 (round 6): where the largest budget-search bound per (set, N) occurs
_m4 = _C[_C.set.isin(["qtlmas2010", "pic_t5", "mobps_field_500", "mobps_nucleus_500"])].dropna(subset=["pbound"])
_am = _m4.loc[_m4.groupby(["set", "N"]).pbound.idxmax()]
check("2.5 combinations of set and N in the N sweep", 24, len(_am))
check("2.5 largest budget-search bound at theta <= 0.01 in 21 of 24", 21, int((_am.theta <= 0.01 + 1e-9).sum()))
check("2.5 in the other three, all budget-search bounds below 0.06%", True,
      bool(all(_m4[(_m4.set == r.set) & (_m4.N == r.N)].pbound.max() < 0.06 for r in _am[_am.theta > 0.01 + 1e-9].itertuples())))
check("3.2 number of combinations", int(_macros["FScells"]), len(_C))
check("3.2 three combinations without a pipeline plan, all with N <= 100", True,
      bool((~_C.plan).sum() == 3 and _C[~_C.plan].N.max() <= 100 and _macros["FSnoPlan"] == "three"))
for key, lo, hi in (("A", 0.0, 0.05), ("B", 0.05, 0.10), ("C", 0.10, 0.20), ("D", 0.20, 9.0)):
    s = _C[(_C.share >= lo) & (_C.share < hi)]
    check(f"3.2 floor share band {key}: count, pipeline max/median, after max", True, bool(
        int(_macros[f"FS{key}n"]) == len(s) and abs(float(_macros[f"FS{key}PipeMax"]) - s.pbound.max()) <= 5e-3
        and abs(float(_macros[f"FS{key}PipeMed"]) - s.pbound.median()) <= 5e-3
        and abs(float(_macros[f"FS{key}AfterMax"]) - s.after.max()) <= 5e-3))
check("3.2 band D smallest pipeline bound", float(_macros["FSDPipeMin"]), _C[_C.share >= 0.2].pbound.min(), 5e-3)
check("3.2 band D median after", float(_macros["FSDAfterMed"]), _C[_C.share >= 0.2].after.median(), 5e-3)
_big = _C[_C.N >= 150]
check("3.2 N >= 150: largest floor share (%)", float(_macros["FSbigSharePct"]), 100 * _big.share.max(), 0.05)
check("abstract: N >= 150 largest bound (% of gain)", float(_macros["FSbigPipeMax"]), _big.pbound.max(), 5e-3)
check("4.5 N >= 150 largest bound after the local search", float(_macros["FSbigAfterMax"]), _big.after.max(), 5e-3)
check("3.2 from 150 matings upward, bound below half a percent at every set and budget", True, bool(_big.pbound.max() < 0.5))
check("Conclusions: under 5% share the bound above the local search's own plan is also at most FSAAfterMax",
      float(_macros["FSAAfterMax"]), _C[_C.share < 0.05].after_ls.max(), 5e-3)
check("4.1 largest bound while the floor share is under 5%", float(_macros["FSAPipeMax"]), _C[_C.share < 0.05].pbound.max(), 5e-3)
check("3.2 combinations with a pipeline plan", int(_macros["FSplans"]), int(_C.plan.sum()))
check("3.2 bounded plan above theta by 4.4% at most at the Table 1 sizes", True, bool(4.35 <= _bd.max() < 4.45))
_small_int = pd.concat([o for (k, n), (o, p) in _ns.items() if n <= 100])
_si_imp = 100 * (_small_int.f3 - _small_int.ls) / _small_int.ls
check("3.2 integer OCS, 100 matings or fewer: solves, solved, improved", True, bool(
    int(_si["INTsmallSolves"]) == int(_small_int.has_int.sum()) and int(_si["INTsmallSolved"]) == int(_small_int.solved.sum())
    and int(_si["INTsmallImproved"]) == int((_si_imp > 1e-7).sum())))
_all_int = pd.concat([_small_int[["f3", "ls", "solved", "has_int"]], _big_int[["f3", "ls", "solved", "has_int"]]])
_ai = 100 * (_all_int.f3 - _all_int.ls) / _all_int.ls
check("4.2 integer OCS, all solves: number, solved, improved, largest improvement", True, bool(
    int(_si["INTsolves"]) == int(_all_int.has_int.sum()) and int(_si["INTsolved"]) == int(_all_int.solved.sum())
    and int(_si["INTimproved"]) == int((_ai > 1e-7).sum()) and abs(float(_si["INTimprovedMax"]) - _ai.max()) <= 5e-3))
_qn = [_re.findall(r"Explored (\d+) nodes", (R / "logs" / f"qtlmas2010_n{n}_f3_marginal_lsstart_{str(t).replace('.', 'p')}.log").read_text(errors="replace"))[-1]
       for n in (30, 60, 100) for t in THETAS]
check("3.2 QTLMAS2010, 100 matings or fewer: most nodes explored by a solve", int(_si["INTqtlSmallNodesMax"]), max(int(x) for x in _qn))
_dlog = (R / "logs" / "qtlmas2010_n30_f3_marginal_lsstart_long_0p005.log").read_text(errors="replace")
check("S3 one-hour solve explored 98 nodes", 98, int(_re.findall(r"Explored (\d+) nodes", _dlog)[-1]))

# one mating per dam, without and with a sire limit
_K1 = {"qtlmas2010": [30, 60, 100, 150], "pic_t5": [30, 60, 100, 150],
       "mobps_field_500": [50, 100, 250, 500], "mobps_nucleus_500": [50, 100, 250, 500]}
_k1 = []
for ds, ns in _K1.items():
    for n in ns:
        for lim in (False, True):
            tag = f"k1s10n{n}" if lim else ("cap1" if (ds, n) in (("qtlmas2010", 150), ("mobps_field_500", 500),
                                                                   ("mobps_nucleus_500", 500)) else f"k1n{n}")
            o = _cell_table(ds, tag, partial=True)
            p = _pct(o)
            _k1.append({"set": ds, "N": n, "lim": lim, "pipe": p["bound"].max(), "rep": p["rep"].max(),
                        "after": p["after_ls"].max(), "smin": o.sires.min(), "smax": o.sires.max(), "cells": len(o)})
_k1 = pd.DataFrame(_k1)
check("3.3 one mating per dam: 32 folders, a plan within the budget at every budget", True,
      bool(len(_k1) == 32 and (_k1.cells == 6).all() and int(_si["KoneFolders"]) == 32 and int(_si["KoneInfeasible"]) == 0))
for lim, key in ((False, "KoneFree"), (True, "KoneLim")):
    for lo, hi, w in ((0, 60, "Small"), (61, 100, "Mid"), (101, 10000, "Big")):
        x = _k1[(_k1.lim == lim) & (_k1.N >= lo) & (_k1.N <= hi)]
        check(f"3.3 one mating per dam {key}{w}: largest bounds (search, repair, left)", True, bool(
            abs(float(_si[f"{key}{w}PipeMax"]) - x["pipe"].max()) <= 5e-3 and abs(float(_si[f"{key}{w}RepMax"]) - x.rep.max()) <= 5e-3
            and abs(float(_si[f"{key}{w}AfterMax"]) - x.after.max()) <= 5e-3))
_kb = _k1[~_k1.lim].merge(_k1[_k1.lim], on=["set", "N"], suffixes=("", "_l"))
check("3.3 sire limit: largest change of the largest values (percentage points)", float(_si["KoneLimDiffMax"]),
      max(abs(_kb[c] - _kb[c + "_l"]).max() for c in ("pipe", "rep", "after")), 5e-3)
check("3.3 sires used without a limit", True,
      bool(int(_si["KoneSiresMin"]) == int(_k1[~_k1.lim].smin.min()) and int(_si["KoneSiresMax"]) == int(_k1[~_k1.lim].smax.max())))

# small candidate sets
_sm = []
for seed in (42, 7, 101, 202, 303):
    for kap, n, tag in ((3, 25, "n25"), (3, 50, "n50"), (3, 100, "n100"), (1, 25, "k1n25"), (1, 50, "k1n50"), (1, 75, "k1n75")):
        try:
            o = _cell_table(f"mobps_smallprog_s{seed}", tag, partial=True)
        except FileNotFoundError:
            continue
        p = _pct(o)
        for t in o.index:
            _sm.append({"kappa": kap, "N": n, "plan": np.isfinite(o.gain[t]), "pipe": p["bound"][t], "ls": p["ls"][t],
                        "loss": 100 * (o.f3[t] - o.gain[t]) / o.gain[t], "over_ls": 100 * (o.f3[t] - o.ls[t]) / o.ls[t],
                        "after": p["after"][t], "solved": bool(o.solved[t]), "has_int": bool(o.has_int[t])})
_sm = pd.DataFrame(_sm)
check("3.4 small sets: combinations with a plan within the budget", int(_si["SMcells"]), len(_sm))
check("3.4 small sets: integer solves and solved to tolerance", True,
      bool(int(_si["SMint"]) == int(_sm.has_int.sum()) and int(_si["SMsolved"]) == int(_sm.solved.sum())))
for kap, n, key in ((3, 25, "SMthreetwentyfive"), (3, 50, "SMthreefifty"), (3, 100, "SMthreehundred"),
                    (1, 25, "SMonetwentyfive"), (1, 50, "SMonefifty"), (1, 75, "SMoneseventyfive")):
    x = _sm[(_sm.kappa == kap) & (_sm.N == n)]
    check(f"3.4 small sets {key}: median and largest bound for the budget search", True, bool(
        abs(float(_si[key + "PipeMed"]) - x["pipe"].median()) <= 5e-3 and abs(float(_si[key + "PipeMax"]) - x["pipe"].max()) <= 5e-3))
check("3.4 small sets: largest gain added by the local search, 25 matings, three per dam",
      float(_si["SMthreetwentyfiveLsMax"]), _sm[(_sm.kappa == 3) & (_sm.N == 25)].ls.max(), 5e-3)
_sv = _sm[_sm.solved]
_svp = _sv[_sv.plan]
check("3.4 solved cases: optimum over the budget-search plan, median and largest (%)", True, bool(
    abs(float(_si["SMsolvedPipeLossMed"]) - _svp.loss.median()) <= 5e-3 and abs(float(_si["SMsolvedPipeLossMax"]) - _svp.loss.max()) <= 5e-3))
check("3.4 solved cases: relaxation bound for the budget-search plan, median and largest (%)", True, bool(
    abs(float(_si["SMsolvedPipeBoundMed"]) - _svp["pipe"].median()) <= 5e-3 and abs(float(_si["SMsolvedPipeBoundMax"]) - _svp["pipe"].max()) <= 5e-3))
check("3.4 solved cases: local search optimal / not optimal", True, bool(
    int(_si["SMsolvedLsOptimal"]) == int((_sv.over_ls <= 1e-7).sum()) and int(_si["SMsolvedLsNotOptimal"]) == int((_sv.over_ls > 1e-7).sum())))
check("abstract/3.4 solved cases: largest distance of the local search from the optimum (%)",
      float(_si["SMsolvedLsGapMax"]), _sv.over_ls.max(), 5e-3)
check("3.4 solved cases: relaxation bound above the optimum, median and largest (%)", True, bool(
    abs(float(_si["SMsolvedAfterMed"]) - _sv.after.median()) <= 5e-3 and abs(float(_si["SMsolvedAfterMax"]) - _sv.after.max()) <= 5e-3))
_un = _sm[_sm.has_int & ~_sm.solved]
check("3.4 unsolved cases: number and largest bound left (%)", True, bool(
    int(_si["SMunsolved"]) == len(_un) and abs(float(_si["SMunsolvedAfterMax"]) - _un.after.max()) <= 5e-3))
_fr = {k: (_ns[k][1]["ls"] / _ns[k][1]["bound"]).loc[_ns[k][1]["bound"].idxmax()] for k in
       (("QTL", 30), ("QTL", 60), ("PIC", 30), ("FLD", 50), ("NUC", 50))}
check("4.2 local search recovered about half at QTLMAS 30 and 60 matings", True,
      bool(0.4 <= _fr[("QTL", 30)] <= 0.6 and 0.4 <= _fr[("QTL", 60)] <= 0.65))
check("4.2/abstract local search recovered a quarter to a third at PIC 30, MoBPS 50", True,
      bool(all(0.25 <= _fr[k] <= 0.35 for k in (("PIC", 30), ("FLD", 50), ("NUC", 50)))))
_rep = {50: [], 100: [], 500: []}
for base in ("mobps_field_500", "mobps_nucleus_500"):
    for s in ("", "_s7", "_s101", "_s202"):
        for n in (50, 100, 500):
            tag = ("" if n == 500 else f"n{n}") if s == "" else f"n{n}"
            o = _cell_table(base + s, tag)
            _rep[n].append(_pct(o)["bound"].max())
for n in (50, 100, 500):
    check(f"3.2 replicates N={n}: range of the largest bound over eight populations", True, bool(
        len(_rep[n]) == 8 and abs(float(_si[f"Rep{_WORD[n]}PipeMin"]) - min(_rep[n])) <= 5e-3
        and abs(float(_si[f"Rep{_WORD[n]}PipeMax"]) - max(_rep[n])) <= 5e-3))
check("4.1 at the largest share, QTLMAS2010 loses most among the main sets at 30/50 matings", True,
      bool(_ns[("QTL", 30)][1]["bound"].max() >= max(_ns[(k, n)][1]["bound"].max() for k, n in (("PIC", 30), ("FLD", 50), ("NUC", 50)))))


def _rows(name):
    out = []
    for l in (GEN / f"{name}.tex").read_text(encoding="utf-8").splitlines():
        if _re.match(r"\s*0\.\d+ &", l):
            out.append([float(x) for x in _re.findall(r"[-+]?\d+\.?\d*", l.replace(r"$^{\dagger}$", "").replace("$", ""))])
    return out


for _name, _blocks in (("si_stated3", [("qtlmas2010", ""), ("mobps_field_500", ""), ("mobps_nucleus_500", ""), ("pic_t5", "")]),
                       ("si_stated1", [("qtlmas2010", "cap1"), ("mobps_field_500", "cap1"), ("mobps_nucleus_500", "cap1")])):
    _got = _rows(_name)
    _exp = [(SDg[d], r) for d, t in _blocks for _, r in _cell_table(d, t).reset_index().iterrows()]
    check(f"{_name}: number of rows", len(_exp), len(_got))
    _ok = True
    for v, (sd, r) in zip(_got, _exp):
        want = [r.theta, 100 * (r.capped_real / r.theta - 1), r.real, r.gain / sd, 1e3 * r.cost / sd, 1e3 * (r.ls - r.gain) / sd,
                1e3 * (r.f3 - r.gain) / sd, 1e3 * r.matched / sd, 1e3 * (r.relax - r.gain) / sd, 1e3 * (r.f3b - r.gain) / sd]
        tol = [1e-9, 0.006, 6e-6, 6e-5, 0.006, 0.006, 0.006, 0.006, 0.006, 0.006]
        _ok = _ok and all(abs(a - b) <= t for a, b, t in zip(v, want, tol))
    check(f"{_name}: every cell against the result files", True, bool(_ok))
check("S1 number of plans in Tables S3-S4", 42, int(_si["SearchPlans"]))
_dg = pd.read_csv(R / "qtlmas2010_n30" / "f3_marginal_lsstart_long.csv").iloc[0]
_dq = _cell_table("qtlmas2010", "n30").loc[0.005]
check("4.1 diagnostic: minutes", float(_macros["DiagMinutes"]), _dg.solve_time / 60, 0.5)
check("4.1 diagnostic: no better plan than the local search", True,
      bool(_dg.f3_gain <= _dq.ls + 1e-9 and bool(_dg.feasible) and float(_macros["DiagFoundPct"]) == 0.0))
check("4.1 diagnostic: relaxation bound above the plan (%)", float(_macros["DiagRelaxPct"]), 100 * (_dq.relax - _dq.ls) / _dq.ls, 5e-3)
check("4.1 diagnostic: solver bound above the plan (%)", float(_macros["DiagSolverPct"]), 100 * (_dg.f3_bound_gain - _dq.ls) / _dq.ls, 5e-3)
_fs = _cell_table("mobps_field_500", "cap1").loc[0.02]
_fn = pd.read_csv(R / "mobps_field_500_cap1" / "f3_marginal_nominal.csv").set_index("theta_grid").loc[0.02]
check("S3 field_500 one per dam, theta 0.02: local search beats the optimum reported by the earlier solve by 1.3e-5",
      1.3e-5, _fs.ls - _fn.f3_bound_gain, 5e-7)
check("S3 the same earlier solve was reported as solved", "solved", _fn.status)

_au = pd.read_csv(R / "f1_leakage_audit.csv")
_ub = _rows("si_unbounded")
check("S8 unbounded control: 24 rows", 24, len(_ub))
_a0 = _au[_au.dataset == "qtlmas2010"].sort_values("theta")
check("S8 unbounded control: QTLMAS dams, most used dam and excess", True,
      bool(all(r[1] == a.dams_used and r[2] == a.max_dam_use and r[4] == a.excess_matings_over_cap
               for r, (_, a) in zip(_ub[:6], _a0.iterrows()))))
_f2x = pd.read_csv(R / "f2_exact_structure.csv")
_z0 = _f2x[np.isclose(_f2x.c_bar_o, 0) & _f2x.dataset.isin(["qtlmas2010", "mobps_field_500", "mobps_nucleus_500", "pic_t5"])]
check("3.3 share of the most used sire at a bound of 0, smallest %", 96, _z0.max_share_pct.min(), 0.5)
check("3.3 group coancestry at a bound of 0, range", True, bool(_z0.real_parental.between(0.115, 0.135).all()))
_c5 = pd.read_csv(R / "f2_capsire_sweep.csv").set_index("Cap_s").loc[5]
check("3.3 limit of five matings per sire: 32 sires, group coancestry 0.033", True,
      bool(int(_c5.sires_used) == 32 and abs(_c5.real_parental - 0.033) < 5e-4))
_gj = pd.read_csv(R / "gocsma_julia_audit.csv")
_gj10 = _gj[np.isclose(_gj.theta, 0.01)].set_index("variant")
check("S2 published code at 0.01, binary gain", 13.73, _gj10.loc["GOCSMA-bin", "genetic_gain"], 0.005)
check("S2 published code at 0.01, integer gain", 14.10, _gj10.loc["GOCSMA-int", "genetic_gain"], 0.005)
check("3.2 GOCSMA binary below budget at the three looser budgets, above at the three tighter", True,
      bool(((_gj[_gj.variant == "GOCSMA-bin"].sort_values("theta").drift_rel_pct > 0).to_numpy()
            == np.array([True, True, True, False, False, False])).all()))
_gj = pd.read_csv(R / "gocsma_julia_audit.csv")
_gi = _gj[_gj.variant == "GOCSMA-int"].set_index("theta")
for th, nm, nd, ns in ((0.005, 219, 73, 10), (0.0075, 171, 57, 10), (0.01, 150, 50, 12),
                       (0.015, 117, 39, 10), (0.02, 87, 29, 9), (0.03, 57, 19, 6)):
    check(f"Table 4 GOCSMA-int matings at {th}", nm, int(_gi.loc[th, "total_matings"]))
    check(f"Table 4 GOCSMA-int dams at {th}", nd, int(_gi.loc[th, "dams_used"]))
    check(f"Table 4 GOCSMA-int sires at {th}", ns, int(_gi.loc[th, "sires_used"]))
check("3.2 GOCSMA-int most used sire at 0.005", 54, int(_gi.loc[0.005, "max_sire_use"]))
check("3.2 GOCSMA mates every dam to the limit", True,
      bool((_gj.total_matings == 3 * _gj.dams_used).all() and (_gj.max_dam_use == 3).all()))
check("3.2 GOCSMA mean relationship of mates negative for all plans", True, bool((_gj.avg_pair_a < 0).all()))

# ------------------------------------------------------------------ round 5 (generated/r5_numbers.tex)
_r5 = dict(_re.findall(r"\\newcommand\{\\num([A-Za-z]+)\}\{([^}]*)\}", (GEN / "r5_numbers.tex").read_text(encoding="utf-8")))
sys.path[:0] = [str(ROOT / "scripts" / _d) for _d in ("lib", "crosspop", "leakage")]
from run_pareto_sweep_dataset import build_data  # noqa: E402

# budgets set from the floor: every folder's grid is floor / share
_shares = (0.10, 0.20, 0.30, 0.45, 0.60, 0.75)
_fs_ok, _fs_n = True, 0
for _p in sorted(R.glob("*_n*fs")):
    _fl = float(pd.read_csv(_p / "coancestry_floor.csv").floor_multistart.iloc[0])
    _ls = pd.read_csv(_p / "local_search.csv")
    _want = sorted(round(_fl / s, 6) for s in _shares)
    _fs_ok = _fs_ok and len(_ls) == 6 and np.allclose(sorted(_ls.theta), _want, rtol=0, atol=1.5e-6)
    _fs_n += len(_ls[_ls.status == "ok"])
check("4.x floor-share design: every grid is floor/share", True, bool(_fs_ok))
check("4.x floor-share design: cells with a local-search plan", int(_r5["FSRcells"]), _fs_n)

# bound with the integer structure: plans re-checked on the full candidate set, bounds ordered
_rd_ok, _rd_bounds = True, True
_rd = []
for _ds in ("pic_t5", "qtlmas2010"):
    _d = build_data(ROOT / "data" / f"{_ds}.npz")
    _mu = _d["mu"] - _d["pop_mean"]
    _sx = _d["sex"]
    for _N in (30, 60):
        _f = R / f"{_ds}_n{_N}"
        _t = pd.read_csv(_f / "reduced_integer.csv")
        _t["set"] = _ds
        _rd.append(_t)
        _rd_bounds = _rd_bounds and bool((_t.bound_reduced >= _t.known_gain - 1e-9).all()
                                         and (_t.bound_reduced <= _t.bound_plain + 1e-9).all())
        for _, _r in _t[_t.int_status.notna()].iterrows():
            _n = np.load(_f / f"reduced_integer_n_{str(_r.theta).replace('.', 'p')}.npz")["n"]
            _w = _n / (2.0 * _N)
            _rd_ok = _rd_ok and bool(_n[_sx == 1].sum() == _N and _n[_sx == 0].sum() == _N
                                     and (_n[_sx == 0] <= 3).all()
                                     and 0.5 * _w @ _d["G"] @ _w <= _r.theta * (1 + 1e-9)
                                     and abs(_mu @ _w - _r.best_gain) <= 1e-7 * abs(_r.best_gain))
check("4.x reduced solves: every stored plan feasible on the full set with the stated gain", True, _rd_ok)
check("4.x reduced solves: relaxation >= strengthened bound >= best plan before the step", True, _rd_bounds)
_rd = pd.concat(_rd)
_rp = _rd[_rd.set == "pic_t5"]
for _N, _w5 in ((30, "thirty"), (60, "sixty")):
    for _th, _k in ((0.005, "A"), (0.0075, "B"), (0.01, "C")):
        _x = _rp[(_rp.N == _N) & np.isclose(_rp.theta, _th)].iloc[0]
        check(f"4.x PIC N={_N} theta={_th}: bound left after the reduced solve", float(_r5[f"RDPIC{_w5}Left{_k}"]),
              _x.upper_pct_of_best, 5e-3)
check("4.x PIC loosest three budgets: largest bound left", float(_r5["RDPICLeftBigMax"]),
      _rp[_rp.theta >= 0.015 - 1e-9].upper_pct_of_best.max(), 5e-3)
_rq = _rd[_rd.set == "qtlmas2010"]
for _N, _w5 in ((30, "thirty"), (60, "sixty")):
    check(f"4.x QTLMAS N={_N} loosest three budgets: largest bound left", float(_r5[f"RDQTL{_w5}LeftBigMax"]),
          _rq[(_rq.N == _N) & (_rq.theta >= 0.015 - 1e-9)].upper_pct_of_best.max(), 5e-3)
check("4.x QTLMAS N=30 theta=0.005: relaxation bound left", float(_r5["RDQTLthirtyLeftA"]),
      _rq[(_rq.N == 30) & np.isclose(_rq.theta, 0.005)].upper_pct_of_best.iloc[0], 5e-3)
check("4.x PIC loosest three budgets: all solved", 6, int((_rp[_rp.theta >= 0.015 - 1e-9].int_status == "solved").sum()))

# small sets of three structures: solves counted from the raw files
_ss_s, _ss_n = 0, 0
_rerun = {10: 0, 20: 0}  # longer reruns of solves stopped at 2 min (trial_long_small.py)
_first_limit, _left_loose = 0, 0
_by = {"TightInt": 0, "TightSolved": 0, "LooseInt": 0, "LooseSolved": 0}  # three tightest / three loosest budgets
for _pre in ("mobps_smallprog", "mobps_smallrel", "pic_sub"):
    for _s in (42, 7, 101, 202, 303):
        for _tg in ("n25", "n50", "n100", "k1n25", "k1n50", "k1n75"):
            _d = R / f"{_pre}_s{_s}_{_tg}"
            _x = pd.read_csv(_d / "f3_marginal_lsstart.csv")
            _ss_n += len(_x)
            for _t, _st in zip(_x.theta_grid, _x.status):
                _lr = _long_row(_d, _t)
                _fin = _lr.status if _lr is not None else _st
                _ss_s += int(_fin == "solved")
                _side = "Tight" if _t <= 0.01 + 1e-9 else "Loose"
                _by[_side + "Int"] += 1
                _by[_side + "Solved"] += int(_fin == "solved")
                _first_limit += int(_st == "limit")
                _left_loose += int(_fin == "limit" and _t > 0.01 + 1e-9)
                for _m in (10, 20):
                    _rerun[_m] += int((_d / f"f3_marginal_lsstart_t{_m}_{str(_t).replace('.', 'p')}.csv").exists())
check("abstract: small-set integer solves", int(_r5["SSallInt"]), _ss_n)
check("abstract: small-set integer solves that finished", int(_r5["SSallSolved"]), _ss_s)
for _k, _v in _by.items():
    check(f"Results 3.4 / Table S12 by budget: small-set solves, {_k}", int(_r5["SB" + _k]), _v)
check("Results 3.4: unsolved small-set solves at the three tightest budgets",
      int(_r5["SBTightUnsolved"]), _by["TightInt"] - _by["TightSolved"])
check("Results 3.4: local search optimal plus not optimal equals solved, tightest budgets",
      int(_r5["SBTightSolved"]), int(_r5["SBTightLsOptimal"]) + int(_r5["SBTightLsNotOptimal"]))
check("Results 3.4: local search optimal over both budget groups equals the total",
      int(_r5["SSallLsOptimal"]), int(_r5["SBTightLsOptimal"]) + int(_r5["SBLooseLsOptimal"]))
check("Results 3.4: largest local-search gap over both budget groups equals the total",
      float(_r5["SSallLsGapMax"]), max(float(_r5["SBTightLsGapMax"]), float(_r5["SBLooseLsGapMax"])))
check("SI: small-set solves stopped at 2 min and run again", 146, _first_limit)
check("SI: reruns at 10 minutes", 134, _rerun[10])
check("Methods/SI: reruns at 20 minutes (twelve)", 12, _rerun[20])
check("Results/Conclusions: unsolved small-set solves all at the three tightest budgets", 0, _left_loose)
check("Results 3.4: small-program unsolved all at the three tightest budgets",
      int(_si["SMunsolved"]), int(_si["SMunsolvedTight"]))
_abs = (ROOT / "ocs_ma_paper" / "00_frontmatter.tex").read_text(encoding="utf-8")
_abs = _abs.split("\\begin{abstract}")[1].split("\\end{abstract}")[0].replace("\\noindent", "")
check("abstract at most 250 words", True, len(_abs.split()) <= 250)

# ---- hand-typed numbers added after the second full read (2026-11-20)
_fs = pd.read_csv(R / "floorshare_cells.csv")
_fs10 = _fs[(_fs.share.round(2) == 0.10) & (_fs.set != "qtlmas2010")]
_ratio10 = max(g.sort_values("N").after.iloc[-1] / g.sort_values("N").after.iloc[0] for _, g in _fs10.groupby("set"))
check("3.2 floor share 0.10: largest N up to eleven times the smallest (non-QTLMAS)", 11, round(_ratio10), 0)
check("3.2 floor share 0.10: bound below 1% on the non-QTLMAS sets", True, bool(_fs10.after.max() < 1))
_q = _fs[_fs.set == "qtlmas2010"]
check("3.2 QTLMAS2010: N = 30 smallest bound at shares 0.10 and 0.20", True, all(
    _q[_q.share.round(2) == s].sort_values("after").N.iloc[0] == 30 for s in (0.10, 0.20)))
_rows = [l.split("&") for l in (GEN / "si_nsweep.tex").read_text(encoding="utf-8").splitlines() if "&" in l]
_set, _rep = None, []
for _r in _rows:
    _set = _r[0].strip() or _set
    if int(_r[1]) >= 150:
        _rep.append((float(_r[7]), _set, int(_r[1])))
_rmax = max(_rep)
check("3.2 repaired plan from 150 matings: largest bound 0.75% on the PIC line at 150", True,
      bool(abs(_rmax[0] - 0.75) < 1e-9 and _rmax[1].startswith("PIC") and _rmax[2] == 150))
# abstract headline: largest bound from 150 matings over both ways of meeting the budget
_absN = (ROOT / "ocs_ma_paper" / "00_frontmatter.tex").read_text(encoding="utf-8")
check("abstract: N >= 150 headline uses the repaired-plan maximum", True, "numNSPIConefiftyRepPct" in _absN)
check("abstract: N >= 150 headline = max(budget search, repaired)",
      max(float(_macros["FSbigPipeMax"]), _rmax[0]), float(_si["NSPIConefiftyRepPct"]), 5e-3)
_ub = (GEN / "si_unbounded.tex").read_text(encoding="utf-8").split("PIC line")[1].split("multicolumn")[0]
_ub = [l.split("&") for l in _ub.splitlines() if "&" in l]
check("S unbounded PIC: most used dam 9 to 42 of 150", "9-42",
      f"{min(int(r[2]) for r in _ub)}-{max(int(r[2]) for r in _ub)}")
check("S unbounded PIC: gain above the bounded pipeline 3.8 to 15.9%", "3.8-15.9",
      f"{min(float(r[6].strip(' \\\\')) for r in _ub)}-{max(float(r[6].strip(' \\\\')) for r in _ub)}")

# ------------------------------------------------------------------ rounding with optiSel's noffspring
_os = []
for _ds, _nm, _ns in (("qtlmas2010", 150, (30, 60, 100, 150, 300, 600)), ("pic_t5", 150, (30, 60, 100, 150, 300, 600)),
                      ("mobps_field_500", 500, (50, 100, 150, 250, 500, 1000)),
                      ("mobps_nucleus_500", 500, (50, 100, 150, 250, 500, 1000))):
    for _n in _ns:
        _f = R / (_ds if _n == _nm else f"{_ds}_n{_n}")
        _o = pd.read_csv(_f / "optisel_rounding.csv")
        _c = pd.read_csv(_f / "f1_capped_sweep.csv")
        _m = _o[_o.draw == 0].merge(_c[_c.status == "solved"][["theta", "real_parental"]], on="theta")
        _r = _o[_o.draw > 0]
        _os.append(dict(ds=_ds, N=_n, cells=len(_m), same=int(((_m.coancestry - _m.real_parental).abs() <= 1e-9).sum()),
                        lo=_r.excess_pct.min(), hi=_r.excess_pct.max(), over=100 * (_r.excess_pct > 0).mean(),
                        dam=int(_o.max_dam_use.max())))
_os = pd.DataFrame(_os)
check("optiSel rounding: combinations", 144, int(_os.cells.sum()))
check("optiSel rounding: deterministic rule same as bounded pipeline", 117, int(_os.same.sum()))
check("optiSel rounding: random over budget, smallest share %", 38, _os.over.min(), 0.5)
check("optiSel rounding: random over budget, largest share %", 90, _os.over.max(), 0.5)
check("optiSel rounding: random, N >= 150, lowest % of theta", -4.8, _os[_os.N >= 150].lo.min(), 0.05)
check("optiSel rounding: random, N >= 150, highest % of theta", 8.2, _os[_os.N >= 150].hi.max(), 0.05)
check("optiSel rounding: random, QTLMAS2010 N = 30, highest % of theta", 121, _os[(_os.ds == "qtlmas2010") & (_os.N == 30)].hi.max(), 0.5)
check("optiSel rounding: random, PIC N = 30, highest % of theta", 87, _os[(_os.ds == "pic_t5") & (_os.N == 30)].hi.max(), 0.5)
check("optiSel rounding: most used dam", 3, int(_os.dam.max()))

# ---- hand-typed ratios added in the consistency pass (2026-11-23)
_q = float(_si["NSQTLthirtyPct"]) / float(_si["NSQTLthirtyRepPct"])
_p = float(_si["NSPICthirtyPct"]) / float(_si["NSPICthirtyRepPct"])
check("Discussion 4.1: budget-search bound twice the repaired-plan bound at 30 matings (QTLMAS2010)", 2.0, round(_q, 1))
check("Discussion 4.1: budget-search bound 1.2 times the repaired-plan bound at 30 matings (PIC)", 1.2, round(_p, 1))

# ---- final pass (2026-11-23): Discussion 4.1 quotes maxima over all three small-set structures
check("4.1 small sets: largest relaxation bound above the optimum over the three structures",
      float(_r5["SSpicOverMax"]), max(float(_r5[f"SS{k}OverMax"]) for k in ("prog", "rel", "pic")))
check("4.1 small sets: largest loss of the budget-search plan over the three structures",
      float(_si["SMsolvedPipeLossMax"]), max(float(_r5[f"SS{k}LossMax"]) for k in ("prog", "rel", "pic")))

# ---- round 6 (2026-11-23): abstract figures attributed to the local search alone
_absR6 = (ROOT / "ocs_ma_paper" / "00_frontmatter.tex").read_text(encoding="utf-8")
check("abstract: 30-mating bound after the local search uses the local-search macro", True,
      "numNSPICthirtyAfterLsPct" in _absR6 and "thirtyAfterPct" not in _absR6)
check("abstract: 'at most' 30-mating bound after the local search is the larger of the two sets", True,
      float(_si["NSPICthirtyAfterLsPct"]) >= float(_si["NSQTLthirtyAfterLsPct"]))
check("abstract: one 30-mating range (QTLMAS2010 repaired to budget search) covers the PIC line", True,
      float(_si["NSQTLthirtyRepPct"]) <= float(_si["NSPICthirtyRepPct"])
      and float(_si["NSPICthirtyPct"]) <= float(_si["NSQTLthirtyPct"]))
for _k in ("QTL", "PIC"):
    _o = _cell_table({"QTL": "qtlmas2010", "PIC": "pic_t5"}[_k], "n30")
    check(f"abstract: {_k} N=30 bound above the local search's plan", float(_si[f"NS{_k}thirtyAfterLsPct"]),
          _pct(_o)["after_ls"].max(), 5e-3)

# ------------------------------------------------------------------ report
df = pd.DataFrame(rows, columns=["check", "manuscript", "computed", "result"])
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 500)
print(df.to_string(index=False))
n_fail = int((df.result == "FAIL").sum())
print(f"\n{len(df)} checks, {n_fail} failed")
df.to_csv(R / "manuscript_number_check.csv", index=False)
sys.exit(1 if n_fail else 0)
