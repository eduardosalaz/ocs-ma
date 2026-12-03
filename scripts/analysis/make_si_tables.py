"""Tables of the Supporting Information, in genetic standard deviations.

Reads stored result files (through paper_frames.frame) and writes LaTeX table
rows that ocs_ma_paper/supporting_information.tex inputs:

    generated/si_stated3.tex       per-budget comparison, at most three matings per dam
    generated/si_stated1.tex       the same with one mating per dam
    generated/si_nsweep.tex        number of matings varied within each candidate set
    generated/si_replicates_n.tex  replicate MoBPS populations at N = 50, 100, 500
    generated/si_unbounded.tex     the unbounded control per budget
    generated/si_f2.tex            the mate-relationship model over its grid of bounds
    generated/si_capsire.tex       the mate-relationship model with a limit per sire (QTLMAS2010)
    generated/si_replicates.tex    replicate MoBPS populations: mate-relationship floor and concentration
    generated/si_numbers.tex       macros for numbers quoted in the text (also used by the article)

No solver is called. A block whose result files are missing is skipped with a
note on the console.

Usage:
    python scripts/analysis/make_si_tables.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_frames import (frame, summary, THETAS, SD, RES, sd_of, K1SWEEP, k1_tag, SMALL_SETS, SMALL_DESIGN)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ocs_ma_paper" / "generated"
LABEL = {"qtlmas2010": "QTLMAS2010", "mobps_field_500": r"\texttt{field\_500}",
         "mobps_nucleus_500": r"\texttt{nucleus\_500}", "pic_t5": "PIC line"}
NMAT = {"qtlmas2010": 150, "mobps_field_500": 500, "mobps_nucleus_500": 500, "pic_t5": 150}
NSWEEP = {"qtlmas2010": [30, 60, 100, 150, 300, 600], "pic_t5": [30, 60, 100, 150, 300, 600],
          "mobps_field_500": [50, 100, 150, 250, 500, 1000], "mobps_nucleus_500": [50, 100, 150, 250, 500, 1000]}
SETS = ["qtlmas2010", "mobps_field_500", "mobps_nucleus_500", "pic_t5"]
WORD = {30: "thirty", 50: "fifty", 60: "sixty", 100: "hundred", 150: "onefifty", 250: "twofifty",
        300: "threehundred", 500: "fivehundred", 600: "sixhundred", 1000: "thousand"}
KEY = {"qtlmas2010": "QTL", "mobps_field_500": "FLD", "mobps_nucleus_500": "NUC", "pic_t5": "PIC"}


def th(t):
    return f"{t:g}"


def ntag(ds, n):
    return "" if n == NMAT[ds] else f"n{n}"


def stated_rows(blocks):
    out = []
    for ds, tag, head in blocks:
        f = frame(ds, tag)
        if f is None:
            print(f"  per-budget block {ds} {tag}: incomplete, skipped")
            continue
        sd = SD[ds]
        out.append(f"    \\multicolumn{{10}}{{l}}{{\\textit{{{head}}}}} \\\\")
        for t, r in f.iterrows():
            mark = r"$^{\dagger}$" if r.solver_beaten else ""
            sb = f"{1e3 * (r.f3_bound_gain - r.gain) / sd:.2f}{mark}" if np.isfinite(r.f3_bound_gain) else "--"
            out.append(
                f"    {th(t)} & ${sgn(100 * (r.capped_real / t - 1), '+.2f')}$ & {r.real:.5f} & {r.gain / sd:.4f} & "
                f"{1e3 * r.cost / sd:.2f} & {1e3 * (r.ls_gain - r.gain) / sd:.2f} & "
                f"{1e3 * (r.f3_gain - r.gain) / sd:.2f} & {1e3 * r.matched / sd:.2f} & "
                f"{1e3 * (r.relax_gain - r.gain) / sd:.2f} & {sb} \\\\")
        out.append("    \\addlinespace")
    return out[:-1] if out else out


def sgn(x, spec):
    """Format x with spec; a value that rounds to zero is printed as an unsigned zero."""
    s = format(x, spec)
    return s.lstrip("+-") if float(s) == 0 else s


def floorfmt(x):
    """Coancestry floor: 0 at or below zero, '<0.0001' when positive but below the printed precision."""
    if x <= 0:
        return "0"
    return "$<$0.0001" if round(x, 4) == 0 else f"{x:.4f}"


def rng(lo, hi, fmt="{:.0f}"):
    lo_s, hi_s = fmt.format(lo), fmt.format(hi)
    return lo_s if lo_s == hi_s else f"{lo_s}--{hi_s}"


def nsweep_rows(macros):
    out = []
    for ds in SETS:
        first = True
        for n in NSWEEP[ds]:
            f = frame(ds, ntag(ds, n))
            if f is None:
                print(f"  N sweep {ds} N={n}: missing, skipped")
                continue
            sd = SD[ds]
            g = f.gain
            q = summary(f)
            has_int = bool(f.has_int.all())
            name = LABEL[ds] if first else ""
            first = False
            bstr = f"{q['found']:.2f}" if has_int else "--"
            out.append(
                f"    {name} & {n} & {q['plans']} & {g.min() / sd:.2f}--{g.max() / sd:.2f} & "
                f"${sgn(q['excess_min'], '+.1f')}$ to ${sgn(q['excess_max'], '+.1f')}$ & {q['matched']:.2f} & "
                f"{q['pipe']:.2f} & {q['repaired']:.2f} & {q['ls']:.2f} & {bstr} & "
                f"{q['after']:.2f} & {floorfmt(q['floor'])} \\\\")
            k, w = KEY[ds], WORD[n]
            macros[f"NS{k}{w}Pct"] = f"{q['pipe']:.2f}"
            macros[f"NS{k}{w}RepPct"] = f"{q['repaired']:.2f}"
            macros[f"NS{k}{w}MatchedPct"] = f"{q['matched']:.2f}"
            macros[f"NS{k}{w}ExcessPct"] = f"{q['excess_max']:.0f}"
            macros[f"NS{k}{w}LsPct"] = f"{q['ls']:.2f}"
            macros[f"NS{k}{w}AfterPct"] = f"{q['after']:.2f}"
            macros[f"NS{k}{w}AfterLsPct"] = f"{q['after_ls']:.2f}"   # bound above the local search's own plan
            macros[f"NS{k}{w}Floor"] = f"{q['floor']:.4f}"
            if has_int:
                macros[f"NS{k}{w}FoundPct"] = f"{q['found']:.2f}"
        out.append("    \\addlinespace")
    return out[:-1] if out else out


def k1_rows(macros):
    """N sweep with one mating per dam, without and with at most N/10 matings per sire."""
    out, recs = [], []
    for ds in SETS:
        first = True
        for n in K1SWEEP[ds]:
            for lim in (False, True):
                f = frame(ds, k1_tag(ds, n, lim), partial=True)
                if f is None:
                    print(f"  one mating per dam {ds} N={n} sire limit={lim}: missing, skipped")
                    continue
                q = summary(f)
                recs.append({"set": ds, "N": n, "lim": lim, "cells": len(f), **q})
                name = LABEL[ds] if first else ""
                first = False
                out.append(
                    f"    {name} & {n} & {str(n // 10) if lim else 'none'} & {len(f)} & {q['plans']} & "
                    f"{q['pipe']:.2f} & {q['repaired']:.2f} & {q['ls']:.2f} & {q['after_ls']:.2f} & "
                    f"{rng(q['sires_min'], q['sires_max'])} & {rng(q['dams_min'], q['dams_max'])} & {floorfmt(q['floor'])} \\\\")
        out.append("    \\addlinespace")
    if recs:
        r = pd.DataFrame(recs)
        for lim, key in ((False, "KoneFree"), (True, "KoneLim")):
            for lo, hi, w in ((0, 60, "Small"), (61, 100, "Mid"), (101, 10000, "Big")):
                x = r[(r.lim == lim) & (r.N >= lo) & (r.N <= hi)]
                if len(x):
                    macros[f"{key}{w}PipeMax"] = f"{x['pipe'].max():.2f}"
                    macros[f"{key}{w}RepMax"] = f"{x['repaired'].max():.2f}"
                    macros[f"{key}{w}AfterMax"] = f"{x['after_ls'].max():.2f}"
                    macros[f"{key}{w}LsMax"] = f"{x['ls'].max():.2f}"
        both = r[~r.lim].merge(r[r.lim], on=["set", "N"], suffixes=("", "_lim"))
        if len(both):
            macros["KoneLimDiffMax"] = f"{max(abs(both[c] - both[c + '_lim']).max() for c in ('pipe', 'repaired', 'after_ls')):.2f}"
            macros["KonePairs"] = str(len(both))
        macros["KoneSiresMin"] = str(int(r[~r.lim].sires_min.min()))
        macros["KoneSiresMax"] = str(int(r[~r.lim].sires_max.max()))
        macros["KoneFolders"] = str(len(r))
        macros["KoneNoPlan"] = str(int((r.cells - r.plans).sum()))
        macros["KoneInfeasible"] = str(int((6 - r.cells).sum()))
        r.to_csv(RES / "k1_sweep_summary.csv", index=False)
    return out[:-1] if out else out


def small_rows(macros):
    """Small candidate sets (25 sires, 75 dams, five replicates): one row per dam setting and N,
    over the replicates and budgets with a plan within the budget."""
    out, allc = [], []
    for kappa, n, tag in SMALL_DESIGN:
        cs = []
        for ds in SMALL_SETS:
            f = frame(ds, tag, partial=True)
            if f is None:
                continue
            g = f.gain
            th_ = f.index.to_numpy()
            c = pd.DataFrame({"kappa": kappa, "N": n, "set": ds, "theta": th_,
                              "has_plan": g.notna().to_numpy(),
                              "pipe": (100 * (f.relax_gain - g) / g).to_numpy(),
                              "repaired": (100 * (f.relax_gain - f.repaired_gain) / f.repaired_gain).to_numpy(),
                              "ls": (100 * (f.ls_gain - g) / g).to_numpy(),
                              "int_over_ls": (100 * (f.f3_gain - f.ls_gain) / f.ls_gain).to_numpy(),
                              "after": (100 * (f.upper - f.best_gain) / f.best_gain).to_numpy(),
                              "share": np.maximum(f.floor_set.to_numpy(), 0.0) / th_,
                              "solved": f.solved.to_numpy(), "has_int": f.has_int.to_numpy(),
                              "nodes": f.nodes.to_numpy(), "gap": f.gap.to_numpy()})
            cs.append(c)
        if not cs:
            print(f"  small sets, {kappa} per dam, N={n}: missing, skipped")
            continue
        c = pd.concat(cs)
        allc.append(c)
        ci = c[c.has_int]
        imp = int((ci.int_over_ls > 1e-7).sum())
        impmax = max(ci.int_over_ls.max(), 0.0) if len(ci) else float("nan")
        out.append(
            f"    {kappa} & {n} & {len(c)} & {int(c.has_plan.sum())} & "
            f"{c['pipe'].median():.2f} & {c['pipe'].max():.2f} & {c['repaired'].median():.2f} & {c['repaired'].max():.2f} & "
            f"{c['ls'].median():.2f} & {c['ls'].max():.2f} & {int(ci.solved.sum())} of {len(ci)} & "
            f"{imp} & {impmax:.2f} & "
            f"{c['after'].median():.2f} & {c['after'].max():.2f} \\\\")
        w = {25: "twentyfive", 50: "fifty", 75: "seventyfive", 100: "hundred"}[n]
        key = f"SM{'three' if kappa == 3 else 'one'}{w}"
        macros[key + "Cells"] = str(len(c))
        macros[key + "PipeMed"] = f"{c['pipe'].median():.2f}"
        macros[key + "PipeMax"] = f"{c['pipe'].max():.2f}"
        macros[key + "RepMax"] = f"{c['repaired'].max():.2f}"
        macros[key + "LsMax"] = f"{c['ls'].max():.2f}"
        macros[key + "AfterMed"] = f"{c['after'].median():.2f}"
        macros[key + "AfterMax"] = f"{c['after'].max():.2f}"
        macros[key + "Solved"] = str(int(ci.solved.sum()))
        macros[key + "Int"] = str(len(ci))
    if allc:
        a = pd.concat(allc)
        ai = a[a.has_int]
        macros["SMreps"] = str(a.set.nunique())
        macros["SMcells"] = str(len(a))
        macros["SMpossible"] = str(a.set.nunique() * len(SMALL_DESIGN) * len(THETAS))
        macros["SMnoPlan"] = str(int((~a.has_plan).sum()))
        macros["SMsolved"] = str(int(ai.solved.sum()))
        macros["SMint"] = str(len(ai))
        macros["SMintImproved"] = str(int((ai.int_over_ls > 1e-7).sum()))
        if len(ai):
            macros["SMintImprovedMax"] = f"{max(ai.int_over_ls.max(), 0.0):.2f}"
        sv = ai[ai.solved]
        if len(sv):
            macros["SMsolvedAfterMax"] = f"{sv['after'].max():.2f}"
            macros["SMsolvedAfterMed"] = f"{sv['after'].median():.2f}"
            sp = sv[sv.has_plan]
            true_loss = sp["ls"] + sp.int_over_ls * (1 + sp["ls"] / 100)   # optimum over the budget-search plan, %
            macros["SMsolvedPipeLossMed"] = f"{true_loss.median():.2f}"
            macros["SMsolvedPipeLossMax"] = f"{true_loss.max():.2f}"
            macros["SMsolvedPipeBoundMax"] = f"{sp['pipe'].max():.2f}"
            macros["SMsolvedPipeBoundMed"] = f"{sp['pipe'].median():.2f}"
            macros["SMsolvedLsNotOptimal"] = str(int((sv.int_over_ls > 1e-7).sum()))
            un = ai[~ai.solved]
            if len(un):
                macros["SMunsolvedAfterMax"] = f"{un['after'].max():.2f}"
                macros["SMunsolvedAfterMed"] = f"{un['after'].median():.2f}"
                macros["SMunsolved"] = str(len(un))
                macros["SMunsolvedImproved"] = str(int((un.int_over_ls > 1e-7).sum()))
                macros["SMunsolvedImprovedMax"] = f"{max(un.int_over_ls.max(), 0.0):.2f}"
                macros["SMunsolvedTight"] = str(int((un.theta <= 0.0101).sum()))
            macros["SMsolvedLsGapMax"] = f"{max(sv.int_over_ls.max(), 0.0):.2f}"
            macros["SMsolvedLsOptimal"] = str(int((sv.int_over_ls <= 1e-7).sum()))
        macros["SMpipeMax"] = f"{a['pipe'].max():.2f}"
        macros["SMafterMax"] = f"{a['after'].max():.2f}"
        a.to_csv(RES / "smallprog_cells.csv", index=False)
    return out


def intsolve_rows(macros):
    """Every integer OCS solve started from the local-search plan: status, nodes, final gap,
    and whether it improved on that plan."""
    groups = [("at most 3", [(ds, n, ntag(ds, n)) for ds in SETS for n in NSWEEP[ds]]),
              ("at most 1", [("qtlmas2010", 150, "cap1"), ("mobps_field_500", 500, "cap1"),
                             ("mobps_nucleus_500", 500, "cap1")])]
    out, tot = [], []
    for setting, jobs in groups:
        for ds, n, tag in jobs:
            f = frame(ds, tag)
            if f is None or not f.ls_started.all():
                continue
            imp = 100 * (f.f3_gain - f.ls_gain) / f.ls_gain
            tot.append(pd.DataFrame({"set": ds, "N": n, "setting": setting, "solved": f.solved, "nodes": f.nodes,
                                     "gap": f.gap, "imp": imp}))
            nodes = rng(f.nodes.min(), f.nodes.max(), "{:,.0f}").replace(",", "\\,")
            out.append(f"    {LABEL[ds]} & {setting} & {n} & {int(f.solved.sum())} & {nodes} & "
                       f"{100 * f.gap.max():.3f} & {int((imp > 1e-7).sum())} & {max(imp.max(), 0.0):.3f} \\\\")
        out.append("    \\addlinespace")
    if tot:
        t = pd.concat(tot)
        macros["INTsolves"] = str(len(t))
        macros["INTsolved"] = str(int(t.solved.sum()))
        macros["INTimproved"] = str(int((t.imp > 1e-7).sum()))
        macros["INTimprovedMax"] = f"{t.imp.max():.2f}"
        macros["INTworse"] = str(int((t.imp < -1e-7).sum()))
        big = t[((t.set.isin(["qtlmas2010", "pic_t5"])) & (t.N == 150)) | (t.N == 500)]
        if len(big):
            macros["INTbigSolves"] = str(len(big))
            macros["INTbigSolved"] = str(int(big.solved.sum()))
            macros["INTbigImproved"] = str(int((big.imp > 1e-7).sum()))
            macros["INTbigImprovedMax"] = f"{max(big.imp.max(), 0.0):.3f}"
        sm = t[t.N <= 100]
        macros["INTsmallSolves"] = str(len(sm))
        macros["INTsmallSolved"] = str(int(sm.solved.sum()))
        macros["INTsmallImproved"] = str(int((sm.imp > 1e-7).sum()))
        qs = sm[sm.set == "qtlmas2010"]
        if len(qs):
            macros["INTqtlSmallSolves"] = str(len(qs))
            macros["INTqtlSmallNodesMax"] = f"{qs.nodes.max():.0f}"
        t.to_csv(RES / "integer_solves_summary.csv", index=False)
    return out[:-1] if out else out


def replicates_n_rows(macros):
    out, afters = [], []
    for base in ("mobps_field_500", "mobps_nucleus_500"):
        for suffix, seed in (("", "42"), ("_s7", "7"), ("_s101", "101"), ("_s202", "202")):
            for n in (50, 100, 500):
                ds = base + suffix
                tag = ntag(base, n) if suffix == "" else f"n{n}"
                f = frame(ds, tag)
                if f is None:
                    print(f"  replicate {ds} N={n}: missing, skipped")
                    continue
                g = f.gain
                bp = (100 * (f.relax_gain - g) / g).max()
                lp = (100 * (f.ls_gain - g) / g).max()
                ap = (100 * (f.upper - f.best_gain) / f.best_gain).max()
                afters.append((n, ap, bp, lp))
                out.append(f"    {LABEL[base]} & {seed} & {n} & {bp:.2f} & {lp:.2f} & {ap:.2f} \\\\")
        out.append("    \\addlinespace")
    if afters:
        a = pd.DataFrame(afters, columns=["N", "after", "pipe", "ls"])
        for n in (50, 100, 500):
            s = a[a.N == n]
            if len(s):
                macros[f"Rep{WORD[n]}PipeMin"] = f"{s["pipe"].min():.2f}"
                macros[f"Rep{WORD[n]}PipeMax"] = f"{s["pipe"].max():.2f}"
                macros[f"Rep{WORD[n]}AfterMax"] = f"{s.after.max():.2f}"
                macros[f"Rep{WORD[n]}LsMin"] = f"{s.ls.min():.2f}"
                macros[f"Rep{WORD[n]}LsMax"] = f"{s.ls.max():.2f}"
    return out[:-1] if out else out


def unbounded_rows():
    out = []
    au = pd.read_csv(RES / "f1_leakage_audit.csv")
    for ds in SETS:
        need = int(np.ceil(NMAT[ds] / 3))
        out.append(f"    \\multicolumn{{7}}{{l}}{{\\textit{{{LABEL[ds]} ($N = {NMAT[ds]}$; a plan within the limit "
                   f"needs at least {need} dams)}}}} \\\\")
        if ds == "pic_t5":
            p = pd.read_csv(RES / "pic_t5" / "pic_audit_summary.csv").set_index("theta")
            for t in THETAS:
                r = p.loc[t]
                out.append(f"    {th(t)} & {int(r.dams_used)} & {int(r.max_dam_use)} & {int(r.dams_over_cap)} & "
                           f"{int(r.excess_matings)} & ${r.drift_pct:+.2f}$ & "
                           f"{100 * (r.f1_clean_gain / r.f1_capped_gain - 1):.1f} \\\\")
        else:
            a = au[au.dataset == ds].set_index("theta")
            c = pd.read_csv(RES / ds / "f1_capped_sweep.csv").set_index("theta")
            for t in THETAS:
                r = a.loc[t]
                out.append(f"    {th(t)} & {int(r.dams_used)} & {int(r.max_dam_use)} & {int(r.dams_over_cap)} & "
                           f"{int(r.excess_matings_over_cap)} & ${r.overshoot_rel_pct:+.2f}$ & "
                           f"{100 * (r.gain_from_marginals / c.loc[t, 'genetic_gain'] - 1):.1f} \\\\")
        out.append("    \\addlinespace")
    return out[:-1]


def f2_rows():
    out = []
    f2 = pd.read_csv(RES / "f2_exact_structure.csv")
    fl = pd.read_csv(RES / "f2_feasibility_floor.csv").set_index("dataset")
    for ds in SETS:
        out.append(f"    \\multicolumn{{6}}{{l}}{{\\textit{{{LABEL[ds]} (smallest attainable mean relationship of "
                   f"mates ${fl.loc[ds, 'floor_abar']:.3f}$)}}}} \\\\")
        for _, r in f2[f2.dataset == ds].sort_values("c_bar_o").iterrows():
            b = f"${r.c_bar_o:.2f}$" if r.c_bar_o < 0 else "$0$"
            if r.status != "solved":
                out.append(f"    {b} & \\multicolumn{{5}}{{c}}{{infeasible}} \\\\")
                continue
            out.append(f"    {b} & {r.genetic_gain / SD[ds]:.3f} & ${sgn(r.avg_pair_a, '.3f')}$ & {int(r.sires_used)} & "
                       f"{r.max_share_pct:.0f}\\% & {r.real_parental:.3f} \\\\")
        out.append("    \\addlinespace")
    return out[:-1]


def capsire_rows():
    sd = SD["qtlmas2010"]
    c = pd.read_csv(RES / "qtlmas2010" / "f1_capped_sweep.csv").set_index("theta").loc[0.01]
    cs = pd.read_csv(RES / "f2_capsire_sweep.csv").sort_values("Cap_s")
    out = [f"    Capped pipeline, $\\theta = 0.01$ & none & {c.genetic_gain / sd:.3f} & {int(c.sires_used)} & "
           f"{c.real_parental:.3f} & \\\\"]
    for _, r in cs.iterrows():
        lim = "none" if r.Cap_s >= 150 else f"{int(r.Cap_s)}"
        out.append(f"    Mate-relationship model & {lim} & {r.genetic_gain / sd:.3f} & {int(r.sires_used)} & "
                   f"{r.real_parental:.3f} & ${100 * (r.genetic_gain / c.genetic_gain - 1):+.1f}\\%$ \\\\")
    return out


def replicate_rows():
    f2 = pd.read_csv(RES / "f2_exact_structure.csv")
    fl = pd.read_csv(RES / "f2_feasibility_floor.csv").set_index("dataset")
    out = []
    for base in ("mobps_field_500", "mobps_nucleus_500"):
        for suffix, seed in (("", "42"), ("_s7", "7"), ("_s101", "101"), ("_s202", "202")):
            ds = base + suffix
            g = f2[f2.dataset == ds]
            feas = g[g.status == "solved"]
            z = feas[np.isclose(feas.c_bar_o, 0.0)].iloc[0]
            out.append(f"    {LABEL[base]} & {seed} & ${fl.loc[ds, 'floor_abar']:.3f}$ & ${feas.c_bar_o.min():.2f}$ & "
                       f"{int(z.sires_used)} & {z.max_share_pct:.0f}\\% \\\\")
        out.append("    \\addlinespace")
    return out[:-1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    macros = {}
    files = {
        "si_stated3": stated_rows([(ds, "", f"{LABEL[ds]} ($N = {NMAT[ds]}$)") for ds in SETS]),
        "si_stated1": stated_rows([("qtlmas2010", "cap1", "QTLMAS2010 ($N = 150$, at most one mating per dam)"),
                                   ("mobps_field_500", "cap1", r"\texttt{field\_500} ($N = 500$, every dam mated once)"),
                                   ("mobps_nucleus_500", "cap1", r"\texttt{nucleus\_500} ($N = 500$, every dam mated once)")]),
        "si_nsweep": nsweep_rows(macros),
        "si_k1sweep": k1_rows(macros),
        "si_smallsets": small_rows(macros),
        "si_intsolves": intsolve_rows(macros),
        "si_replicates_n": replicates_n_rows(macros),
        "si_unbounded": unbounded_rows(),
        "si_f2": f2_rows(),
        "si_capsire": capsire_rows(),
        "si_replicates": replicate_rows(),
    }
    # budget search: unused budget over the 42 plans of the article settings; stage-1 cut at small N
    slack = []
    for ds, tag in [(d, "") for d in SETS] + [(d, "cap1") for d in SETS[:3]]:
        f = frame(ds, tag)
        if f is not None:
            slack += list((100 * (1 - f.real / f.index.to_numpy())).dropna())
    if slack:
        macros["SearchPlans"] = str(len(slack))
        macros["SearchSlackMin"] = f"{max(min(slack), 0.0):.2f}"
        macros["SearchSlackMax"] = f"{max(slack):.1f}"
    p = RES / "qtlmas2010_n30" / "f1_thetasafe_sweep.csv"
    if p.exists():
        t = pd.read_csv(p).set_index("theta")
        macros["SearchCutQTLthirty"] = f"{t.loc[0.005, 'theta_stage1'] / 0.005:.2f}"
    # Lagrangian bound minus solver objective, over every relaxation file
    gaps = []
    for rc in RES.glob("*/relaxation_ceilings.csv"):
        r = pd.read_csv(rc)
        if "bound_minus_primal" in r:
            gaps += list(r.loc[r.bound_kind == "lagrangian", "bound_minus_primal"].dropna())
    if gaps:
        mant, expo = f"{max(gaps):.6e}".split("e")
        mant = np.ceil(float(mant) * 10) / 10          # two significant digits, rounded up
        macros["LagrGapMax"] = f"{mant:.1f}\\times10^{{{int(expo)}}}"
        macros["LagrGapMax"] = "$" + macros["LagrGapMax"] + "$ trait units"
    # comparison at the realized coancestry of the capped plan
    q3, m3 = frame("qtlmas2010"), [frame(d) for d in ("mobps_field_500", "mobps_nucleus_500")]
    if q3 is not None and all(f is not None for f in m3):
        macros["MatchedQTLSD"] = f"{q3.matched.max() / SD['qtlmas2010']:.3f}"
        macros["MatchedMOBSD"] = f"{max(f.matched.max() / SD[d] for f, d in zip(m3, ('mobps_field_500', 'mobps_nucleus_500'))):.4f}"
    # mating design at fixed counts (QTLMAS2010, integer OCS counts)
    mp = RES / "qtlmas2010" / "f3_marginal_nominal_mating.csv"
    if mp.exists():
        m = pd.read_csv(mp).set_index("theta")
        if "avg_pair_a_max" in m:
            macros["DesignMin"] = f"{m.loc[0.01, 'avg_pair_a']:.3f}"
            macros["DesignMax"] = f"{m.loc[0.01, 'avg_pair_a_max']:+.3f}"
            w = m.avg_pair_a_max - m.avg_pair_a
            macros["DesignWidthMin"] = f"{w.min():.2f}"
            macros["DesignWidthMax"] = f"{w.max():.2f}"
    for name, rows in files.items():
        (OUT / f"{name}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"{name}: {len(rows)} lines")
    (OUT / "si_numbers.tex").write_text(
        "% generated by scripts/analysis/make_si_tables.py; do not edit\n"
        + "".join(f"\\newcommand{{\\num{k}}}{{{v}}}\n" for k, v in sorted(macros.items())), encoding="utf-8")
    for k, v in sorted(macros.items()):
        print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
