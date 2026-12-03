"""Tables, macros and the figure for the fifth round of computing.

    generated/r5_numbers.tex     macros quoted in the article and the SI
    generated/si_floorshare.tex  budgets set as shares of the coancestry floor (experiment 3)
    generated/si_smallstruct.tex small candidate sets by structure (experiment 4)
    generated/si_reduced.tex     bound with integer structure, candidate removal, integer OCS on the
                                 reduced set (experiments 1 and 2)
    results/figures/g16_floor_share_design.png

Usage:
    python scripts/analysis/make_round5.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_frames import frame, THETAS, SMALL_DESIGN, RES  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "ocs_ma_paper" / "generated"
FIGS = ROOT / "results" / "figures"
SHARES = (0.10, 0.20, 0.30, 0.45, 0.60, 0.75)
FS_DESIGN = {"qtlmas2010": [30, 60, 100, 150], "pic_t5": [30, 60, 100, 150],
             "mobps_field_500": [50, 100, 250], "mobps_nucleus_500": [50, 100, 250]}
NAMES = {"qtlmas2010": "QTLMAS2010", "pic_t5": "PIC line", "mobps_field_500": r"\texttt{field\_500}",
         "mobps_nucleus_500": r"\texttt{nucleus\_500}"}
PLAIN = {"qtlmas2010": "QTLMAS2010", "pic_t5": "PIC line", "mobps_field_500": "field_500",
         "mobps_nucleus_500": "nucleus_500"}
STRUCTS = [("prog", "simulated, small program", [f"mobps_smallprog_s{s}" for s in (42, 7, 101, 202, 303)]),
           ("rel", "simulated, closely related", [f"mobps_smallrel_s{s}" for s in (42, 7, 101, 202, 303)]),
           ("pic", "drawn from the PIC line", [f"pic_sub_s{s}" for s in (42, 7, 101, 202, 303)])]



def thou(n):
    """Integer with a LaTeX thin space as thousands separator (3\\,226)."""
    n = int(n)
    return f"{n // 1000}\\,{n % 1000:03d}" if n >= 1000 else str(n)

def pct(a, b):
    return 100.0 * (a - b) / b


# --------------------------------------------------------------------------- experiment 3
def floorshare(macros):
    recs = []
    for ds, ns in FS_DESIGN.items():
        for n in ns:
            tag = f"n{n}fs"
            f = frame(ds, tag, partial=True, own_grid=True)
            if f is None:
                continue
            fl = float(pd.read_csv(RES / f"{ds}_{tag}" / "coancestry_floor.csv").floor_multistart.iloc[0])
            for t, r in f.iterrows():
                share = round(fl / t, 2)
                recs.append({"set": ds, "N": n, "theta": t, "share": share,
                             "pipe": pct(r.relax_gain, r.gain) if np.isfinite(r.gain) else np.nan,
                             "after": pct(r.upper, r.best_gain)})
    c = pd.DataFrame(recs)
    if c.empty:
        return c
    c.to_csv(RES / "floorshare_cells.csv", index=False)
    lines = []
    for ds in FS_DESIGN:
        s = c[c.set == ds]
        first = True
        for n in FS_DESIGN[ds]:
            r = s[s.N == n].set_index("share")
            if r.empty:
                continue
            vals = " & ".join(f"{r.loc[sh, 'after']:.2f}" if sh in r.index else "--" for sh in SHARES)
            lines.append(f"    {NAMES[ds] if first else ''} & {n} & {vals} \\\\")
            first = False
        if not first:
            lines.append("    \\addlinespace")
    (OUT / "si_floorshare.tex").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    macros["FScells"] = str(len(c))
    macros["FSfolders"] = str(c.groupby(["set", "N"]).ngroups)
    macros["FSnoSearch"] = str(int(c["pipe"].isna().sum()))
    w = {0.10: "ten", 0.20: "twenty", 0.30: "thirty", 0.45: "fortyfive", 0.60: "sixty", 0.75: "seventyfive"}
    for sh in SHARES:
        x = c[c.share == sh]
        if x.empty:
            continue
        macros[f"FSafter{w[sh]}Min"] = f"{x.after.min():.2f}"
        macros[f"FSafter{w[sh]}Max"] = f"{x.after.max():.2f}"
        macros[f"FSafter{w[sh]}Med"] = f"{x.after.median():.2f}"
        # spread over N within a set, largest ratio max/min over the sets
        rat = x.groupby("set").after.agg(lambda v: v.max() / max(v.min(), 1e-6) if len(v) > 1 else np.nan)
        macros[f"FSratio{w[sh]}Max"] = f"{rat.max():.1f}"
    # does N matter at a fixed share? Spearman correlation of N with the bound, per set and share
    sp, spo = [], []
    for (ds, sh), x in c.groupby(["set", "share"]):
        if x.N.nunique() >= 3:
            r_ = x[["N", "after"]].corr(method="spearman").iloc[0, 1]
            sp.append(r_)
            if ds != "qtlmas2010":
                spo.append(r_)
    if spo:
        macros["FSspearmanOtherAll"] = str(len(spo))
        macros["FSspearmanOtherPos"] = str(int(np.sum(np.array(spo) > 0)))
        macros["FSspearmanOtherOne"] = str(int(np.sum(np.array(spo) > 0.999)))
    # residual effect of N: bound at the largest N over that at the smallest, per set and share
    rr, rq = [], []
    for (ds, sh), x in c.groupby(["set", "share"]):
        if x.N.nunique() >= 2 and sh >= 0.3 - 1e-9:
            x = x.sort_values("N")
            (rq if ds == "qtlmas2010" else rr).append(x.after.iloc[-1] / x.after.iloc[0])
    if rr:
        macros["FSnRatioMin"] = f"{min(rr):.1f}"
        macros["FSnRatioMax"] = f"{max(rr):.1f}"
    if rq:
        macros["FSnRatioQTLMin"] = f"{min(rq):.1f}"
        macros["FSnRatioQTLMax"] = f"{max(rq):.1f}"
    # how well the share orders the cells within a set, against theta itself
    rs = [x[["after", "share"]].corr(method="spearman").iloc[0, 1] for _, x in c.groupby("set") if x.N.nunique() > 1]
    rt = [x[["after", "theta"]].corr(method="spearman").iloc[0, 1] for _, x in c.groupby("set") if x.N.nunique() > 1]
    if rs:
        macros["FSrhoShareMin"] = f"{min(rs):.2f}"
        macros["FSrhoShareMax"] = f"{max(rs):.2f}"
        macros["FSrhoThetaMin"] = f"{min(np.abs(rt)):.2f}"
        macros["FSrhoThetaMax"] = f"{max(np.abs(rt)):.2f}"
    if sp:
        macros["FSspearmanMed"] = f"{np.nanmedian(sp):.2f}"
        macros["FSspearmanNeg"] = str(int(np.sum(np.array(sp) < 0)))
        macros["FSspearmanAll"] = str(len(sp))
    return c


def fig_g16(c):
    if c.empty:
        return
    fig, axes = plt.subplots(1, 4, figsize=(10.0, 3.3), sharey=True)
    cmap = plt.get_cmap("viridis")
    for ax, ds in zip(axes, FS_DESIGN):
        ns = FS_DESIGN[ds]
        for k, n in enumerate(ns):
            s = c[(c.set == ds) & (c.N == n)].sort_values("share")
            if s.empty:
                continue
            col = cmap(k / max(len(ns) - 1, 1) * 0.85)
            ax.plot(s.share, s.after.clip(lower=1e-3), color=col, marker="o", markersize=4, linewidth=1.4,
                    label=f"N = {n}")
        ax.axhline(0.5, color="0.6", linewidth=0.8, linestyle=":", zorder=1)
        ax.set_yscale("log")
        ax.set_title(PLAIN[ds])
        ax.set_xlabel("coancestry floor / budget $\\theta$")
        ax.set_xticks(list(SHARES))
        ax.set_xticklabels([f"{s:g}" for s in SHARES], fontsize=8)
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("bound left above the local\nsearch's plan (% of gain)")
    fig.tight_layout()
    out = FIGS / "g16_floor_share_design.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    import shutil
    shutil.copy(out, ROOT / "ocs_ma_paper" / "figures" / out.name)
    print(f"saved -> {out}")


# --------------------------------------------------------------------------- experiment 4
def small_struct(macros):
    lines, tot, pooled = [], [], []
    for key, label, sets in STRUCTS:
        cs = []
        for kappa, n, tag in SMALL_DESIGN:
            for ds in sets:
                f = frame(ds, tag, partial=True)
                if f is None:
                    continue
                g = f.gain
                cs.append(pd.DataFrame({
                    "has_plan": g.notna().to_numpy(), "pipe": pct(f.relax_gain, g).to_numpy(),
                    "ls": pct(f.ls_gain, g).to_numpy(), "int_over_ls": pct(f.f3_gain, f.ls_gain).to_numpy(),
                    "after": pct(f.upper, f.best_gain).to_numpy(), "solved": f.solved.to_numpy(),
                    "has_int": f.has_int.to_numpy(), "set": ds, "theta": f.index.to_numpy()}))
        if not cs:
            continue
        a = pd.concat(cs)
        pooled.append(a)
        ai = a[a.has_int]
        sv = ai[ai.solved]
        un = ai[~ai.solved]
        sp = sv[sv.has_plan]
        loss = sp["ls"] + sp.int_over_ls * (1 + sp["ls"] / 100)
        lsopt = int((sv.int_over_ls <= 1e-7).sum())
        lsgap = max(sv.int_over_ls.max(), 0.0) if len(sv) else np.nan
        k = f"SS{key}"
        macros.update({k + "Reps": str(a.set.nunique()), k + "Cells": str(len(a)), k + "Int": str(len(ai)),
                       k + "Solved": str(len(sv)), k + "LsOptimal": str(lsopt), k + "LsGapMax": f"{lsgap:.2f}",
                       k + "LossMed": f"{loss.median():.2f}", k + "LossMax": f"{loss.max():.2f}",
                       k + "OverMed": f"{sv['after'].median():.2f}", k + "OverMax": f"{sv['after'].max():.2f}",
                       k + "Unsolved": str(len(un)),
                       k + "UnsolvedAfterMax": f"{un['after'].max():.2f}" if len(un) else "--"})
        lines.append(f"    {label} & {a.set.nunique()} & {len(a)} & {len(sv)} of {len(ai)} & {lsopt} & {lsgap:.2f} & "
                     f"{loss.median():.2f} & {loss.max():.2f} & {sv['after'].median():.2f} & {sv['after'].max():.2f} & "
                     f"{len(un)} & {(un['after'].max() if len(un) else float('nan')):.2f} \\\\")
        tot.append((len(sv), len(ai), lsgap, lsopt))
    if tot:
        macros.update({"SSallSolved": str(sum(t[0] for t in tot)), "SSallInt": str(sum(t[1] for t in tot)),
                       "SSallLsGapMax": f"{max(t[2] for t in tot):.2f}",
                       "SSallLsOptimal": str(sum(t[3] for t in tot))})
    (OUT / "si_smallstruct.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if pooled:
        small_by_budget(pd.concat(pooled), macros)


def small_by_budget(a, macros):
    """The three structures pooled, one row per budget (lower block of the same SI table), and the
    counts for the three tightest and the three loosest budgets that the article quotes."""
    def stats(x):
        ai = x[x.has_int]
        sv, un = ai[ai.solved], ai[~ai.solved]
        sp = sv[sv.has_plan]
        loss = sp["ls"] + sp.int_over_ls * (1 + sp["ls"] / 100)
        return dict(cells=len(x), nint=len(ai), solved=len(sv), unsolved=len(un),
                    lsopt=int((sv.int_over_ls <= 1e-7).sum()),
                    lsgap=max(sv.int_over_ls.max(), 0.0) if len(sv) else np.nan,
                    loss_med=loss.median(), loss_max=loss.max(),
                    over_med=sv["after"].median(), over_max=sv["after"].max(),
                    un_imp=int((un.int_over_ls > 1e-7).sum()),
                    un_left=un["after"].max() if len(un) else np.nan)

    lines = []
    for t in THETAS:
        s = stats(a[np.isclose(a.theta, t)])
        left = f"{s['un_left']:.2f}" if s["unsolved"] else "--"
        lines.append(f"    $\\theta = {t:g}$ & {a.set.nunique()} & {s['cells']} & {s['solved']} of {s['nint']} & "
                     f"{s['lsopt']} & {s['lsgap']:.2f} & {s['loss_med']:.2f} & {s['loss_max']:.2f} & "
                     f"{s['over_med']:.2f} & {s['over_max']:.2f} & {s['unsolved']} & {left} \\\\")
    (OUT / "si_smallbudget.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for key, part in (("Tight", a[a.theta <= 0.0101]), ("Loose", a[a.theta > 0.0101])):
        s = stats(part)
        k = f"SB{key}"
        macros.update({k + "Int": str(s["nint"]), k + "Solved": str(s["solved"]), k + "Unsolved": str(s["unsolved"]),
                       k + "LsOptimal": str(s["lsopt"]), k + "LsNotOptimal": str(s["solved"] - s["lsopt"]),
                       k + "LsGapMax": f"{s['lsgap']:.2f}", k + "LossMax": f"{s['loss_max']:.2f}",
                       k + "UnsolvedImproved": str(s["un_imp"])})
        if s["unsolved"]:
            macros[k + "UnsolvedLeftMax"] = f"{s['un_left']:.2f}"


# --------------------------------------------------------------------------- experiments 1 and 2
def reduced(macros):
    """Rows: every cell with a bound. 'left' is the smaller of the strengthened bound and the solver's
    bound, above the best plan; where integer OCS was not run it is the strengthened bound."""
    rows, recs = [], []
    for ds, tags in (("pic_t5", ("n30", "n60")), ("qtlmas2010", ("n30", "n60"))):
        for tag in tags:
            p = RES / f"{ds}_{tag}" / "reduced_integer.csv"
            if not p.exists():
                continue
            r = pd.read_csv(p).sort_values("theta")
            first = True
            for _, x in r.iterrows():
                ran = "int_status" in x and not pd.isna(x.get("int_status"))
                x = x.copy()
                x["ran"] = ran
                x["left"] = x.upper_pct_of_best if ran else x.bound_reduced_pct
                x["found"] = x.found_pct if ran else np.nan
                recs.append(x)
                st = x.int_status if ran else "not run"
                nodes = f"{int(x.int_nodes)}" if ran else "--"
                found = f"{x.found_pct:.3f}" if ran else "--"
                rows.append(f"    {NAMES[ds] if first else ''} & {int(x.N) if first else ''} & {x.theta:g} & "
                            f"{thou(x.kept)} & {x.d_final_mean:.3f} & {x.bound_plain_pct:.2f} & {x.bound_reduced_pct:.2f} & "
                            f"{st} & {nodes} & {found} & {x.left:.2f} \\\\")
                first = False
            if not first:
                rows.append("    \\addlinespace")
    (OUT / "si_reduced.tex").write_text("\n".join(rows[:-1]) + "\n" if rows else "", encoding="utf-8")
    if not recs:
        return
    a = pd.DataFrame(recs)
    a.to_csv(RES / "reduced_integer_summary.csv", index=False)
    cut = 100 * (a.bound_plain_pct - a.bound_reduced_pct) / a.bound_plain_pct.where(a.bound_plain_pct > 1e-9)
    ai = a[a.ran.astype(bool)]
    macros.update({"RDcells": str(len(a)), "RDintCells": str(len(ai)),
                   "RDsolved": str(int((ai.int_status == "solved").sum())),
                   "RDimproved": str(int((ai.found_pct > 1e-7).sum())),
                   "RDimprovedMax": f"{max(ai.found_pct.max(), 0.0):.3f}"})
    for ds, key in (("qtlmas2010", "QTL"), ("pic_t5", "PIC")):
        x = a[a.set == ds]
        if not len(x):
            continue
        c = cut[a.set == ds]
        macros.update({f"RD{key}cutMin": f"{c.min():.0f}", f"RD{key}cutMax": f"{c.max():.0f}",
                       f"RD{key}keptMin": thou(x.kept.min()), f"RD{key}keptMax": thou(x.kept.max()),
                       f"RD{key}dMin": f"{x.d_final_mean.min():.3f}", f"RD{key}dMax": f"{x.d_final_mean.max():.3f}",
                       f"RD{key}cands": thou(x.candidates.max())})
        xb = x[x.theta >= 0.015 - 1e-9]
        if len(xb):
            macros.update({f"RD{key}keptBigMin": thou(xb.kept.min()),
                           f"RD{key}keptBigMax": thou(xb.kept.max()),
                           f"RD{key}LeftBigMax": f"{xb.left.max():.2f}"})
            if "int_status" in xb:
                macros[f"RD{key}solvedBig"] = str(int((xb.int_status == "solved").sum()))
                macros[f"RD{key}cellsBig"] = str(len(xb))
        for n, w in ((30, "thirty"), (60, "sixty")):
            y = x[x.N == n]
            if len(y):
                macros[f"RD{key}{w}PlainMax"] = f"{y.bound_plain_pct.max():.2f}"
                macros[f"RD{key}{w}ReducedMax"] = f"{y.bound_reduced_pct.max():.2f}"
                macros[f"RD{key}{w}LeftMax"] = f"{y.left.max():.2f}"
                for t, tw in ((0.005, "A"), (0.0075, "B"), (0.01, "C")):
                    z = y[(y.theta - t).abs() < 1e-9]
                    if len(z):
                        macros[f"RD{key}{w}Left{tw}"] = f"{z.left.iloc[0]:.2f}"
                        macros[f"RD{key}{w}Plain{tw}"] = f"{z.bound_plain_pct.iloc[0]:.2f}"
                big = y[y.theta >= 0.015 - 1e-9]
                if len(big):
                    macros[f"RD{key}{w}LeftBigMax"] = f"{big.left.max():.2f}"


def main():
    macros = {}
    c = floorshare(macros)
    fig_g16(c)
    small_struct(macros)
    reduced(macros)
    # FS* is taken by the round 3 floor macros of generated/numbers.tex
    macros = {("FSR" + k[2:] if k.startswith("FS") else k): v for k, v in macros.items()}
    txt ="% generated by scripts/analysis/make_round5.py\n" + "".join(
        f"\\newcommand{{\\num{k}}}{{{v}}}\n" for k, v in sorted(macros.items()))
    (OUT / "r5_numbers.tex").write_text(txt, encoding="utf-8")
    for k, v in sorted(macros.items()):
        print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
