"""Integer OCS in mating counts, made smaller by bounds before it is solved.

For one candidate set, number of matings N, limits per dam (kappa) and per sire,
and a group-coancestry budget theta, the integer problem is

    max mu'w   s.t.  w = n / (2N),  n integer,  0 <= n <= cap,
                     sum_sires n = sum_dams n = N,   w'Gw <= 2 theta.

1. A bound that keeps the integer structure (rigorous for any w0 and lambda >= 0).
   Write G = (G - dI) + dI, where d is at most the smallest eigenvalue of G on
   V = {v : the sire entries and the dam entries of v each sum to zero}; G - dI is
   then positive semidefinite on V, and every plan lies in the same translate of V.
   Weak duality and the tangent of the concave part at w0 give, for every integer
   plan within the budget,

     mu'w <= lambda (2 theta) + lambda w0'(G-dI)w0
             + sum_i [ g_i n_i / (2N) - lambda d n_i^2 / (2N)^2 ],
     g = mu - 2 lambda (G - dI) w0,

   and the sum is maximized exactly over integer n with the per-sex totals by a
   greedy choice of single matings (the terms are concave in n_i). With d = 0 this
   is the bound of relaxation_ceilings.py restricted to integer n; d > 0 adds the
   fact that n_i^2 >= n_i for integers, which continuous OCS ignores.

2. Fixing. Forcing candidate i to receive at least one mating changes the greedy
   maximum in closed form. If that value is below the gain of a known plan, no
   plan that uses i can beat the known plan, and i is removed. Removing candidates
   raises d (eigenvalues of a principal submatrix interlace), so bound and
   fixing are repeated on the remaining set until nothing changes.

3. The stronger relaxation used for w0 and lambda on the reduced set replaces
   n_i^2 by its piecewise-linear interpolation between integers (convex, below
   n_i^2 at integers, above it in between), so it is a relaxation of the integer
   problem that is tighter than continuous OCS.

4. Integer OCS on the reduced set (gurobipy, MIQCPMethod 0), warm-started from the
   best known plan, with the redundant constraint n'(G-dI)n + d sum q_i <= 8 N^2
   theta, q_i >= (2k+1) n_i - k(k+1), which gives the node relaxations the same
   strengthening.

The final upper bound on the integer optimum over the full set is
max(known gain, bound on the reduced set); the integer solve is reported with its
status, incumbent and the solver's own bound.

Usage:
    python scripts/leakage/reduce_and_solve.py qtlmas2010 --N 30 --tag n30 --thetas 0.005
    python scripts/leakage/reduce_and_solve.py pic_t5 --N 30 --tag n30 --time-limit 600 --threads 8

Saves (resume-safe, one row per theta):
    results/<set>[_<tag>]/reduced_integer.csv
    results/<set>[_<tag>]/reduced_integer_n_<theta>.npz   (best plan, full candidate ids)
"""
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import pandas as pd
import gurobipy as gp
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / _d) for _d in ("lib", "crosspop", "leakage")]
from run_pareto_sweep_dataset import build_data  # noqa: E402

THETAS = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03]
SLACK = 1e-10  # covers rounding in the eigenvalue used for d


def tstr(t):
    return str(t).replace(".", "p")


# --------------------------------------------------------------------------- linear algebra on V
def sex_basis(sex):
    s = (sex == 1).astype(float)
    t = (sex == 0).astype(float)
    return s / np.linalg.norm(s), t / np.linalg.norm(t)


def lambda_min_V(G, sex):
    """Smallest eigenvalue of G on the subspace where both sex sums are zero."""
    sh, th = sex_basis(sex)
    U = np.column_stack([sh, th])
    P = np.eye(len(sex)) - U @ U.T
    H = P @ G @ P
    big = 10.0 * (abs(np.linalg.eigvalsh(G)[-1]) + 1.0)
    ev = np.linalg.eigvalsh(H + big * (U @ U.T))
    return float(ev[0])


def factor_on_V(G, sex, d):
    """L with L L' = P (G - dI) P (negative rounding eigenvalues clipped) and the clipped mass."""
    sh, th = sex_basis(sex)
    U = np.column_stack([sh, th])
    P = np.eye(len(sex)) - U @ U.T
    H = P @ (G - np.diag(d)) @ P
    ev, V = np.linalg.eigh(H)
    keep = ev > 1e-12 * max(1.0, ev[-1])
    neg = float(max(0.0, -ev.min()))
    return V[:, keep] * np.sqrt(ev[keep]), neg


def valid_diagonal(G, sex, betas=(0.15, 0.3, 0.45)):
    """Per-candidate d >= 0 with G - diag(d) positive semidefinite on V.

    Starts from a fraction beta of each candidate's conditional variance given the
    others (1 / (G^-1)_ii on V, the largest d_i that is valid on its own), shifts
    all entries down by the smallest eigenvalue of G - diag(d) on V, and repeats
    after clipping at zero; the beta with the largest sum is kept. Returns d and
    max(0, -smallest eigenvalue of G - diag(d) on V), which the bound adds as slack.
    """
    n = len(sex)
    sh, th = sex_basis(sex)
    U = np.column_stack([sh, th])
    P = np.eye(n) - U @ U.T
    big = 10.0 * (abs(np.linalg.eigvalsh(G)[-1]) + 1.0)

    def lmin(dv):
        return float(np.linalg.eigvalsh(P @ (G - np.diag(dv)) @ P + big * (U @ U.T))[0])

    cvar = 1.0 / np.diag(np.linalg.inv(P @ G @ P + big * (U @ U.T)))
    best, best_sum, best_neg = np.zeros(n), 0.0, max(0.0, -lmin(np.zeros(n)))
    for b in betas:
        dv = b * cvar
        for _ in range(12):
            sh_ = lmin(dv)
            if sh_ >= -1e-12:
                break
            dv = np.maximum(0.0, dv + sh_)
        neg = max(0.0, -lmin(dv))
        if neg <= 1e-9 and dv.sum() > best_sum:
            best, best_sum, best_neg = dv, dv.sum(), neg
    return best, best_neg


def shift_to_sums(w, sex, total):
    w = w.copy()
    for sv in (0, 1):
        m = sex == sv
        w[m] += (total - w[m].sum()) / m.sum()
    return w


# --------------------------------------------------------------------------- the bound and fixing
def greedy_bound(mu, G, sex, cap, N, c, d, w0, lam, slack_eig):
    """Bound on mu'w over integer plans in this candidate set; per-candidate bound with n_i >= 1."""
    w0 = shift_to_sums(w0, sex, 0.5)
    Gd = G - np.diag(d)
    gw = Gd @ w0
    g = mu - 2.0 * lam * gw
    const = lam * c + lam * float(w0 @ gw) + lam * (slack_eig + SLACK) * 4.0
    B = const
    Bi = np.full(len(sex), np.inf)
    for sv in (0, 1):
        idx = np.nonzero(sex == sv)[0]
        k = np.arange(1, int(cap[idx].max()) + 1)
        marg = g[idx, None] / (2 * N) - lam * d[idx, None] * (2 * k[None, :] - 1) / (2 * N) ** 2
        marg = np.where(k[None, :] <= cap[idx, None], marg, -np.inf)
        flat = np.sort(marg.ravel())[::-1]
        top = flat[:N]
        B += float(top.sum())
        mmin = top[-1]
        first = marg[:, 0]
        # a candidate whose first mating is in the greedy set (strictly above the cutoff) keeps B
        Bi[idx] = np.where(first > mmin, np.inf, B + first - mmin)
    # Bi was formed while B was still accumulating; correct it to the full B
    Bi_full = np.where(np.isinf(Bi), np.inf, Bi)
    return B, Bi_full, const


def bound_and_fix(mu, G, sex, cap, N, c, d, w0, lam, slack_eig, g_inc):
    """Tune lambda around the given multiplier, then return the bound and the candidates to keep."""
    def f(x):
        return greedy_bound(mu, G, sex, cap, N, c, d, w0, x, slack_eig)[0]
    lo, hi = max(lam * 0.2, 1e-12), max(lam * 5.0, 1e-9)
    res = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": lam * 1e-6 + 1e-15})
    lam_b = res.x if res.fun < f(lam) else lam
    # the per-sex loop above adds sex 0 before sex 1; recompute Bi against the full B
    B = f(lam_b)
    Bi = per_candidate(mu, G, sex, cap, N, c, d, w0, lam_b, slack_eig, B)
    tol = 1e-9 * abs(g_inc) + 1e-12
    keep = Bi >= g_inc - tol
    return B, lam_b, keep, Bi


def per_candidate(mu, G, sex, cap, N, c, d, w0, lam, slack_eig, B):
    w0 = shift_to_sums(w0, sex, 0.5)
    Gd = G - np.diag(d)
    g = mu - 2.0 * lam * (Gd @ w0)
    Bi = np.full(len(sex), np.inf)
    for sv in (0, 1):
        idx = np.nonzero(sex == sv)[0]
        k = np.arange(1, int(cap[idx].max()) + 1)
        marg = g[idx, None] / (2 * N) - lam * d[idx, None] * (2 * k[None, :] - 1) / (2 * N) ** 2
        marg = np.where(k[None, :] <= cap[idx, None], marg, -np.inf)
        mmin = np.sort(marg.ravel())[::-1][N - 1]
        first = marg[:, 0]
        Bi[idx] = np.where(first > mmin, np.inf, B + first - mmin)
    return Bi


# --------------------------------------------------------------------------- relaxations (gurobipy)
def relax(mu, G, sex, cap, N, c, d, threads):
    """Continuous relaxation; with d > 0 the diagonal part uses the piecewise-linear lift of n^2."""
    n = len(sex)
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.QCPDual = 1
    if threads:
        m.Params.Threads = threads
    ub = cap / (2.0 * N)
    w = m.addMVar(n, lb=0.0, ub=ub)
    for sv in (0, 1):
        m.addConstr(w[np.nonzero(sex == sv)[0]].sum() == 0.5)
    if not np.any(d > 0):
        q = m.addConstr(w @ G @ w <= c)
    else:
        L, _ = factor_on_V(G, sex, d)
        u0 = np.where(sex == 1, 0.5 / (sex == 1).sum(), 0.5 / (sex == 0).sum())
        Gd = G - np.diag(d)
        b = Gd @ u0
        y = m.addMVar(L.shape[1], lb=-gp.GRB.INFINITY)
        m.addConstr(y == L.T @ w)
        p = m.addMVar(n, lb=0.0)
        h = 1.0 / (2 * N)
        for k in range(int(cap.max())):
            act = np.nonzero(cap > k)[0]
            m.addConstr(p[act] >= (2 * k + 1) * h * w[act] - k * (k + 1) * h * h)
        q = m.addConstr(y @ y + 2.0 * b @ w + d @ p <= c + float(u0 @ Gd @ u0))
    m.setObjective(mu @ w, gp.GRB.MAXIMIZE)
    m.optimize()
    if m.Status not in (gp.GRB.OPTIMAL, gp.GRB.SUBOPTIMAL) or m.SolCount == 0:
        return None, None, m.Status
    return w.X.copy(), abs(float(q.QCPi)), m.Status


def integer_solve(mu, G, sex, cap, N, theta, d, n_start, time_limit, threads, log):
    n = len(sex)
    m = gp.Model()
    m.Params.OutputFlag = 0
    m.Params.LogFile = str(log)
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = 1e-4
    m.Params.MIQCPMethod = 0
    if threads:
        m.Params.Threads = threads
    x = m.addMVar(n, lb=0, ub=cap, vtype=gp.GRB.INTEGER)
    for sv in (0, 1):
        m.addConstr(x[np.nonzero(sex == sv)[0]].sum() == N)
    rhs = 8.0 * N * N * theta
    m.addConstr(x @ G @ x <= rhs)
    if np.any(d > 0):
        L, neg = factor_on_V(G, sex, d)
        u0 = np.where(sex == 1, N / (sex == 1).sum(), N / (sex == 0).sum())
        Gd = G - np.diag(d)
        b = Gd @ u0
        y = m.addMVar(L.shape[1], lb=-gp.GRB.INFINITY)
        m.addConstr(y == L.T @ x)
        qv = m.addMVar(n, lb=0.0)
        for k in range(int(cap.max())):
            act = np.nonzero(cap > k)[0]
            m.addConstr(qv[act] >= (2 * k + 1) * x[act] - k * (k + 1))
        # clipped eigenvalues make ||L'x||^2 slightly larger than (Px)'(G-dI)(Px): widen the rhs
        widen = 2.0 * (neg + SLACK) * 2.0 * N * N + 1e-9 * rhs
        m.addConstr(y @ y + 2.0 * b @ x + d @ qv <= rhs + float(u0 @ Gd @ u0) + widen)
    m.setObjective(mu @ x / (2.0 * N), gp.GRB.MAXIMIZE)
    x.Start = n_start
    t0 = time.time()
    m.optimize()
    out = {"int_status": {gp.GRB.OPTIMAL: "solved", gp.GRB.TIME_LIMIT: "limit"}.get(m.Status, str(m.Status)),
           "int_time": time.time() - t0, "int_nodes": m.NodeCount}
    if m.SolCount:
        out.update({"int_gain": float(m.ObjVal), "int_solver_bound": float(m.ObjBound), "int_gap": float(m.MIPGap)})
        out["n"] = np.rint(x.X).astype(int)
    return out


# --------------------------------------------------------------------------- driver
def known_plans(folder, theta, ids):
    """Best plan found so far for this cell (local search, integer OCS runs), as full-length counts."""
    idx = {k: i for i, k in enumerate(ids)}
    best = []
    for stem in ("local_search_n", "f3_marginal_lsstart_n", "f3_marginal_lsstart_long_n", "f3_marginal_nominal_n",
                 "reduced_integer_n"):
        f = folder / f"{stem}_{tstr(theta)}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            n = np.zeros(len(ids), dtype=int)
            for k, v in zip(z["ids"], z["n"]):
                n[idx[str(k)]] = int(v)
            best.append((stem, n))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--kappa", type=int, default=3)
    ap.add_argument("--sire-cap", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--thetas", nargs="*", type=float, default=None)
    ap.add_argument("--time-limit", type=int, default=600)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--no-integer", action="store_true", help="bounds and fixing only")
    args = ap.parse_args()

    folder_name = args.set + (f"_{args.tag}" if args.tag else "")
    folder = ROOT / "results" / folder_name
    out_csv = folder / "reduced_integer.csv"
    rows, done = [], set()
    if out_csv.exists():
        rows = pd.read_csv(out_csv).to_dict("records")
        done = {round(float(r["theta"]), 6) for r in rows if not args.no_integer or True}
    thetas = [t for t in (args.thetas or THETAS) if round(t, 6) not in done]
    if not thetas:
        print("all cells done")
        return

    d_all = build_data(ROOT / "data" / f"{args.set}.npz")
    G_all, sex_all, ids = d_all["G"], d_all["sex"], d_all["str_ids"]
    mu_all = d_all["mu"] - d_all["pop_mean"]
    N, kappa = args.N, args.kappa
    scap = args.sire_cap or N
    cap_all = np.where(sex_all == 0, kappa, scap).astype(int)
    lam_V_all = lambda_min_V(G_all, sex_all)
    print(f"{folder_name}: {len(ids)} candidates, smallest eigenvalue of G on V {lam_V_all:.3g}")

    for theta in thetas:
        c = 2.0 * theta
        t_cell = time.time()
        plans = []
        for stem, n in known_plans(folder, theta, ids):
            w = n / (2.0 * N)
            ok = (abs(n[sex_all == 1].sum() - N) == 0 and abs(n[sex_all == 0].sum() - N) == 0
                  and (n <= cap_all).all() and 0.5 * float(w @ G_all @ w) <= theta * (1 + 1e-9))
            if ok:
                plans.append((float(mu_all @ w), stem, n))
        if not plans:
            print(f"theta {theta}: no known plan within the budget, skipped")
            continue
        g_inc, inc_stem, n_inc = max(plans, key=lambda p: p[0])
        row = {"set": args.set, "folder": folder_name, "N": N, "kappa": kappa, "sire_cap": args.sire_cap,
               "theta": theta, "known_gain": g_inc, "known_from": inc_stem, "candidates": len(ids)}

        S = np.arange(len(ids))
        d_used, history = 0.0, []
        B_final = np.inf
        for rnd in range(args.max_rounds):
            G, sex, mu, cap = G_all[np.ix_(S, S)], sex_all[S], mu_all[S], cap_all[S]
            if rnd == 0:
                d, slack_eig = np.zeros(len(S)), max(0.0, -lam_V_all)
            else:
                d, slack_eig = valid_diagonal(G, sex)
            t0 = time.time()
            w0, lam, st = relax(mu, G, sex, cap, N, c, d, args.threads)
            if w0 is None:
                print(f"  round {rnd}: relaxation status {st}")
                break
            B, lam_b, keep, _ = bound_and_fix(mu, G, sex, cap, N, c, d, w0, lam, slack_eig, g_inc)
            B_final = min(B_final, B)
            history.append((len(S), float(d.mean()), B, int(keep.sum())))
            print(f"  theta {theta} round {rnd}: {len(S)} candidates, mean d {d.mean():.4g}, bound {B:.5f} "
                  f"({100 * (B - g_inc) / g_inc:.2f}% above the known plan), keep {int(keep.sum())} "
                  f"({time.time() - t0:.0f}s)")
            if keep.all() and rnd > 0:
                break
            S = S[keep]
            d_used = d
        # last d on the final set
        G, sex, mu, cap = G_all[np.ix_(S, S)], sex_all[S], mu_all[S], cap_all[S]
        d_fin, _ = valid_diagonal(G, sex)
        row.update({"rounds": len(history), "kept": len(S), "kept_sires": int((sex == 1).sum()),
                    "kept_dams": int((sex == 0).sum()), "d_final_mean": float(d_fin.mean()),
                    "bound_plain": history[0][2], "bound_reduced": B_final,
                    "bound_plain_pct": 100 * (history[0][2] - g_inc) / g_inc,
                    "bound_reduced_pct": 100 * (max(B_final, g_inc) - g_inc) / g_inc,
                    "history": ";".join(f"{a}|{b:.4g}|{c_:.6f}|{e}" for a, b, c_, e in history)})
        if not args.no_integer:
            log = ROOT / "results" / "logs" / "solver" / f"{folder_name}_reduced_{tstr(theta)}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.unlink(missing_ok=True)
            res = integer_solve(mu, G, sex, cap, N, theta, d_fin, n_inc[S], args.time_limit, args.threads, log)
            n_best = n_inc.copy()
            if "n" in res:
                n_full = np.zeros(len(ids), dtype=int)
                n_full[S] = res.pop("n")
                w = n_full / (2.0 * N)
                real = 0.5 * float(w @ G_all @ w)
                gain = float(mu_all @ w)
                feas = (real <= theta * (1 + 1e-9) and (n_full <= cap_all).all()
                        and n_full[sex_all == 1].sum() == N and n_full[sex_all == 0].sum() == N)
                res.update({"int_real": real, "int_feasible": bool(feas), "int_gain_checked": gain})
                if feas and gain > g_inc:
                    n_best = n_full
            row.update(res)
            best_gain = float(mu_all @ (n_best / (2.0 * N)))
            ub = max(best_gain, min(B_final, res.get("int_solver_bound", np.inf)))
            row.update({"best_gain": best_gain, "found_pct": 100 * (best_gain - g_inc) / g_inc,
                        "upper_pct_of_best": 100 * (min(B_final, ub) - best_gain) / best_gain,
                        "solver_gap_pct": 100 * (res.get("int_solver_bound", np.nan) - best_gain) / best_gain})
            np.savez(folder / f"reduced_integer_n_{tstr(theta)}.npz", ids=np.array(ids), n=n_best,
                     theta=theta, N=N, kappa=kappa)
            print(f"  theta {theta}: integer on {len(S)} candidates [{res['int_status']}] "
                  f"{res.get('int_nodes', 0):.0f} nodes, found {row['found_pct']:+.3f}%, "
                  f"solver gap {row['solver_gap_pct']:.3f}%, bound left {row['upper_pct_of_best']:.2f}%")
        row["cell_time"] = time.time() - t_cell
        rows = [r for r in rows if round(float(r["theta"]), 6) != round(theta, 6)] + [row]
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"saved -> {out_csv}")


if __name__ == "__main__":
    main()
