"""Local search on integer mating counts: a rounding step for sequential OCS.

After stage 1 (continuous OCS) and rounding, the mating counts n_k can be
improved by moving single matings between animals of the same sex while the
plan stays within the coancestry budget and the limits per animal:

  repair      if the rounded plan is over the budget, repeatedly make the
              one-mating move that lowers n'Gn and loses the least gain per
              unit of coancestry removed, until n'Gn <= 8 N^2 theta;
  improve     repeatedly make the feasible one-mating move with the largest
              gain; when none exists, try compound moves (an improving move
              that breaks the budget followed by the best move that restores
              it); stop when neither improves the gain.

Group coancestry is 0.5 w'Gw with w = n / (2N), so the budget in counts is
n'Gn <= 8 N^2 theta. Each move changes n'Gn by an O(n) update. The procedure
was proposed by a reviewer of this study; it uses no solver.

Driver: for every budget of a results folder, the plan of the bounded
pipeline (stage 1 at theta, threshold, cap-respecting rounding) is rebuilt,
repaired and improved, the budget-respecting plan is improved, and the better
of the two is kept. The smallest group coancestry the local search can reach
at that number of matings (a heuristic floor) is recorded as well.

Usage:
    python scripts/leakage/local_search_counts.py data/qtlmas2010.npz --N 150
    python scripts/leakage/local_search_counts.py data/pic_t5.npz --N 30 --tag n30
    python scripts/leakage/local_search_counts.py data/mobps_field_500.npz --N 500 --kappa 1 --tag cap1

Resume-safe: one CSV row per budget; finished budgets are skipped.

Saves:
    results/<folder>/local_search.csv
    results/<folder>/local_search_n_<theta>.npz     (ids, n, theta, N, kappa)
"""
from pathlib import Path
import argparse
import time
import numpy as np
import pandas as pd

import sys as _sys
_sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "scripts" / _d) for _d in ("lib", "crosspop", "leakage")]
from ocs_utils import threshold_and_renormalize, round_to_target, round_to_target_capped, solver_log_path

ROOT = Path(__file__).resolve().parents[2]
import os as _os
THETAS = ([float(_x) for _x in _os.environ["OCS_THETAS"].split(",")] if _os.environ.get("OCS_THETAS")
          else [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03])  # OCS_THETAS overrides the grid (floor-share design, round 5)
RHO = 1e-4


def _moves(n, s, q, G, dg, mu, sex, caps, sexval):
    """All one-mating moves a -> b within one sex: sources, destinations, gain change, new n'Gn."""
    pos = np.where(sex == sexval)[0]
    src = pos[n[pos] > 0]
    dst = pos[n[pos] < caps[pos]]
    dgain = 0.5 * (mu[dst][None, :] - mu[src][:, None])
    qn = q + 2 * (s[dst][None, :] - s[src][:, None]) + dg[dst][None, :] + dg[src][:, None] - 2 * G[np.ix_(src, dst)]
    dgain = np.where(src[:, None] == dst[None, :], -np.inf, dgain)
    return src, dst, dgain, qn


def repair(n, G, mu, sex, kappa, N, theta, max_moves=500, scap=None):
    """Greedy one-mating moves until n'Gn <= 8 N^2 theta. Returns (n, moves) or (None, moves)."""
    n = n.copy()
    caps = np.where(sex == 0, kappa, scap or N)
    dg = np.diag(G).copy()
    B = 8.0 * N * N * theta
    s = G @ n
    q = float(n @ s)
    k = 0
    while q > B:
        if k >= max_moves:
            return None, k
        k += 1
        best = None
        for sv in (1, 0):
            src, dst, dgain, qn = _moves(n, s, q, G, dg, mu, sex, caps, sv)
            red = q - qn
            score = np.where(red > 0, np.where(qn <= B, 1e9 + dgain, dgain / np.maximum(red, 1e-300)), -np.inf)
            if not np.isfinite(score).any():
                continue
            i, j = np.unravel_index(np.argmax(score), score.shape)
            if best is None or score[i, j] > best[0]:
                best = (score[i, j], src[i], dst[j])
        if best is None:
            return None, k
        a, b = best[1], best[2]
        n[a] -= 1
        n[b] += 1
        s += G[:, b] - G[:, a]
        q = float(n @ s)
    return n, k


def improve(n, G, mu, sex, kappa, N, theta, max_iter=20000, K=60, scap=None):
    """Best-improvement local search with compound repair moves. n must be feasible."""
    n = n.copy()
    caps = np.where(sex == 0, kappa, scap or N)
    dg = np.diag(G).copy()
    B = 8.0 * N * N * theta * (1 - 1e-12)
    s = G @ n
    q = float(n @ s)
    it = 0
    while it < max_iter:
        it += 1
        best = None
        for sv in (1, 0):
            src, dst, dgain, qn = _moves(n, s, q, G, dg, mu, sex, caps, sv)
            feas = (qn <= B) & (dgain > 1e-12)
            if feas.any():
                i, j = np.unravel_index(np.argmax(np.where(feas, dgain, -np.inf)), dgain.shape)
                if best is None or dgain[i, j] > best[0]:
                    best = (dgain[i, j], [(src[i], dst[j])])
        if best is None:
            cands = []
            for sv in (1, 0):
                src, dst, dgain, qn = _moves(n, s, q, G, dg, mu, sex, caps, sv)
                m = dgain > 1e-12
                if m.any():
                    for k in np.argsort(-np.where(m, dgain, -np.inf), axis=None)[:K]:
                        i, j = np.unravel_index(k, dgain.shape)
                        if np.isfinite(dgain[i, j]) and dgain[i, j] > 0:
                            cands.append((dgain[i, j], src[i], dst[j]))
            for g1, a, b in cands:
                n2 = n.copy()
                n2[a] -= 1
                n2[b] += 1
                s2 = s + G[:, b] - G[:, a]
                q2 = float(q + 2 * (s[b] - s[a]) + dg[a] + dg[b] - 2 * G[a, b])
                for sv in (1, 0):
                    src, dst, dgain, qn = _moves(n2, s2, q2, G, dg, mu, sex, caps, sv)
                    tot = g1 + dgain
                    feas = (qn <= B) & (tot > 1e-12)
                    if feas.any():
                        i, j = np.unravel_index(np.argmax(np.where(feas, tot, -np.inf)), tot.shape)
                        if best is None or tot[i, j] > best[0]:
                            best = (tot[i, j], [(a, b), (src[i], dst[j])])
        if best is None:
            break
        for a, b in best[1]:
            n[a] -= 1
            n[b] += 1
            s += G[:, b] - G[:, a]
        q = float(n @ s)
        assert q <= 8.0 * N * N * theta * (1 + 1e-9)
    return n, it


def coancestry_floor(n, G, sex, kappa, N, max_iter=20000, scap=None):
    """Heuristic smallest n'Gn reachable by one-mating moves from n (gain ignored); returns 0.5 w'Gw."""
    n = n.copy()
    caps = np.where(sex == 0, kappa, scap or N)
    dg = np.diag(G).copy()
    mu0 = np.zeros(len(n))
    s = G @ n
    q = float(n @ s)
    for _ in range(max_iter):
        best = None
        for sv in (1, 0):
            src, dst, _dg, qn = _moves(n, s, q, G, dg, mu0, sex, caps, sv)
            if qn.size == 0:  # e.g. every dam already at its limit: no move for this sex
                continue
            qn = np.where(src[:, None] == dst[None, :], np.inf, qn)
            i, j = np.unravel_index(np.argmin(qn), qn.shape)
            if qn[i, j] < q - 1e-12 and (best is None or qn[i, j] < best[0]):
                best = (qn[i, j], src[i], dst[j])
        if best is None:
            break
        a, b = best[1], best[2]
        n[a] -= 1
        n[b] += 1
        s += G[:, b] - G[:, a]
        q = float(n @ s)
    return q / (8.0 * N * N)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--kappa", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--sire-cap", type=int, default=0, help="max matings per sire (0 = no limit)")
    args = ap.parse_args()
    from amplpy import AMPL
    from run_pareto_sweep_dataset import build_data

    npz_path = Path(args.npz).resolve()
    folder = npz_path.stem + (f"_{args.tag}" if args.tag else "")
    out_dir = ROOT / "results" / folder
    out_csv = out_dir / "local_search.csv"
    N, kappa = args.N, args.kappa
    scap = args.sire_cap or N
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {round(float(r["theta"]), 6) for r in rows if r.get("status") == "ok"}
    todo = [t for t in THETAS if round(t, 6) not in done]
    if not todo:
        print(f"{folder}: all budgets done")
        return

    d = build_data(npz_path)
    G, mu, sex, ids = d["G"], d["mu"], d["sex"], d["str_ids"]
    idx = {k: i for i, k in enumerate(ids)}
    pm = d["pop_mean"]
    cap = pd.read_csv(out_dir / "f1_capped_sweep.csv").set_index("theta")
    ts = pd.read_csv(out_dir / "f1_thetasafe_sweep.csv")
    ts = ts[ts.status == "solved"].set_index("theta")

    a1 = AMPL()
    a1.read(str(ROOT / "models" / "f1_ocs_capped.mod"))
    a1.set["SIRES"] = d["sire_ids"]
    a1.set["DAMS"] = d["dam_ids"]
    a1.param["mu"] = dict(zip(ids, mu.tolist()))
    a1.get_parameter("A").set_values(pd.DataFrame(G, index=ids, columns=ids))
    a1.param["w_ub"] = {**{s: min(0.5, scap / (2.0 * N)) for s in d["sire_ids"]}, **{dd: kappa / (2.0 * N) for dd in d["dam_ids"]}}
    a1.option["solver"] = "gurobi"

    floor = None
    for theta in todo:
        t0 = time.time()
        row = {"folder": folder, "theta": theta, "N": N, "kappa": kappa}
        # bounded plan, rebuilt
        a1.option["gurobi_options"] = f"outlev=0 timelimit=600 logfile={solver_log_path(f'{folder}_localsearch_stage1', theta)}"
        a1.param["c_bar"] = 2.0 * theta
        a1.solve()
        nb = None
        if a1.solve_result == "solved":
            w = a1.get_variable("w").get_values().to_pandas()
            w.columns = ["c"]
            c = threshold_and_renormalize(w["c"].reindex(ids).to_numpy(), sex, RHO)
            ss, sd = np.where((sex == 1) & (c > 0))[0], np.where((sex == 0) & (c > 0))[0]
            nb = np.zeros(len(mu), int)
            nb[ss] = round_to_target_capped(c[ss] * 2 * N, N, scap) if args.sire_cap else round_to_target(c[ss] * 2 * N, N)
            nb[sd] = round_to_target_capped(c[sd] * 2 * N, N, kappa)
            wb = nb / (2 * N)
            row["bounded_gain"] = float(mu @ wb) - pm
            row["bounded_real"] = 0.5 * float(wb @ G @ wb)
            if theta in cap.index:
                row["bounded_gain_check"] = row["bounded_gain"] - float(cap.loc[theta, "genetic_gain"])
        starts = {}
        if nb is not None:
            nr, k = repair(nb, G, mu, sex, kappa, N, theta, scap=scap)
            row["repair_moves"] = k
            if nr is not None:
                starts["repaired_bounded"] = nr
                row["repaired_gain"] = float(mu @ (nr / (2 * N))) - pm
        if theta in ts.index:
            z = np.load(out_dir / f"f1_thetasafe_plan_{str(theta).replace('.', 'p')}.npz", allow_pickle=True)
            n0 = np.zeros(len(mu), int)
            for a, b, cnt in zip(z["sire"], z["dam"], z["count"]):
                n0[idx[str(a)]] += int(cnt)
                n0[idx[str(b)]] += int(cnt)
            starts["budget_respecting"] = n0
            row["budget_respecting_gain"] = float(ts.loc[theta, "genetic_gain"])
        best = None
        for name, n0 in starts.items():
            n1, it = improve(n0, G, mu, sex, kappa, N, theta, scap=scap)
            g1 = float(mu @ (n1 / (2 * N))) - pm
            row[f"ls_from_{name}_gain"] = g1
            if best is None or g1 > best[0] + 1e-12:
                best = (g1, n1, name, it)
        if best is None:
            row["status"] = "no_feasible_start"
        else:
            g1, n1, name, it = best
            w1 = n1 / (2 * N)
            real = 0.5 * float(w1 @ G @ w1)
            assert real <= theta * (1 + 1e-9) and n1[sex == 0].max() <= kappa and n1[sex == 1].max() <= scap
            assert n1[sex == 1].sum() == N and n1[sex == 0].sum() == N
            if floor is None:
                floor = coancestry_floor(n1, G, sex, kappa, N, scap=scap)
            row.update({"status": "ok", "ls_gain": g1, "ls_real": real, "ls_start": name, "ls_iters": it,
                        "ls_sires": int(((n1 > 0) & (sex == 1)).sum()), "ls_dams": int(((n1 > 0) & (sex == 0)).sum()),
                        "floor_estimate": floor, "time_s": time.time() - t0})
            np.savez(out_dir / f"local_search_n_{str(theta).replace('.', 'p')}.npz",
                     ids=np.array(ids), n=n1, theta=theta, N=N, kappa=kappa)
        rows = [r for r in rows if round(float(r["theta"]), 6) != round(theta, 6)] + [row]
        pd.DataFrame(rows).sort_values("theta").to_csv(out_csv, index=False)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    a1.close()
    print(f"saved -> {out_csv}")


if __name__ == "__main__":
    main()
