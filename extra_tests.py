"""
The additional tests of the paper, with the trained model unchanged:
  Table 3   larger panels, 60 to 500 units at once
  Table 4   units that adopt the policy at different dates, with a real effect that builds up over time
  Table 5   four well known policies
  Extra     how long shocks last in each panel, which explains when the event study does well

  python extra_tests.py       a few minutes, no graphics card needed; writes ONE file, extra_tests_results.xlsx

The data are downloaded from GitHub: Rdatasets, synthdid (California) and SyntheticControlMethods (Germany, Basque Country).
"""
import argparse, os
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
import policypfn as Q
from estimate_policy import load_model

ME, DEV = "PolicyPFN", torch.device("cpu")
GH = "https://raw.githubusercontent.com/"
CALIFORNIA = GH + "synth-inference/synthdid/master/data/california_prop99.csv"
GERMANY = GH + "OscarEngelbrektson/SyntheticControlMethods/master/examples/datasets/german_reunification.csv"
BASQUE = GH + "OscarEngelbrektson/SyntheticControlMethods/master/examples/datasets/basque_data.csv"


def one(net, C, T, a):
    """Estimates for one group treated at the same time, and the interval of PolicyPFN."""
    Y = np.vstack([T, C]); tr = np.arange(len(Y)) < len(T); e, lo, hi = Q.estimate(net, Y, tr, a, DEV)
    f = lambda b: (T[:, a:].mean(1) - b(T)).mean() - (C[:, a:].mean(1) - b(C)).mean()
    return {ME: e, "Event study": f(lambda Z: Z[:, a - 1]), "Difference in differences": f(lambda Z: Z[:, :a].mean(1)),
            "Synthetic DiD": Q.sdid(C, T.mean(0), len(T), a, 600)}, lo, hi


def scores(Y, a, how, rng):
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    c = {"random": 0 * Y[:, 0], "level": z(Y[:, :a].mean(1)), "past growth": z(Y[:, a - 1] - Y[:, 0])}[how] * rng.choice([-1, 1])
    return c, (1 if how == "random" else .5)


def compare(r, base):
    """Error of PolicyPFN against each method, with a 90% range from resampling panels."""
    out = {}
    for o in r.columns:
        d = np.log(r[ME] / r[o]).values; b = np.exp(d[np.random.default_rng(0).integers(0, len(d), (20000, len(d)))].mean(1)) - 1
        out[o] = {"relative error": np.exp(np.log(r[o] / r[base]).mean()), "PolicyPFN error against it (%)": 100 * (np.exp(d.mean()) - 1),
                  "90% low": 100 * np.quantile(b, .05), "90% high": 100 * np.quantile(b, .95), "panels with lower PolicyPFN error": int((d < 0).sum()), "panels": len(d)}
    return pd.DataFrame(out).T


def large(net, W, n):
    rows = []; big = {k: M for k, M in W.items() if len(M) >= 130}
    for N in (60, 130, 250, 500):
        for k, M in big.items():
            if len(M) < N: continue
            rng = np.random.default_rng(11); T0 = M.shape[1]
            for i in range(n):
                b = int(rng.integers(1, min(6, max(1, T0 // 3)) + 1)); a = int(rng.integers(3, min(12, T0 - b) + 1)); s = int(rng.integers(0, T0 - a - b + 1))
                Y = M[rng.choice(len(M), N, replace=False)][:, s:s + a + b]; how = ("random", "level", "past growth")[i % 3]
                c, noise = scores(Y, a, how, rng); m = int(rng.integers(1, max(2, N // 3) + 1))
                tr = np.zeros(N, bool); tr[np.argsort(-(c + noise * rng.normal(size=N)))[:m]] = True
                T, C = rng.permutation(np.flatnonzero(tr)), rng.permutation(np.flatnonzero(~tr))      # keeps the random numbers of the paper
                sd = np.diff(Y, axis=1).std(); ch = lambda Z: (Z[:, a:].mean(1) - Z[:, a - 1]).mean(); e, lo, hi = Q.estimate(net, Y, tr, a, DEV)
                rows.append((N, k, (e / sd) ** 2, ((ch(Y[tr]) - ch(Y[~tr])) / sd) ** 2, (Q.sdid(Y[~tr], Y[tr].mean(0), m, a, 400) / sd) ** 2, lo <= 0 <= hi))
        print("  larger panels,", N, "units", flush=True)
    S = pd.DataFrame(rows, columns=["N", "panel", ME, "Event study", "Synthetic DiD", "cover"]); out = {}
    for N, g in S.groupby("N"):
        t = compare(g.groupby("panel")[[ME, "Event study", "Synthetic DiD"]].mean().pow(.5), "Synthetic DiD"); t["share of 90% intervals with the truth"] = [g.cover.mean(), np.nan, np.nan]; out[N] = t
    return pd.concat(out, names=["units", "method"])


def staggered(net, Y, start, pre=12, post=6):
    """start = first treated column, or a large number if never. Each group against units not treated during its window."""
    out, w, lo, hi = [], [], [], []
    for g in np.unique(start[start < Y.shape[1]]):
        a, b = min(pre, g), min(post, Y.shape[1] - g); T = Y[start == g][:, g - a:g + b]; C = Y[start >= g + b][:, g - a:g + b]
        if a < 3 or len(C) < 5: continue
        r, l, h = one(net, C, T, a); out.append(r); w.append(len(T) * b); lo.append(l); hi.append(h)
    if not out: return None
    w = np.array(w) / sum(w); e = {m: float(w @ [o[m] for o in out]) for m in out[0]}
    c, h = (np.array(lo) + hi) / 2, (np.array(hi) - lo) / 2; q = np.sqrt((w ** 2 * h ** 2).sum())
    return e, (w @ c - q, w @ c + q), (w @ (c - h), w @ (c + h))


def twfe(Y, on):
    """Unit effects, year effects and one treatment dummy."""
    r = lambda M: M - M.mean(1, keepdims=True) - M.mean(0) + M.mean()
    d = r(on.astype(float)); return (d * r(Y)).sum() / (d ** 2).sum()


def staggered_test(net, W, n):
    rows = []; REG = "Two way fixed effects"
    for k, M in W.items():
        rng = np.random.default_rng(5); N0, T0 = M.shape
        if T0 < 7 or N0 < 15: continue
        for i in range(n):
            q = int(rng.integers(3, min(6, T0 - 4) + 1)); a = int(rng.integers(4, min(12, T0 - q) + 1)); s = int(rng.integers(0, T0 - a - q + 1))
            N = min(N0, int(rng.integers(20, 61))); Y = M[rng.choice(N0, N, replace=False)][:, s:s + a + q]
            if Y.std() == 0: continue
            how = ("random", "level", "past growth")[i % 3]; c, noise = scores(Y, a, how, rng)
            rank = np.argsort(-(c + noise * rng.normal(size=N))); m = int(rng.integers(3, max(4, N // 2) + 1))
            start = np.full(N, 999); start[rank[:m]] = a + rng.integers(0, q, m)
            sd = np.diff(Y, axis=1).std(); t = np.arange(a + q); on = t >= start[:, None]
            grow = np.where(on, (t - start[:, None] + 1) * .5 * sd, 0)          # a real effect that builds up over time
            r = staggered(net, Y + grow, start)
            if r is None: continue
            num = den = 0                                                      # the truth over the groups and years covered
            for g in np.unique(start[start < 999]):
                b = min(6, a + q - g)
                if (start >= g + b).sum() < 5: continue
                num += grow[start == g][:, g:g + b].sum(); den += (start == g).sum() * b
            tru = num / den; e, ind, full = r; e[REG] = twfe(Y + grow, on)
            rows.append({"panel": k, **{j: ((v - (grow[on].mean() if j == REG else tru)) / sd) ** 2 for j, v in e.items()}, "ind": ind[0] <= tru <= ind[1], "full": full[0] <= tru <= full[1]})
        print("  staggered adoption,", k, flush=True)
    S = pd.DataFrame(rows); t = compare(S.drop(columns=["ind", "full"]).groupby("panel").mean().pow(.5), "Synthetic DiD")
    t["share of 90% intervals with the truth"] = [S.ind.mean()] + [np.nan] * (len(t) - 1); t["same, cautious intervals"] = [S.full.mean()] + [np.nan] * (len(t) - 1)
    return t


def well_known(net, data):
    rows = []
    def study(name, w, unit, year, a=12, b=6):
        w = w.loc[:, year - a:year + b - 1].dropna(); C = w.drop(unit); e, lo, hi = one(net, C.values, w.loc[[unit]].values, a); r = {m: [] for m in e}; cov = 0
        for u in C.index:                                   # the same for every unit that had no policy
            q, l, h = one(net, C.drop(u).values, C.loc[[u]].values, a); [r[m].append(v) for m, v in q.items()]; cov += l <= 0 <= h
        for m, v in e.items():
            rows.append({"policy": name, "method": m, "effect": v, "error on units without the policy": np.sqrt(np.mean(np.square(r[m]))), "comparison units": len(C),
                         **({"90% low": lo, "90% high": hi, "intervals with zero, units without the policy": cov} if m == ME else {})})
    d = pd.read_csv(CALIFORNIA, sep=";"); study("California tobacco programme 1989, packs per person", d.pivot(index="State", columns="Year", values="PacksPerCapita"), "California", 1989)
    d = pd.read_csv(GERMANY); study("German reunification 1990, income per person", d.pivot(index="country", columns="year", values="gdp"), "West Germany", 1990)
    d = pd.read_csv(BASQUE); d = d[d.regionno != 1]; u = d.regionname[d.regionname.str.contains("Basque|Pais Vasco")].iloc[0]
    study("Basque terrorism 1970, income per person", d.pivot(index="regionname", columns="year", values="gdpcap"), u, 1970)
    d = pd.read_csv(os.path.join(data, "castle.csv") if data else Q.RD + "causaldata/castle.csv").copy(); d["on"] = d.post > 0
    y = d.pivot(index="sid", columns="year", values="l_homicide").dropna(); on = d.pivot(index="sid", columns="year", values="on").loc[y.index].values.astype(bool)
    start = np.where(on.any(1), on.argmax(1), 999); e, ind, full = staggered(net, y.values, start); e["Two way fixed effects"] = twfe(y.values, on)
    for m, v in e.items():
        rows.append({"policy": "Castle doctrine laws, log homicide rate", "method": m, "effect": v, "comparison units": int((start == 999).sum()),
                     **({"90% low": ind[0], "90% high": ind[1], "cautious low": full[0], "cautious high": full[1]} if m == ME else {})})
    return pd.DataFrame(rows).set_index(["policy", "method"])


def persistence(W, results):
    """How long shocks last, and whether that explains the error of the event study relative to difference in differences."""
    out = {}
    for k, M in W.items():
        D = np.diff(M, axis=1); D = D - D.mean(0); x, y = D[:, :-1].ravel(), D[:, 1:].ravel()
        out[k] = (x * y).mean() / np.sqrt((x ** 2).mean() * (y ** 2).mean())
    T = pd.DataFrame({"autocorrelation of yearly changes": out})
    if os.path.exists(results):                             # the file that policypfn.py writes
        def errors(sheet, n):                               # the first table of the sheet, wherever its header row is
            d = pd.read_excel(results, sheet_name=sheet, header=None); h = int(np.flatnonzero((d == "Difference-in-differences").any(axis=1))[0])
            return d.iloc[h + 1:h + 1 + n].set_axis(d.iloc[h], axis=1).set_index(d.iloc[h + 1:h + 1 + n, 0])
        R = pd.concat([errors("New panels", len(Q.NEW)), errors("First 11 panels", len(Q.FIRST))])
        T["event study error relative to difference in differences"] = (R["Event study (last year before)"] / R["Difference-in-differences"]).astype(float)
        print("Rank correlation %.2f, p = %.5f" % tuple(spearmanr(*T.values.T)))
    return T


def main():
    p = argparse.ArgumentParser(); p.add_argument("--data", default="", help="folder with the Rdatasets CSVs, if offline")
    p.add_argument("--model", default=None); p.add_argument("--results", default="policypfn_results.xlsx", help="the file written by policypfn.py"); p.add_argument("--n", type=int, default=36); p.add_argument("--out", default="extra_tests_results.xlsx"); a = p.parse_args()
    net = load_model(a.model); print("Loading 23 panels"); W = {k: Q.load(v, a.data) for k, v in {**Q.FIRST, **Q.NEW}.items()}
    P = persistence(W, a.results); print(P.round(2).to_string())
    print("Well known policies"); K = well_known(net, a.data); print(K.round(3).to_string())
    print("Staggered adoption"); S = staggered_test(net, W, a.n); print(S.round(3).to_string())
    print("Larger panels"); L = large(net, W, a.n); print(L.round(3).to_string())
    with pd.ExcelWriter(a.out, engine="openpyxl") as x:
        L.to_excel(x, sheet_name="Larger panels"); S.to_excel(x, sheet_name="Staggered adoption"); K.to_excel(x, sheet_name="Well known policies"); P.to_excel(x, sheet_name="Persistence")
    print("Saved", a.out)


if __name__ == "__main__":
    main()
