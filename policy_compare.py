"""
PolicyPFN against MatrixFormer (Saha, Feitelberg, Choi, Dwivedi and Agarwal 2026) and matrix completion (Athey et al. 2021),
on exactly the same placebo policies as policypfn.py. No training.

Keep this file next to policypfn.py and policypfn_model.pt, then:
  pip install https://github.com/jacobf18/MatrixFormer/archive/f19471082ce791cbbcea7c53f35d58c3178a327c.zip
  python policy_compare.py --check     one or two minutes
  python policy_compare.py             writes ONE file: policy_compare_results.xlsx
"""
import argparse, sys, time
import numpy as np
import pandas as pd
import torch
import policypfn as Q

ME, SD = "PolicyPFN (new)", "Synthetic diff-in-diff"


def matrix_completion(Y, tr, a, rng, folds=3, its=60):
    """Unit and year effects plus a low-rank part; the penalty is chosen on held-out observed cells."""
    obs = np.ones(Y.shape, bool); obs[tr, a:] = False
    mu, s = Y[obs].mean(), Y[obs].std(); Z = np.where(obs, (Y - mu) / s, 0)
    def effects(R, O):
        u = np.zeros(len(R)); t = np.zeros(R.shape[1])
        for _ in range(15):
            u = ((R - t) * O).sum(1) / np.maximum(O.sum(1), 1); t = ((R - u[:, None]) * O).sum(0) / np.maximum(O.sum(0), 1)
        return u[:, None] + t
    def path(O, grid):
        L = np.zeros_like(Z); E = effects(Z, O); out = []
        for lam in grid:
            for _ in range(its):
                U, d, V = np.linalg.svd(np.where(O, Z - E, L), full_matrices=False)
                L = (U * np.maximum(d - lam, 0)) @ V; E = effects(Z - L, O)
            out.append(L + E)
        return out
    top = np.linalg.svd(np.where(obs, Z - effects(Z, obs), 0), compute_uv=False)[0]
    grid = top * np.array([1.01, .5, .25, .12, .06, .02]); err = np.zeros(len(grid))
    for _ in range(folds):
        O = obs & (rng.random(Y.shape) > .2)
        err += [((P - Z)[obs & ~O] ** 2).sum() for P in path(O, grid)]
    k = int(err.argmin()); P = path(obs, grid[:k + 1])[-1] * s + mu
    return (Y - P)[tr, a:].mean()


def matrixformer(model, Y, tr, a, center):
    M = Y.astype(float).copy(); c = M[:, :a].mean(1, keepdims=True) if center else 0.
    M = M - c; true = M[tr, a:].copy(); M[tr, a:] = np.nan
    return (true - model.impute(M)[tr, a:]).mean()


def run(net, model, panels, n, placebo, dev):
    rows = []
    for k, M in panels.items():
        t0 = time.time(); rng = np.random.default_rng(2026); extra = np.random.default_rng(7)
        for how, Y, tr, a in Q.fake_policies(M, rng, n):
            sd = np.diff(Y, axis=1).std()
            res = {m: v[0] for m, v in Q.standard(Y, tr, a, rng, placebo).items()}      # same random numbers as before
            res["Matrix completion"] = matrix_completion(Y, tr, a, extra)
            res["MatrixFormer"] = matrixformer(model, Y, tr, a, False)
            res["MatrixFormer, units centred"] = matrixformer(model, Y, tr, a, True)
            res[ME] = Q.estimate(net, Y, tr, a, dev)[0]
            for m, e in res.items(): rows.append((k, how, "short" if a <= 6 else "long", m, (e / sd) ** 2))
        print(f"   {k} ({time.time()-t0:.0f} s)", flush=True)
    return pd.DataFrame(rows, columns=["panel", "how", "history", "method", "se"])


def table(S, by="panel"):
    r = S.groupby([by, "method"], sort=False).se.mean().pow(.5).unstack("method"); return r.div(r[SD], axis=0)


def versus(R, o):
    d = np.log(R[ME] / R[o]).values
    b = np.exp(d[np.random.default_rng(0).integers(0, len(d), (20000, len(d)))].mean(1)) - 1
    return np.exp(d.mean()) - 1, np.quantile(b, .05), np.quantile(b, .95), int((d < 0).sum()), len(d)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true")
    ap.add_argument("--data", default=""); ap.add_argument("--model", default="policypfn_model.pt"); ap.add_argument("--out", default="policy_compare_results.xlsx")
    args = ap.parse_args(); n, placebo = (4, 2) if args.check else (90, 40)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try: from matrixformer import MatrixFormer
    except ImportError: sys.exit("MatrixFormer is not installed. Run the pip install line at the top of this file.")
    st = torch.load(args.model, map_location="cpu", weights_only=True)
    net = Q.Net(**st["cfg"]).to(dev); net.load_state_dict(st["net"]); net.eval()
    print("PolicyPFN loaded,", st.get("step"), "steps. Loading MatrixFormer (312 MB the first time)")
    model = MatrixFormer.from_pretrained(device=dev.type, precision="amp_bfloat16" if dev.type == "cuda" else "float32")
    first = {k: Q.load(v, args.data) for k, v in Q.FIRST.items()}; new = {k: Q.load(v, args.data) for k, v in Q.NEW.items()}
    if args.check: first, new = dict(list(first.items())[:2]), dict(list(first.items())[2:4])
    print("New panels"); N = run(net, model, new, n, placebo, dev)
    print("First 11 panels"); F = run(net, model, first, n, placebo, dev)
    A = pd.concat([N, F]); rn, rf, ra = table(N), table(F), table(A)
    others = [m for m in rn.columns if m != ME]; gm = lambda R: np.exp(np.log(R).mean())
    out = pd.DataFrame([(o, gm(rn)[o], *versus(rn, o), *versus(ra, o)) for o in others], columns=["method", "its error vs synthetic diff-in-diff, new panels",
        "new: PolicyPFN error vs it", "new: 90% low", "new: 90% high", "new: panels with lower PolicyPFN error", "new: panels", "all: PolicyPFN error vs it", "all: 90% low", "all: 90% high", "all: panels with lower PolicyPFN error", "all: panels"]).set_index("method")
    out = out.sort_values(out.columns[0])
    mf = min((m for m in others if m.startswith("MatrixFormer")), key=lambda m: gm(rn)[m]); g, lo, hi, w, k = versus(rn, mf)
    v = "PolicyPFN has the lower error, and the 90% range excludes zero" if hi < 0 else "PolicyPFN has the lower error, but the 90% range includes zero" if g < 0 else "PolicyPFN does not have the lower error"
    lines = [("Check run only, the numbers are not meaningful. " if args.check else "") + f"MatrixFormer on the new panels: {v}.",
             f"The PolicyPFN error is {g:+.1%} relative to the better MatrixFormer version ({mf}), 90% range {lo:+.1%} to {hi:+.1%}, lower on {w} of {k} panels."]
    sub = lambda c: A.groupby([c, "panel", "method"], sort=False).se.mean().pow(.5).unstack("method").pipe(lambda r: np.log(r.div(r[SD], axis=0))).groupby(level=0).mean().pipe(np.exp).T
    with pd.ExcelWriter(args.out, engine="openpyxl") as x:
        pd.DataFrame(lines).to_excel(x, sheet_name="Summary", header=False, index=False); out.to_excel(x, sheet_name="Summary", startrow=4)
        rn.to_excel(x, sheet_name="New panels"); rf.to_excel(x, sheet_name="First 11 panels")
        pd.concat({"who gets the policy": sub("how"), "years before the policy": sub("history")}, axis=1).to_excel(x, sheet_name="By setting")
        for ws in x.book:
            ws.column_dimensions["A"].width = 34
            for row in ws.iter_rows():
                for c in row:
                    if isinstance(c.value, float): c.number_format = "0.000"
    print("\n" + "\n".join(lines) + "\n"); print(out.iloc[:, :6].round(3).to_string()); print("\nSaved", args.out)


if __name__ == "__main__":
    main()
