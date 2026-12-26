"""
PolicyPFN: a pretrained model that estimates the effect of a policy from a panel.

You give it outcomes for units over years, who was treated, and when. It never sees treated
units' outcomes after the policy when predicting, so its accuracy
does not depend on the size of the effect: it predicts what would have happened without the policy, and effect = actual - predicted.

What this script does
  1. Trains the model on simulated panels with simulated policies.
  2. Tests it on real panels with placebo policies, where the true effect is zero:
       - 11 development panels ("First 11 panels" in the results)
       - 12 held out panels ("New panels" in the results); the summary uses only these
  3. Compares it with difference-in-differences, an event study, synthetic control and
     synthetic difference-in-differences.
  4. Writes ONE results file: policypfn_results.xlsx (and policypfn_model.pt, the trained model).

Install:  pip install -r requirements.txt   (for training, install the GPU version of torch from pytorch.org)
Run:      python policypfn.py                         repeats the main test with the trained model in this folder
          python policypfn.py --model my_model.pt     trains a new model first, 5 hours; safe to stop and restart
          python policypfn.py --seed 1 --model my_second_model.pt     the second training run of the paper
          python policypfn.py --check                 a few minutes, only checks that everything works
"""
import argparse, os, math, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

PRE, POST = 12, 6                                   # most years used before and after the policy
QS = torch.arange(.05, .951, .05)


# ---------------------------------------------------------------- simulated policies, no true effect
def simulate(B, N, a, b, dev, gen=None):
    """Untreated outcomes for N units, a years before and b after; who is 'treated' is often not random."""
    T = a + b
    R = lambda *s: torch.rand(*s, device=dev)
    Z = lambda *s: torch.randn(*s, device=dev)
    def ar(shape, rho):
        z = Z(*shape); o = [z[..., 0]]; s = torch.sqrt(1 - rho ** 2)
        for t in range(1, shape[-1]): o.append(rho * o[-1] + s * z[..., t])
        return torch.stack(o, -1)
    lasting = R(B, 1) < .6
    rho = torch.where(lasting, 1 - .08 * R(B, 1) ** 2, 1 - R(B, 1) ** 2).clamp(0, .999)
    e = ar((B, N, T), rho)
    nsd = torch.where(lasting, torch.sqrt(2 * (1 - rho)) * R(B, 1), 1.2 * R(B, 1))[..., None]
    e = e + nsd * Z(B, N, T)
    r = 3
    frho = torch.where(R(B, r) < .5, torch.full((B, r), .995, device=dev), R(B, r))
    f = ar((B, r, T), frho); f = (f - f.mean(-1, keepdim=True))
    lam = Z(B, N, r); on = (R(B, 1, r) < .5).float() * R(B, 1, r) * 2
    fac = torch.einsum("bnr,brt->bnt", lam * on, f)
    slope = Z(B, N) * R(B, 1) * (R(B, 1) < .5)
    tt = torch.linspace(-1, 1, T, device=dev)
    lev = Z(B, N)
    het = torch.exp(.5 * Z(B, N, 1) * (R(B, 1, 1) < .5))
    esd = (.2 + R(B, 1, 1))
    y0 = fac + slope[..., None] * tt + esd * het * e
    conv = (R(B, 1, 1) < .3) * R(B, 1, 1) * .5      # units with high levels may grow more slowly
    y0 = y0 - conv * lev[..., None] * tt
    # who gets treated: at random, by level, exposure to common shocks, own trend, or a recent shock
    st = lambda v: (v - v.mean(1, keepdim=True)) / (v.std(1, keepdim=True) + 1e-6)
    recent = st(y0[..., a - 1] - y0[..., :a].mean(-1)); growth = st(y0[..., a - 1] - y0[..., 0])
    cand = torch.stack([st(lev), st(lam[..., 0]), st(slope + 1e-6 * lev), recent, growth], -1)
    kind = torch.randint(0, 5, (B,), device=dev)
    c = cand[torch.arange(B, device=dev), :, kind] * torch.where(R(B, 1) < .5, 1., -1.)
    w = R(B, 1) * (R(B, 1) < .65)
    s = w * c + torch.sqrt(1 - w ** 2) * Z(B, N)
    k = torch.where(R(B) < .2, torch.ones(B, device=dev), 1 + torch.floor(R(B) * N * .5)).clamp(1, N - 4).long()
    rank = s.argsort(1, descending=True).argsort(1)
    treat = rank < k[:, None]
    level = lev * (10 ** (R(B, 1) * 1.5))
    return y0 + level[..., None], treat


def tokens(y, treat, a):
    """Difference-in-differences residuals. Everything later is a correction to that estimate."""
    B, N, T = y.shape; b = T - a
    c = (~treat).float()[..., None]; nc = c.sum(1, keepdim=True)
    d = y - y[..., :a].mean(-1, keepdim=True)
    res = d - (d * c).sum(1, keepdim=True) / nc
    target = (res[..., a:].mean(-1) * treat).sum(1) / treat.sum(1)          # the error DiD would make
    sc = torch.sqrt(((res ** 2) * c).sum((1, 2)) / (nc[:, 0, 0] * T)) + 1e-9
    vis = res / sc[:, None, None]
    post = vis[..., a:] * c                                                 # treated outcomes after the policy are hidden
    p = torch.zeros(B, N, PRE, device=y.device); p[..., PRE - a:] = vis[..., :a]
    q = torch.zeros(B, N, POST, device=y.device); q[..., :b] = post
    mp = torch.zeros(PRE, device=y.device); mp[PRE - a:] = 1
    mq = torch.zeros(POST, device=y.device); mq[:b] = 1
    lv = y[..., :a].mean(-1); lv = (lv - lv.mean(1, keepdim=True)) / (lv.std(1, keepdim=True) + 1e-9)
    tr = treat.float()
    g = torch.stack([torch.full((B,), math.log(N) / 4, device=y.device), torch.log(tr.sum(1)) / 4], 1)[:, None].expand(B, N, 2)
    x = torch.cat([p.clamp(-8, 8), q.clamp(-8, 8), mp.expand(B, N, PRE), mq.expand(B, N, POST), tr[..., None],
                   lv[..., None].clamp(-4, 4), post.sum(-1, keepdim=True) / b, vis[..., a - 1:a].clamp(-8, 8), g], -1)
    return x, target / sc, sc


class Net(nn.Module):
    def __init__(s, d=128, L=4, h=4):
        super().__init__()
        nin = 2 * PRE + 2 * POST + 6
        s.cfg = dict(d=d, L=L, h=h)
        s.inp = nn.Sequential(nn.Linear(nin, d), nn.GELU(), nn.Linear(d, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, h, 2 * d, 0., "gelu", batch_first=True, norm_first=True), L, enable_nested_tensor=False)
        s.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, len(QS)))
        nn.init.zeros_(s.head[-1].weight)
        with torch.no_grad(): s.head[-1].bias.copy_(.5 * math.sqrt(2) * torch.erfinv(2 * QS - 1))

    def forward(s, x):
        z = s.enc(s.inp(x)); t = x[..., 2 * PRE + 2 * POST:2 * PRE + 2 * POST + 1]
        return s.head(torch.cat([(z * t).sum(1) / t.sum(1), (z * (1 - t)).sum(1) / (1 - t).sum(1)], -1))


def pinball(q, t):
    d = t[:, None] - q; w = QS.to(q.device)
    return torch.maximum(w * d, (w - 1) * d).mean()


def train(args, dev):
    torch.manual_seed(args.seed)
    net = Net(args.d, args.layers, args.heads).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    step, spent, avg, log = 0, 0., None, []
    if os.path.exists(args.model):
        st = torch.load(args.model, map_location="cpu", weights_only=True)
        if st["cfg"] != net.cfg: sys.exit(f"{args.model} has another model size. Move it away or use the same settings.")
        net.load_state_dict(st["net"]); step, spent, avg, log = st["step"], st["spent"], st["avg"], st["log"]
        if st["done"]:
            print(f"  already trained ({step} steps)"); return net.eval(), log, step
        opt.load_state_dict(st["opt"])
        print(f"  continuing from step {step}"); torch.manual_seed(args.seed + step)
    rng = np.random.default_rng(args.seed + step); budget = args.hours * 3600
    def save(done):
        torch.save(dict(cfg=net.cfg, net={k: v.cpu() for k, v in net.state_dict().items()}, opt=opt.state_dict(),
                        step=step, spent=spent, avg=avg, log=log, done=done), args.model + ".tmp")
        os.replace(args.model + ".tmp", args.model)
    t0 = shown = saved = time.time()
    while spent < budget:
        u = spent / budget
        for g in opt.param_groups: g["lr"] = args.lr * min(1, (step + 1) / 500) * (.02 + .98 * .5 * (1 + math.cos(math.pi * u)))
        N, a, b = int(rng.integers(10, 61)), int(rng.integers(3, PRE + 1)), int(rng.integers(1, POST + 1))
        x, t, _ = tokens(*simulate(args.batch, N, a, b, dev), a)
        loss = pinball(net(x), t.clamp(-10, 10))
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
            l = loss.item(); avg = l if avg is None else .995 * avg + .005 * l
        step += 1; now = time.time(); spent += now - t0; t0 = now
        if now - shown > args.every or spent >= budget:
            shown = now; log.append((step, round(spent / 60, 1), round(avg, 5)))
            print(f"  step {step}, {spent/60:.0f} min, {min(spent/budget,1):.0%} done, loss {avg:.4f}", flush=True)
        if now - saved > 600: saved = now; save(False); print("  saved", flush=True)
    save(True)
    return net.eval(), log, step


# ---------------------------------------------------------------- the standard methods
def simplex(A, b, ridge, it=2000):
    """Least squares with weights that are positive and sum to one."""
    n = A.shape[1]; H = A.T @ A + ridge * np.eye(n); g = A.T @ b
    L = np.linalg.eigvalsh(H)[-1] + 1e-12; w = v = np.full(n, 1 / n); t = 1
    for _ in range(it):
        z = v - (H @ v - g) / L
        u = np.sort(z)[::-1]; cs = np.cumsum(u) - 1; k = np.nonzero(u - cs / np.arange(1, n + 1) > 0)[0][-1]
        wn = np.maximum(z - cs[k] / (k + 1), 0); tn = (1 + math.sqrt(1 + 4 * t * t)) / 2
        v = wn + (t - 1) / tn * (wn - w); w, t = wn, tn
    return w


def sdid(C, m, k, a, it=2000):
    """Synthetic difference-in-differences (Arkhangelsky et al. 2021). m = average of the k treated units."""
    b = C.shape[1] - a; s2 = np.diff(C[:, :a], axis=1).var()
    dm = lambda M: M - M.mean(0)
    w = simplex(dm(C[:, :a].T), m[:a] - m[:a].mean(), (k * b) ** .5 * s2 * a, it)
    l = simplex(dm(C[:, :a]), dm(C[:, a:].mean(1)), 1e-6 * s2 * len(C), it)
    return (m[a:].mean() - l @ m[:a]) - w @ (C[:, a:].mean(1) - C[:, :a] @ l)


def standard(Y, tr, a, rng=None, placebo=0):
    """Effects and 90% intervals from the usual methods."""
    from scipy.stats import t as tdist
    C, D = Y[~tr], Y[tr]; k = len(D); out = {}
    def two(c, d):                          # difference in average changes, intervals clustered by unit
        v = c.var(ddof=1) / len(c) + (d.var(ddof=1) / k if k > 1 else c.var(ddof=1))
        e, h = d.mean() - c.mean(), tdist.ppf(.95, len(Y) - 2) * math.sqrt(v)
        return e, e - h, e + h
    ch = lambda M: M[:, a:].mean(1) - M[:, :a].mean(1)
    last = lambda M: M[:, a:].mean(1) - M[:, a - 1]
    out["Difference-in-differences"] = two(ch(C), ch(D))
    out["Event study (last year before)"] = two(last(C), last(D))
    m = D.mean(0); s2 = np.diff(C[:, :a], axis=1).var()
    w = simplex(C[:, :a].T, m[:a], 1e-6 * s2 * a)
    out["Synthetic control"] = ((m[a:] - w @ C[:, a:]).mean(), None, None)
    e = sdid(C, m, k, a); lo = hi = None
    if placebo and len(C) > k + 3:          # placebo intervals: untreated units are assigned the treatment
        P = []
        for _ in range(placebo):
            q = rng.permutation(len(C)); P.append(sdid(C[q[k:]], C[q[:k]].mean(0), k, a, 250))
        h = 1.645 * np.std(P, ddof=1); lo, hi = e - h, e + h
    out["Synthetic diff-in-diff"] = (e, lo, hi)
    out["Average of the four"] = (np.mean([v[0] for v in out.values()]), None, None)
    return out


def estimate(net, Y, tr, a, dev):
    y = torch.as_tensor((Y - Y.mean()) / Y.std(), dtype=torch.float32, device=dev)[None]; t = torch.as_tensor(tr, device=dev)[None]
    with torch.no_grad():
        x, _, sc = tokens(y, t, a); q = np.sort((net(x)[0] * sc[0]).double().cpu().numpy()) * Y.std()
    ch = Y[:, a:].mean(1) - Y[:, :a].mean(1); did = ch[tr].mean() - ch[~tr].mean()
    return did - q.mean(), did - q[-1], did - q[0]


# ---------------------------------------------------------------- placebo policies on real panels
def fake_policies(P, rng, n=60):
    """P: units x years, complete. The true effect of each placebo policy is zero."""
    N0, T0 = P.shape
    for i in range(n):
        b = int(rng.integers(1, min(POST, max(1, T0 // 3)) + 1)); a = int(rng.integers(3, min(PRE, T0 - b) + 1))
        s = int(rng.integers(0, T0 - a - b + 1)); u = rng.choice(N0, min(N0, int(rng.integers(10, 61))), replace=False)
        Y = P[u][:, s:s + a + b]; N = len(u)
        if Y.std() == 0 or np.ptp(Y, axis=1).max() == 0: continue
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
        how = ("random", "level", "past growth")[i % 3]
        c = {"random": 0 * Y[:, 0], "level": z(Y[:, :a].mean(1)), "past growth": z(Y[:, a - 1] - Y[:, 0])}[how] * rng.choice([-1, 1])
        k = int(rng.integers(1, max(2, N // 3) + 1))
        sc = c + (1 if how == "random" else .5) * rng.normal(size=N)
        tr = np.zeros(N, bool); tr[np.argsort(-sc)[:k]] = True
        yield how, Y, tr, a


RD = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/"
L = np.log
FIRST = {   # development panels: file, unit, year, outcome
 "Investment (firms)": ("plm/Grunfeld", "firm", "year", lambda d: L(d.inv)),
 "UK employment (firms)": ("plm/EmplUK", "firm", "year", lambda d: L(d.emp)),
 "Spanish employment (firms)": ("plm/Snmesp", "firm", "year", lambda d: d.n),
 "Output (US states)": ("plm/Produc", "state", "year", lambda d: L(d.gsp)),
 "Cigarette sales (US states)": ("plm/Cigar", "state", "year", lambda d: L(d.sales)),
 "Traffic deaths (US states)": ("AER/Fatalities", "state", "year", lambda d: L(d.fatal / d["pop"])),
 "Gasoline demand (countries)": ("plm/Gasoline", "country", "year", lambda d: d.lgaspcar),
 "Income (countries)": ("plm/SumHes", "country", "year", lambda d: L(d.gdp)),
 "Crime (counties)": ("plm/Crime", "county", "year", lambda d: d.lcrmrte),
 "Hours worked (workers)": ("plm/LaborSupply", "id", "year", lambda d: d.lnhr),
 "Wages (workers)": ("wooldridge/wagepan", "nr", "year", lambda d: d.lwage)}
NEW = {     # held out panels: chosen by topic and shape only, never used to design or adjust the model
 "Life expectancy (countries)": ("gapminder/gapminder", "country", "year", lambda d: d.lifeExp),
 "Prison population (US states)": ("wooldridge/prison", "state", "year", lambda d: d.lpris),
 "Violent crime (US states)": ("wooldridge/prison", "state", "year", lambda d: d.lcriv),
 "Murder rate (US counties)": ("wooldridge/countymurders", "countyid", "year", lambda d: d.murdrate),
 "Public spending (towns)": ("Ecdat/MunExp", "id", "year", lambda d: d.expend),
 "R&D spending (firms)": ("Ecdat/PatentsRD", "fi", "year", lambda d: d.rdexp),
 "Patents (firms)": ("Ecdat/PatentsHGH", "cusip", "year", lambda d: d["pat"]),
 "Burglary (US states)": ("causaldata/castle", "sid", "year", lambda d: L(d.burglary)),
 "Jobless claims (cities)": ("wooldridge/ezunem", "city", "year", lambda d: d.luclms),
 "Earnings (US households)": ("AER/PSID7682", "id", "year", lambda d: L(d.wage)),
 "Exchange rates (countries)": ("plm/Parity", "country", "time", lambda d: d.ls),
 "Organ donors (US states)": ("causaldata/organ_donations", "State", "Quarter_Num", lambda d: d.Rate)}


def load(spec, folder):
    f, u, t, fy = spec
    d = pd.read_csv(os.path.join(folder, os.path.basename(f) + ".csv") if folder else RD + f + ".csv")
    d = pd.DataFrame({"u": d[u], "t": d[t], "y": np.asarray(fy(d), float)}).replace([np.inf, -np.inf], np.nan)
    w = d.pivot_table(index="u", columns="t", values="y")
    return w.loc[:, w.notna().mean() > .6].dropna().values


def test(net, panels, n, dev, placebo):
    rows = []
    for k, M in panels.items():
        rng = np.random.default_rng(2026)
        for how, Y, tr, a in fake_policies(M, rng, n):
            sd = np.diff(Y, axis=1).std(); res = standard(Y, tr, a, rng, placebo)
            res["PolicyPFN (new)"] = estimate(net, Y, tr, a, dev)
            for m, (e, lo, hi) in res.items():
                rows.append((k, how, m, (e / sd) ** 2, np.nan if lo is None else float(lo <= 0 <= hi), np.nan if lo is None else (hi - lo) / sd))
        print("  ", k, flush=True)
    return pd.DataFrame(rows, columns=["panel", "policy given to", "method", "se", "cover", "width"])


def summary(S):
    r = S.groupby(["panel", "method"], sort=False).se.mean().pow(.5).unstack("method")
    rel = r.div(r["Synthetic diff-in-diff"], axis=0)
    c = S.groupby(["method", "panel"]).cover.mean().groupby("method").mean()
    w = S.groupby(["method", "panel"]).width.mean().groupby("method").mean()
    T = pd.DataFrame({"error vs synthetic diff-in-diff (typical panel)": np.exp(np.log(rel).mean()),
                      "panels where it is best": rel.eq(rel.min(axis=1), axis=0).sum(),
                      "90% interval contains the truth": c, "interval width (yearly sd)": w})
    return rel, T.sort_values(T.columns[0])


def write(args, new, first, log, step, dev):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    main_ = first if new is None else new
    rel, T = summary(main_); me = "PolicyPFN (new)"
    best = T.index[T.index != me][0]; g = np.log(rel[best] / rel[me]).values
    bs = g[np.random.default_rng(0).integers(0, len(g), (20000, len(g)))].mean(1); lo, hi = np.exp(np.quantile(bs, [.05, .95])) - 1
    cov = T.loc[me, "90% interval contains the truth"]
    if new is None: v = "Check run only: the code works. The numbers are not meaningful. Run it without --check for the full test."
    elif lo > 0 and cov >= .8: v = "PolicyPFN has the lowest average error on the held out panels, and the 90% range of the difference excludes zero."
    elif lo > 0: v = "PolicyPFN has the lowest average error on the held out panels, but its intervals contain the truth less than 80% of the time."
    elif g.mean() > 0: v = "PolicyPFN has the lowest average error on the held out panels, but the 90% range of the difference includes zero."
    else: v = "A standard method has an average error as low as PolicyPFN or lower."
    lines = [v, f"{len(rel)} panels. Most accurate standard method: {best}.",
             f"PolicyPFN error is {np.exp(-g.mean())-1:+.1%} relative to it, and lower on {(g>0).sum()} of {len(g)} panels.",
             f"90% range for the additional error of that method (resampling panels): {lo:+.1%} to {hi:+.1%}.",
             f"PolicyPFN's 90% intervals contain the truth {cov:.0%} of the time.",
             "Every policy here is a placebo, so the true effect is zero. A constant or varying real effect gives the same errors, because treated outcomes after the policy are never used to predict."]
    wb = Workbook(); ws = wb.active; ws.title = "Summary"
    def put(ws, df, fmt="0.000", note=None):
        if note: ws.append([note]); ws.append([])
        ws.append([df.index.name or ""] + list(df.columns))
        for c in ws[ws.max_row]: c.font = Font(name="Calibri", bold=True); c.fill = PatternFill("solid", fgColor="DDE6F0"); c.alignment = Alignment(wrap_text=True, vertical="top")
        for i, r in df.iterrows():
            ws.append([i] + [None if isinstance(q, float) and not np.isfinite(q) else (q.item() if hasattr(q, "item") else q) for q in r])
            for c in ws[ws.max_row][1:]:
                if isinstance(c.value, float): c.number_format = fmt
        ws.column_dimensions["A"].width = 34
        for j in range(2, len(df.columns) + 2): ws.column_dimensions[ws.cell(1, j).column_letter].width = 18
    for l in lines: ws.append([l])
    ws["A1"].font = Font(name="Calibri", bold=True, size=13); ws.append([]); T.index.name = "method"; put(ws, T)
    note = "Root mean squared error of the estimated effect, divided by that of synthetic diff-in-diff. Below 1 is better."
    how = lambda S: S.groupby(["method", "policy given to"], sort=False)
    for name, S in (("New panels", new), ("First 11 panels", first)):
        if S is None: continue
        r, t = summary(S); put(wb.create_sheet(name), r, note=note); w = wb[name]; w.append([]); put(w, t)
        q = pd.concat({"error (yearly sd)": how(S).se.mean().pow(.5).unstack(), "coverage": how(S).cover.mean().unstack()}, axis=1)
        q.columns = [f"{a}: {b}" for a, b in q.columns]; q.index.name = "who gets the policy"; w.append([]); put(w, q)
    put(wb.create_sheet("Training"), pd.DataFrame(log, columns=["step", "minutes", "loss"]).set_index("step"), "0.0000")
    put(wb.create_sheet("Settings"), pd.DataFrame({"value": {**{k: str(x) for k, x in vars(args).items()}, "device": str(dev), "torch": torch.__version__, "steps": step}}))
    try: wb.save(args.out)
    except PermissionError: args.out = args.out.replace(".xlsx", time.strftime("_%H%M.xlsx")); wb.save(args.out)
    print("\n" + "\n".join(lines) + "\n"); print(T.round(3).to_string()); print("\nSaved", args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true"); ap.add_argument("--hours", type=float, default=5)
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6); ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=90, help="placebo policies per panel"); ap.add_argument("--placebo", type=int, default=40)
    ap.add_argument("--every", type=float, default=120); ap.add_argument("--data", default="", help="folder with the CSVs, if offline")
    ap.add_argument("--out", default="policypfn_results.xlsx"); ap.add_argument("--model", default="policypfn_model.pt")
    args = ap.parse_args()
    if args.check:
        args.hours, args.n, args.placebo, args.every = 1 / 60, 6, 10, 15
        args.out, args.model = "policy_check.xlsx", "policy_check.pt"
        if os.path.exists(args.model): os.remove(args.model)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running on", torch.cuda.get_device_name(0) if dev.type == "cuda" else "the processor (no GPU found, this will be slow)")
    first = {k: load(v, args.data) for k, v in FIRST.items()}; new = {k: load(v, args.data) for k, v in NEW.items()}
    print(f"Real panels loaded: {len(first)} from the first trial, {len(new)} new")
    print("Training"); net, log, step = train(args, dev)
    print("Testing on the first 11 panels"); A = test(net, first, args.n, dev, args.placebo)
    B = None
    if not args.check: print("Testing on the 12 new panels"); B = test(net, new, args.n, dev, args.placebo)
    write(args, B, A, log, step, dev)


if __name__ == "__main__":
    main()
