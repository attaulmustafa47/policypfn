"""
Estimate the effect of a policy on your own panel with PolicyPFN. No training is needed.

Your file (.csv or .xlsx) needs one row per unit and year, and four columns:
  unit        the state, firm, country ...
  time        the year (or quarter, month ...)
  outcome     the number the policy may have changed
  treatment   1 in the years when that unit has the policy, 0 otherwise

  python estimate_policy.py example_california.csv --unit State --time Year --outcome PacksPerCapita --treatment treated
  python estimate_policy.py mydata.csv --unit state --time year --outcome jobs --treatment law --log --out results.xlsx

In Python:
  from estimate_policy import policy_effect
  result = policy_effect(df, "state", "year", "jobs", "law")

Units may start the policy at different dates. Each group of adopters is compared with units that stay without the policy
during its window, and the groups are averaged. At most 12 periods before and 6 after the start are used.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch
import policypfn as Q

HERE = os.path.dirname(os.path.abspath(__file__))
NEVER = 10 ** 9


def load_model(path=None):
    st = torch.load(path or os.path.join(HERE, "policypfn_model.pt"), map_location="cpu", weights_only=True)
    net = Q.Net(**st["cfg"]); net.load_state_dict(st["net"]); return net.eval()


def one_group(net, T, C, a):
    """T and C: treated and comparison units x periods, a = periods before the policy."""
    Y = np.vstack([T, C]); tr = np.arange(len(Y)) < len(T)
    e, lo, hi = Q.estimate(net, Y, tr, a, torch.device("cpu"))
    after = lambda M, base: (M[:, a:].mean(1) - base(M)).mean()
    gap = lambda base: after(T, base) - after(C, base)
    return dict(effect=e, low=lo, high=hi, event_study=gap(lambda M: M[:, a - 1]),
                diff_in_diff=gap(lambda M: M[:, :a].mean(1)), synthetic_did=Q.sdid(C, T.mean(0), len(T), a))


def policy_effect(df, unit, time, outcome, treatment, net=None):
    """Returns the overall effect, a table with one row per group of adopters, and notes about the data."""
    net = net or load_model(); notes = []
    for c in (unit, time, outcome, treatment):
        if c not in df: raise ValueError(f"There is no column called '{c}'. The columns are: {', '.join(map(str, df.columns))}")
    if df.duplicated([unit, time]).any(): raise ValueError("Some units have more than one row for the same period.")
    def table(c):
        try: return df.pivot(index=unit, columns=time, values=c).astype(float)
        except (ValueError, TypeError): raise ValueError(f"The column '{c}' holds text that is not a number. " + ("It may only hold 0 and 1." if c == treatment else "Decimals need a point, not a comma.")) from None
    y, d = table(outcome).replace([np.inf, -np.inf], np.nan), table(treatment)
    if not d.stack().dropna().isin([0, 1]).all(): raise ValueError("The treatment column may only hold 0 and 1.")
    on = d.fillna(0).values > 0
    if not on.any(): raise ValueError("No unit has the policy: the treatment column is never 1.")
    if (np.maximum.accumulate(on, axis=1) & (d.values == 0)).any(): raise ValueError("Some units drop the policy again. PolicyPFN needs policies that stay in place.")
    start = np.where(on.any(1), on.argmax(1), NEVER); V, times = y.values, list(y.columns); rows = []
    for g in np.unique(start[start < NEVER]):
        a, b = min(Q.PRE, g), min(Q.POST, len(times) - g); w = slice(g - a, g + b)
        if a < 3: notes.append(f"Units that start in {times[g]} are left out: fewer than 3 periods before the policy."); continue
        full = np.isfinite(V[:, w]).all(1); T, C = V[(start == g) & full][:, w], V[(start >= g + b) & full][:, w]
        lost = int((((start == g) | (start >= g + b)) & ~full).sum())
        if lost: notes.append(f"Start {times[g]}: {lost} units left out because of missing values in the window.")
        if len(T) == 0: notes.append(f"Units that start in {times[g]} are left out: none of them has complete outcomes in the window."); continue
        if len(C) < 5: notes.append(f"Units that start in {times[g]} are left out: they need at least 5 comparison units."); continue
        R = C - C.mean(1, keepdims=True); R = R - R.mean(0)
        if np.abs(R).max() <= 1e-12 * np.abs(C).max(): notes.append(f"Units that start in {times[g]} are left out: the comparison units all change by the same amount, so the uncertainty cannot be measured."); continue
        if len(T) + len(C) < 10: notes.append(f"Start {times[g]}: fewer than 10 units in all, which is less than the model was trained on.")
        if len(T) + len(C) > 250: notes.append(f"Start {times[g]}: more than 250 units, where the interval tends to be somewhat too narrow.")
        rows.append(dict(start=times[g], treated_units=len(T), comparison_units=len(C), periods_before=a, periods_after=b, **one_group(net, T, C, a)))
    if not rows: raise ValueError("No group could be estimated. " + " ".join(notes))
    G = pd.DataFrame(rows); w = (G.treated_units * G.periods_after).values; w = w / w.sum()
    mid, half = ((G.low + G.high) / 2).values, ((G.high - G.low) / 2).values
    r = {k: float(w @ G[k]) for k in ("effect", "event_study", "diff_in_diff", "synthetic_did")}
    ind = np.sqrt((w ** 2 * half ** 2).sum())
    r.update(low=float(w @ mid - ind), high=float(w @ mid + ind), cautious_low=float(w @ (mid - half)), cautious_high=float(w @ (mid + half)))
    return dict(overall=r, groups=G, notes=notes)


def main():
    p = argparse.ArgumentParser(description="Estimate a policy effect with PolicyPFN")
    p.add_argument("file"); p.add_argument("--unit", required=True); p.add_argument("--time", required=True)
    p.add_argument("--outcome", required=True); p.add_argument("--treatment", required=True)
    p.add_argument("--log", action="store_true", help="use the logarithm of the outcome")
    p.add_argument("--model", default=None); p.add_argument("--out", default=None, help="save the results in this Excel file")
    a = p.parse_args()
    if not os.path.exists(a.file): sys.exit(f"There is no file called '{a.file}'.")
    df = pd.read_excel(a.file) if a.file.lower().endswith((".xlsx", ".xls")) else pd.read_csv(a.file, sep=None, engine="python", encoding="utf-8-sig")
    try:
        if a.log and a.outcome in df:
            if not pd.api.types.is_numeric_dtype(df[a.outcome]): sys.exit(f"The column '{a.outcome}' holds text that is not a number. Decimals need a point, not a comma.")
            if (df[a.outcome] <= 0).any(): sys.exit("The outcome has values of zero or less, so its logarithm cannot be used.")
            df[a.outcome] = np.log(df[a.outcome])
        r = policy_effect(df, a.unit, a.time, a.outcome, a.treatment, load_model(a.model))
    except ValueError as e: sys.exit(str(e))
    o, G = r["overall"], r["groups"]
    print(f"\nPolicyPFN effect      {o['effect']:.4g}\n90% interval          {o['low']:.4g} to {o['high']:.4g}")
    if len(G) > 1: print(f"Cautious interval     {o['cautious_low']:.4g} to {o['cautious_high']:.4g}   (if the errors of the groups move together)")
    print(f"\nFor comparison\n  Event study         {o['event_study']:.4g}\n  Diff-in-diff        {o['diff_in_diff']:.4g}\n  Synthetic DiD       {o['synthetic_did']:.4g}")
    print("\nBy starting date\n" + G.round(4).to_string(index=False))
    for n in r["notes"]: print("Note:", n)
    if a.out:
        with pd.ExcelWriter(a.out, engine="openpyxl") as x:
            pd.Series(o, name="value").to_excel(x, sheet_name="Overall"); G.to_excel(x, sheet_name="By starting date", index=False)
            pd.DataFrame({"note": r["notes"]}).to_excel(x, sheet_name="Notes", index=False)
        print("\nSaved", a.out)


if __name__ == "__main__":
    main()
