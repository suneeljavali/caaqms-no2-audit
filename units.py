# Unit-regime classification of the NO2 channel from the independent NOx channel.
# For each record, compare reported NOx (ppb) with NO + NO2 converted under each unit hypothesis:
#   NO2 in ug/m3  -> NO2/1.88 ppb ;  NO2 in ppb (mislabelled) -> NO2 ppb   (NO in either unit)
# A record is assigned the NO2 unit whose best hypothesis reproduces NOx within TOL and beats the other by MARGIN.
# Daily regime = majority vote (>= MINH assigned records, >= AGREE share); short undetermined gaps are filled only
# when both neighbouring determined days agree.
import numpy as np, pandas as pd
TOL, MARGIN, AGREE, GAP = 0.05, 0.03, 0.8, 7
def classify_records(no, no2, nox):
    no, no2, nox = (np.asarray(x, float) for x in (no, no2, nox))
    with np.errstate(divide="ignore", invalid="ignore"):
        e = {}
        for a, ka in (("u", 1 / 1.23), ("p", 1.0)):
            for b, kb in (("u", 1 / 1.88), ("p", 1.0)):
                e[a + b] = np.abs(nox - (ka * no + kb * no2)) / nox
        e_ug = np.fmin(e["uu"], e["pu"]); e_pp = np.fmin(e["up"], e["pp"])
    lab = np.full(len(no2), "", dtype=object)
    ok = np.isfinite(e_ug) & np.isfinite(e_pp) & (nox > 2) & (no2 > 0.5)
    lab[ok & (e_pp < TOL) & (e_pp < e_ug - MARGIN)] = "ppb"
    lab[ok & (e_ug < TOL) & (e_ug < e_pp - MARGIN)] = "ug"
    return lab
def daily_regime(t, lab, minh):
    t = pd.DatetimeIndex(pd.to_datetime(t))
    d = pd.DataFrame({"day": t.normalize(), "lab": lab})
    d = d[d.lab != ""]
    g = d.groupby("day").lab.agg(n="size", ppb=lambda s: (s == "ppb").mean())
    reg = pd.Series(np.where(g.n >= minh, np.where(g.ppb >= AGREE, "ppb", np.where(g.ppb <= 1 - AGREE, "ug", "")), ""), index=g.index)
    full = pd.date_range(t.min().normalize(), t.max().normalize(), freq="D")
    reg = reg.reindex(full).fillna("")
    # fill gaps of up to GAP days when both neighbours agree
    v = reg.values.copy(); det = np.where(v != "")[0]
    for a, b in zip(det[:-1], det[1:]):
        if 1 < b - a <= GAP + 1 and v[a] == v[b]: v[a + 1:b] = v[a]
    return pd.Series(v, index=full)
