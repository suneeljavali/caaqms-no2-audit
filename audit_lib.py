# Shared functions for the revision's audit analyses (Delhi unit audit, threshold sensitivity, trend, validation).
import numpy as np, pandas as pd, os

A = "./data"

def classify(no, no2, nox, TOL=0.05, MARGIN=0.03):
    """Record-level unit label of the NO/NO2 channels from closure with NOx (ppb); same rule as units.py, thresholds exposed."""
    no, no2, nox = (np.asarray(x, float) for x in (no, no2, nox))
    with np.errstate(divide="ignore", invalid="ignore"):
        e = {a + b: np.abs(nox - (ka * no + kb * no2)) / nox for a, ka in (("u", 1 / 1.23), ("p", 1.0)) for b, kb in (("u", 1 / 1.88), ("p", 1.0))}
        eu = np.fmin(e["uu"], e["pu"]); ep = np.fmin(e["up"], e["pp"])
    lab = np.full(len(no2), "", dtype=object)
    ok = np.isfinite(eu) & np.isfinite(ep) & (nox > 2) & (no2 > 0.5)
    lab[ok & (ep < TOL) & (ep < eu - MARGIN)] = "ppb"; lab[ok & (eu < TOL) & (eu < ep - MARGIN)] = "ug"
    return lab

def daily(t, lab, minh=12, AGREE=0.8, GAP=7):
    t = pd.DatetimeIndex(t); d = pd.DataFrame({"day": t.normalize(), "lab": lab}); d = d[d.lab != ""]
    g = d.groupby("day").lab.agg(n="size", ppb=lambda s: (s == "ppb").mean())
    reg = pd.Series(np.where(g.n >= minh, np.where(g.ppb >= AGREE, "ppb", np.where(g.ppb <= 1 - AGREE, "ug", "")), ""), index=g.index)
    full = pd.date_range(t.min().normalize(), t.max().normalize(), freq="D"); reg = reg.reindex(full).fillna("")
    v = reg.values.copy(); det = np.where(v != "")[0]
    for a, b in zip(det[:-1], det[1:]):
        if 1 < b - a <= GAP + 1 and v[a] == v[b]: v[a + 1:b] = v[a]
    return pd.Series(v, index=full)

def load_delhi_hourly(years=range(2021, 2026)):
    st = pd.read_csv(f"{A}/stations.csv"); H = []
    for _, r in st.iterrows():
        for y in years:
            f = f"{A}/cpcb_raw/{y}/{r.file}"
            if os.path.exists(f):
                d = pd.read_csv(f, usecols=["Timestamp", "NO (µg/m³)", "NO2 (µg/m³)", "NOx (ppb)"]); d.columns = ["t", "no", "no2", "nox"]
                d["name"] = r["name"]; d["agency"] = r["agency"]; H.append(d)
    H = pd.concat(H, ignore_index=True); H["t"] = pd.to_datetime(H.t)
    for c in ("no", "no2", "nox"): H[c] = pd.to_numeric(H[c], errors="coerce")
    return H

def run_audit(H, TOL=0.05, MARGIN=0.03, AGREE=0.8, GAP=7):
    lab = classify(H.no, H.no2, H.nox, TOL, MARGIN); out = []
    for n, idx in H.groupby("name").indices.items():
        r = daily(H.t.values[idx], lab[idx], AGREE=AGREE, GAP=GAP); out.append(pd.DataFrame({"name": n, "day": r.index, "regime": r.values}))
    return pd.concat(out, ignore_index=True)

def qc(v, name):
    """Paper QC: values <= 0.5 or > 1000 removed, then runs of >= 6 identical values removed (per station, time-ordered)."""
    v = v.where((v > 0.5) & (v <= 1000))
    grp = (v != v.shift()).cumsum() + pd.Series(pd.factorize(name)[0], index=v.index) * 10**7
    return v.where(~(v.groupby(grp).transform("size") >= 6))

def trend(H, R, k=1.88, amin=7, years=(2023, 2024)):
    """Delhi 2023->2024 change: per-station annual mean of hourly NO2 (hours equally weighted), change per station, median over
    stations (stations equally weighted). Correction applied before QC, as in the benchmark builder."""
    h = H[(H.t.dt.year >= years[0]) & (H.t.dt.year <= years[1])][["t", "name", "no2"]].sort_values(["name", "t"]).copy()
    h["day"] = h.t.dt.normalize(); h = h.merge(R, on=["name", "day"], how="left"); h["regime"] = h.regime.fillna("")
    pdays = h[h.regime == "ppb"].groupby("name").day.nunique(); aff = set(pdays[pdays >= amin].index)
    af = h.name.isin(aff)
    raw = qc(h.no2.copy(), h.name)
    cor = h.no2.where(~(af & (h.regime == "ppb")), h.no2 * k).where(~(af & (h.regime == "")))
    cor = qc(cor, h.name)
    res = {}
    for lab, v in (("raw", raw), ("cor", cor)):
        a = v.groupby([h.name, h.t.dt.year]).mean().unstack(); r = a[years[1]] / a[years[0]] - 1
        res[lab + "_median_station_change"] = 100 * r.median(); res[lab + "_n_up"] = int((r > 0).sum())
        res[lab + "_change_of_median"] = 100 * (a[years[1]].median() / a[years[0]].median() - 1)
        res[lab + "_change_of_mean"] = 100 * (a[years[1]].mean() / a[years[0]].mean() - 1)
    res["affected"] = len(aff)
    return res
