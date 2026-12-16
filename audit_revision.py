# Revision analyses of the unit audit (Reviewer 1: comments 1, 3, 5, 9; Reviewer 2: comments 1, 4).
# Writes tables to results/audit/ and Figures 1, 2 and S1 to figures/.  Run after units_national2.py and units_discriminate2.py.
import os, sys, glob, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu
sys.path.insert(0, os.path.dirname(__file__)); import audit_lib as al
A = al.A; OUT = os.environ.get("AUDIT_OUT", "./results/audit"); FIG = os.environ.get("FIG_OUT", "./figures")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
J = {}
st = pd.read_csv(f"{A}/stations.csv")
H = al.load_delhi_hourly()
R0 = al.run_audit(H)                                  # equals data/units_delhi_daily.csv (checked)
U = pd.read_csv(f"{A}/units_delhi_daily.csv", parse_dates=["day"], keep_default_na=False)
m = R0.merge(U, on=["name", "day"], suffixes=("", "_s1")); J["daily_regime_match_with_S1"] = float((m.regime == m.regime_s1).mean())

# ---- 1. record-level exclusion counts (R1.1, synchronised valid-hour mask)
lab = al.classify(H.no, H.no2, H.nox); miss = H[["no", "no2", "nox"]].isna().any(axis=1)
rules = {"records": len(H), "any_channel_missing": int(miss.sum()), "nox_le_2ppb": int((~miss & (H.nox <= 2)).sum()),
         "no2_le_0p5": int((~miss & (H.nox > 2) & (H.no2 <= 0.5)).sum()), "classified_ppb": int((lab == "ppb").sum()), "classified_ug": int((lab == "ug").sum())}
rules["undetermined_valid"] = rules["records"] - sum(rules[k] for k in ("any_channel_missing", "nox_le_2ppb", "no2_le_0p5", "classified_ppb", "classified_ug"))
J["record_rules"] = rules

# ---- 2. counts by station and year (Table S2)
R0["year"] = R0.day.dt.year
T = R0.pivot_table(index=["name", "year"], columns="regime", values="day", aggfunc="size", fill_value=0).rename(columns={"": "undetermined", "ppb": "ppb_days", "ug": "ug_days"}).reset_index()
h = H[(H.t >= "2023-01-01") & (H.t < "2025-01-01")][["t", "name", "no2"]].sort_values(["name", "t"]).copy()
h["v"] = al.qc(h.no2.copy(), h.name); h["day"] = h.t.dt.normalize(); h = h.merge(R0[["name", "day", "regime"]], on=["name", "day"], how="left")
h["regime"] = h.regime.fillna("")
pdays = h[h.regime == "ppb"].groupby("name").day.nunique(); aff = sorted(pdays[pdays >= 7].index)
hv = h.dropna(subset=["v"]); hv["year"] = hv.t.dt.year
hc = hv[hv.name.isin(aff) & (hv.regime == "ppb")].groupby(["name", "year"]).size().rename("hours_corrected")
hm = h[h.name.isin(aff) & (h.regime == "") & h.v.notna()].groupby(["name", h.t.dt.year]).size().rename("hours_set_missing"); hm.index.names = ["name", "year"]
T = T.merge(hc.reset_index(), how="left").merge(hm.reset_index(), how="left").fillna(0).merge(st[["name", "agency"]])
T["affected_2023_24"] = T.name.isin(aff); T.to_csv(f"{OUT}/tableS2_unit_counts_station_year.csv", index=False)
t2 = T[T.year.isin([2023, 2024]) & T.affected_2023_24]
J["affected_stations"] = len(aff); J["affected_by_agency"] = T[T.affected_2023_24].groupby("agency").name.nunique().to_dict()
J["ppb_days_2023_24"] = int(t2.ppb_days.sum()); J["undetermined_days_affected_2023_24"] = int(t2.undetermined.sum())
J["hours_corrected_2023_24"] = int(t2.hours_corrected.sum()); J["hours_set_missing_2023_24"] = int(t2.hours_set_missing.sum())
J["hours_corrected_by_year"] = t2.groupby("year").hours_corrected.sum().astype(int).to_dict()

# ---- 3. independent validation: oriented steps vs never-affected reference (Figure 1b, Table S4)
s = H[(H.no2 > 0.5) & (H.no2 < 1000)].copy(); s["day"] = s.t.dt.normalize()
dd = s.groupby(["name", "day"]).no2.agg(["mean", "count"]).reset_index(); dd = dd[dd["count"] >= 18]
RAW = dd.pivot(index="day", columns="name", values="mean")
reg = U.pivot(index="day", columns="name", values="regime").reindex(RAW.index).fillna("")
ppb_all = (reg == "ppb").sum(); ref_st = [c for c in RAW.columns if ppb_all.get(c, 0) < 7 and (reg[c] != "").mean() > 0.5]
ref = np.log(RAW[ref_st]).median(axis=1); cor = RAW.where(reg != "ppb", RAW * 1.88)
def step(lr, d0, w=60):
    a = lr[(lr.index >= d0 - pd.Timedelta(days=w)) & (lr.index < d0)].dropna(); b = lr[(lr.index >= d0) & (lr.index < d0 + pd.Timedelta(days=w))].dropna()
    return b.mean() - a.mean() if len(a) >= 20 and len(b) >= 20 else np.nan
rows = []
for c in RAW.columns:
    v = reg[c]; v = v[v != ""]; ch = v.index[1:][v.values[1:] != v.values[:-1]]
    for d0 in ch:
        bf = v[v.index < d0].tail(30); af = v[v.index >= d0].head(30)
        if len(bf) == 30 and len(af) == 30 and bf.nunique() == 1 and af.nunique() == 1:
            sg = 1 if bf.iloc[0] == "ppb" else -1
            rows.append(dict(station=c, date=d0, direction=f"{bf.iloc[0]}->{af.iloc[0]}", raw=sg * step(np.log(RAW[c]) - ref, d0), corrected=sg * step(np.log(cor[c]) - ref, d0)))
ST = pd.DataFrame(rows).dropna(); ST.to_csv(f"{OUT}/tableS4_transition_steps.csv", index=False)
pl = []
for c in ref_st:
    lr = np.log(RAW[c]) - np.log(RAW[[x for x in ref_st if x != c]]).median(axis=1); pl += [step(lr, d0) for d0 in RAW.index[90:-90][::14]]
pl = np.array(pl); pl = pl[np.isfinite(pl)]
sl = ST.groupby("station")[["raw", "corrected"]].mean()
J["validation"] = dict(n_reference=len(ref_st), n_transitions=len(ST), n_stations=int(ST.station.nunique()),
    raw_median=float(ST.raw.median()), raw_iqr=list(ST.raw.quantile([.25, .75])), cor_median=float(ST.corrected.median()), cor_iqr=list(ST.corrected.quantile([.25, .75])),
    placebo_n=len(pl), placebo_median=float(np.median(pl)), placebo_iqr=list(np.percentile(pl, [25, 75])),
    p_raw_vs0=float(wilcoxon(ST.raw).pvalue), p_raw_vs_ln188=float(wilcoxon(ST.raw - np.log(1.88)).pvalue), p_cor_vs0=float(wilcoxon(ST.corrected).pvalue),
    station_median_raw=float(sl.raw.median()), station_median_cor=float(sl.corrected.median()),
    station_factor_p05_p95=list(np.exp(np.percentile(sl.raw, [5, 95]))), factor_from_median_step=float(np.exp(ST.raw.median())))

# ---- 4. seasonally aligned controls (Table S7)
LR = np.log(RAW).sub(ref, axis=0); sa = []
for c in aff:
    x = pd.DataFrame({"lr": LR[c], "reg": reg[c]}).dropna(); x = x[x.reg != ""]; x["m"] = x.index.month; x["y"] = x.index.year
    mm = x.groupby(["y", "m", "reg"]).lr.agg(["mean", "size"]).reset_index(); mm = mm[mm["size"] >= 15]
    for mo in range(1, 13):
        a = mm[(mm.m == mo) & (mm.reg == "ppb")]; b = mm[(mm.m == mo) & (mm.reg == "ug")]
        for _, ra in a.iterrows():
            for _, rb in b.iterrows():
                if abs(ra.y - rb.y) == 1: sa.append(dict(station=c, month=mo, y_ppb=ra.y, y_ug=rb.y, diff=rb["mean"] - ra["mean"]))
SA = pd.DataFrame(sa); SA.to_csv(f"{OUT}/tableS7_seasonal_aligned_steps.csv", index=False); sv = SA.groupby("station")["diff"].median()
pls = []
for c in ref_st:
    lr = np.log(RAW[c]) - np.log(RAW[[x for x in ref_st if x != c]]).median(axis=1); x = pd.DataFrame({"lr": lr}).dropna(); x["m"] = x.index.month; x["y"] = x.index.year
    mm = x.groupby(["y", "m"]).lr.agg(["mean", "size"]).reset_index(); mm = mm[mm["size"] >= 15]
    for mo in range(1, 13):
        q = mm[mm.m == mo].set_index("y")["mean"]
        for y in q.index:
            if y + 1 in q.index: pls.append(q[y + 1] - q[y])
J["seasonal"] = dict(pairs=len(SA), stations=int(SA.station.nunique()), median=float(SA["diff"].median()), iqr=list(SA["diff"].quantile([.25, .75])),
    station_median=float(sv.median()), p_vs0=float(wilcoxon(sv).pvalue), p_vs_ln188=float(wilcoxon(sv - np.log(1.88)).pvalue),
    placebo_n=len(pls), placebo_median=float(np.median(pls)), placebo_iqr=list(np.percentile(pls, [25, 75])))

# ---- 5. trend, aggregation, correction-factor bounds and threshold sensitivity (Table S3)
J["trend"] = al.trend(H, R0)
J["trend_vs_k"] = {str(k): al.trend(H, R0, k=k)["cor_median_station_change"] for k in (1.0, 1.53, 1.70, 1.85, 1.88, 2.0, 2.32)}
rows = []
grid = [(0.05, 0.03, 0.8, 7)] + [(t, 0.03, 0.8, 7) for t in (0.03, 0.08, 0.10)] + [(0.05, mg, 0.8, 7) for mg in (0.01, 0.05)] + [(0.05, 0.03, a, 7) for a in (0.7, 0.9)] + [(0.05, 0.03, 0.8, g) for g in (0, 30)]
for TOL, MAR, AG, GP in grid:
    Rr = al.run_audit(H, TOL, MAR, AG, GP)
    for amin in ((1, 7, 30) if (TOL, MAR, AG, GP) == (0.05, 0.03, 0.8, 7) else (7,)):
        t = al.trend(H, Rr, amin=amin); rr = Rr[(Rr.day.dt.year >= 2023) & (Rr.day.dt.year <= 2024)]
        regr = Rr.pivot(index="day", columns="name", values="regime").reindex(RAW.index).fillna(""); co = RAW.where(regr != "ppb", RAW * 1.88)
        stp = []
        for c in RAW.columns:
            v = regr[c]; v = v[v != ""]; ch = v.index[1:][v.values[1:] != v.values[:-1]]
            for d0 in ch:
                bf = v[v.index < d0].tail(30); af = v[v.index >= d0].head(30)
                if len(bf) == 30 and len(af) == 30 and bf.nunique() == 1 and af.nunique() == 1:
                    sg = 1 if bf.iloc[0] == "ppb" else -1; stp.append((sg * step(np.log(RAW[c]) - ref, d0), sg * step(np.log(co[c]) - ref, d0)))
        stp = np.array([x for x in stp if np.isfinite(x[0])])
        rows.append(dict(TOL=TOL, MARGIN=MAR, AGREE=AG, GAP_days=GP, affected_min_days=amin, affected_stations=t["affected"],
                         ppb_days_2023_24=int((rr.regime == "ppb").sum()), undetermined_days_2023_24=int((rr.regime == "").sum()),
                         raw_change_pct=round(t["raw_median_station_change"], 1), corrected_change_pct=round(t["cor_median_station_change"], 1), corrected_n_up=t["cor_n_up"],
                         transitions=len(stp), raw_step_median=round(float(np.median(stp[:, 0])), 3), corrected_step_median=round(float(np.median(stp[:, 1])), 3)))
pd.DataFrame(rows).to_csv(f"{OUT}/tableS3_threshold_sensitivity.csv", index=False)

# ---- 6. archives and timestamps (Table S5; R1.9)
NS = pd.read_csv(f"{A}/india_raw/stations.csv"); nd = NS[NS.state_code == "DL"].drop_duplicates("station_code")
def hourly15(code):
    f = glob.glob(f"{A}/india_raw/*/{code}.csv")[0]
    d = pd.read_csv(f, usecols=lambda c: c in ("timestamp", "no2")); d["t"] = pd.to_datetime(d.timestamp, errors="coerce")
    d = d[(d.t >= "2023-01-01") & (d.t < "2025-01-01")].set_index("t")[["no2"]].apply(pd.to_numeric, errors="coerce")
    g = d.resample("h"); x = g.mean(); x[g.count() < 3] = np.nan; return x.no2
rows = []
for _, r in st.iterrows():
    dk = np.hypot((nd.latitude - r.lat) * 111, (nd.longitude - r.lon) * 111 * np.cos(np.radians(28.6))); j = dk.idxmin()
    if dk[j] > 0.5: continue
    a = hourly15(nd.station_code[j]); b = H[(H.name == r["name"]) & (H.t >= "2023-01-01") & (H.t < "2025-01-01")].set_index("t").no2
    mm_ = pd.concat([a.rename("x15"), b.rename("xh")], axis=1, join="inner").dropna(); dif = mm_.x15 - mm_.xh
    rows.append(dict(name=r["name"], national_code=nd.station_code[j], dist_km=round(dk[j], 2), n_matched=len(mm_), mean_diff=dif.mean(), median_abs_diff=dif.abs().median(),
                     p95_abs_diff=dif.abs().quantile(.95), share_within_0p01=(dif.abs() < 0.01).mean(),
                     corr_lag_m1=a.corr(b.shift(-1, freq="h")), corr_lag0=a.corr(b), corr_lag_p1=a.corr(b.shift(1, freq="h"))))
pd.DataFrame(rows).to_csv(f"{OUT}/tableS5_archive_match.csv", index=False)
sr = []
for _, r in st.iterrows():
    for y in (2023, 2024):
        b = pd.read_csv(f"{A}/cpcb_raw/{y}/{r.file}", usecols=["Timestamp", "SR (W/mt2)"]); b["t"] = pd.to_datetime(b.Timestamp); b["sr"] = pd.to_numeric(b["SR (W/mt2)"], errors="coerce"); sr.append(b[["t", "sr"]])
sr = pd.concat(sr); sr = sr[(sr.sr >= 0) & (sr.sr < 1400)]; prof = sr.groupby(sr.t.dt.hour).sr.mean()
def toa(ts, lat=28.6, lon=77.2):
    doy = ts.dayofyear.values; hr = ts.hour.values + ts.minute.values / 60; g = 2 * np.pi / 365 * (doy - 1 + (hr - 5.5 - 12) / 24)
    decl = 0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    ha = np.radians(((hr - 5.5) * 60 + eqt + 4 * lon) / 4 - 180); la = np.radians(lat)
    return np.clip(1361 * (np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)), 0, None)
mins = pd.date_range("2023-01-01", "2024-12-31 23:59", freq="5min"); I = pd.Series(toa(mins), index=mins)
start = I.groupby(mins.hour).mean(); end = I.groupby(((mins - pd.Timedelta(minutes=1)).hour + 1) % 24).mean()
J["timestamp"] = dict(sr_peak_label=int(prof.idxmax()), corr_start=float(np.corrcoef(prof.values, start.reindex(prof.index).values)[0, 1]),
                      corr_end=float(np.corrcoef(prof.values, end.reindex(prof.index).values)[0, 1]), sr_11=float(prof[11]), sr_12=float(prof[12]), sr_13=float(prof[13]))

# ---- 7. national statistics (R1.3, R2.4)
N = pd.read_parquet(f"{A}/rerun/units_national_daily.parquet"); N["year"] = N.day.dt.year; det = N[N.regime != ""]
rng = np.random.default_rng(0); prev = []
for y, g in det.groupby("year"):
    s_ = g.groupby("code").regime.agg(n="size", p=lambda x: (x == "ppb").sum()); bs = []
    for _ in range(1000):
        i = rng.integers(0, len(s_), len(s_)); bs.append(s_.p.values[i].sum() / s_.n.values[i].sum())
    prev.append(dict(year=y, stations=len(s_), share=s_.p.sum() / s_.n.sum(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
PV = pd.DataFrame(prev); PV.to_csv(f"{OUT}/national_prevalence.csv", index=False)
Rn = pd.read_csv(f"{A}/rerun/units_transitions.csv", parse_dates=["date"]); PLn = pd.read_csv(f"{A}/rerun/units_placebo.csv")
Rn["d"] = Rn.step_no2 - Rn.step_nox; PLn["d"] = PLn.step_no2 - PLn.step_nox; Rn["year"] = Rn.date.dt.year
p95 = np.percentile(np.abs(PLn.d), 95); thr = np.log(1.3); rs = Rn.groupby("code").d.median(); ps = PLn.groupby("code").d.median()
nat = dict(stations=int(N.code.nunique()), station_days=len(N), classified=len(det), transitions=len(Rn), transition_stations=int(Rn.code.nunique()),
           signed_median=float(Rn.d.median()), signed_iqr=list(Rn.d.quantile([.25, .75])), share_positive=float((Rn.d > 0).mean()),
           placebo_n=len(PLn), placebo_stations=int(PLn.code.nunique()), placebo_median=float(PLn.d.median()), placebo_iqr=list(PLn.d.quantile([.25, .75])),
           placebo_abs_p95=float(p95), share_beyond_p95=float((Rn.d.abs() > p95).mean()), share_abs_gt30=float((Rn.d.abs() > thr).mean()),
           placebo_share_abs_gt30=float((PLn.d.abs() > thr).mean()), share_up_gt30=float((Rn.d > thr).mean()), share_down_gt30=float((Rn.d < -thr).mean()),
           mw_abs_p=float(mannwhitneyu(rs.abs(), ps.abs(), alternative="greater").pvalue), mw_signed_p=float(mannwhitneyu(rs, ps, alternative="greater").pvalue),
           share_A=float(((Rn.step_no2 - np.log(1.88)).abs() < 0.25).mean()), share_B=float(((Rn.step_no2.abs() < 0.25) & (Rn.step_nox.abs() > 0.3)).mean()))
rng = np.random.default_rng(3)
for name, key in (("station", "code"), ("state", "state"), ("state_year", ["state", "year"])):
    g = Rn.groupby(key).indices; ks = list(g); med = []; sh = []
    for _ in range(2000):
        ix = np.concatenate([g[ks[i]] for i in rng.integers(0, len(ks), len(ks))]); x = Rn.d.values[ix]; med.append(np.median(x)); sh.append(np.mean(np.abs(x) > p95))
    nat[f"cluster_{name}"] = dict(clusters=len(ks), median_ci=list(np.percentile(med, [2.5, 97.5])), share_beyond_ci=list(np.percentile(sh, [2.5, 97.5])))
J["national"] = nat
json.dump(J, open(f"{OUT}/audit_numbers.json", "w"), indent=1, default=float)
print(json.dumps(J, indent=1, default=float)[:3000])
