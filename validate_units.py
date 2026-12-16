# Independent validation of the unit correction (does not use NOx): step test at every unit-transition date,
# comparing each affected station with the median of never-affected Delhi stations, before vs after correction.
import pandas as pd, numpy as np, os, json
D = "./data"; st = pd.read_csv(f"{D}/stations.csv")
U = pd.read_csv(f"{D}/units_delhi_daily.csv", parse_dates=["day"], keep_default_na=False)
daily = {}
for _, r in st.iterrows():
    df = pd.concat([pd.read_csv(f"{D}/cpcb_raw/{y}/{r.file}") for y in range(2021, 2026) if os.path.exists(f"{D}/cpcb_raw/{y}/{r.file}")], ignore_index=True)
    s = pd.Series(pd.to_numeric(df["NO2 (µg/m³)"], errors="coerce").values, index=pd.to_datetime(df.Timestamp))
    s = s[(s > 0.5) & (s < 1000)]; d = s.groupby(s.index.normalize()).agg(["mean", "count"]); daily[r["name"]] = d["mean"][d["count"] >= 18]
raw = pd.DataFrame(daily)
reg = U.pivot(index="day", columns="name", values="regime").reindex(raw.index).fillna("")
ppb_days = (reg == "ppb").sum()
ref_st = [c for c in raw.columns if ppb_days.get(c, 0) < 7 and (reg[c] != "").mean() > 0.5]
cor = raw.where(reg != "ppb", raw * 1.88)
ref = np.log(raw[ref_st]).median(1)                    # reference: never-affected stations (uncorrected = correct)
def steps(frame, stations, dates_by_station, W=60):
    out = []
    for c in stations:
        lr = np.log(frame[c]) - ref
        for d0 in dates_by_station[c]:
            a = lr[(lr.index >= d0 - pd.Timedelta(days=W)) & (lr.index < d0)].dropna(); b = lr[(lr.index >= d0) & (lr.index < d0 + pd.Timedelta(days=W))].dropna()
            if len(a) >= 20 and len(b) >= 20: out.append(dict(station=c, date=d0, step=b.mean() - a.mean()))
    return pd.DataFrame(out)
trans = {}
for c in raw.columns:
    v = reg[c]; v = v[v != ""]; ch = v.index[1:][v.values[1:] != v.values[:-1]]
    # keep transitions between runs of >= 30 days
    keep = []
    for d0 in ch:
        before = v[(v.index < d0)].tail(30); after = v[(v.index >= d0)].head(30)
        if len(before) == 30 and len(after) == 30 and before.nunique() == 1 and after.nunique() == 1: keep.append(d0)
    trans[c] = keep
aff = [c for c in raw.columns if trans[c]]
S_raw = steps(raw, aff, trans); S_cor = steps(cor, aff, trans)
rng = np.random.default_rng(0); placebo_dates = {c: list(pd.to_datetime(rng.choice(raw.index[90:-90], 4, replace=False))) for c in ref_st}
ref_loo = {}
S_pl = []
for c in ref_st:                                            # placebo: leave-one-out reference
    others = [x for x in ref_st if x != c]; rr = np.log(raw[others]).median(1); lr = np.log(raw[c]) - rr
    for d0 in placebo_dates[c]:
        a = lr[(lr.index >= d0 - pd.Timedelta(days=60)) & (lr.index < d0)].dropna(); b = lr[(lr.index >= d0) & (lr.index < d0 + pd.Timedelta(days=60))].dropna()
        if len(a) >= 20 and len(b) >= 20: S_pl.append(b.mean() - a.mean())
S_pl = np.array(S_pl)
res = dict(n_reference_stations=len(ref_st), n_transitions=len(S_raw), n_affected_stations_with_transitions=len(aff),
           raw_abs_step_median=float(S_raw.step.abs().median()), corrected_abs_step_median=float(S_cor.step.abs().median()),
           placebo_abs_step_median=float(np.median(np.abs(S_pl))), placebo_abs_step_p95=float(np.percentile(np.abs(S_pl), 95)),
           corrected_within_placebo95=float((S_cor.step.abs() <= np.percentile(np.abs(S_pl), 95)).mean()),
           raw_within_placebo95=float((S_raw.step.abs() <= np.percentile(np.abs(S_pl), 95)).mean()), expected_unit_step=float(np.log(1.88)))
json.dump(res, open(f"{D}/unit_validation.json", "w"), indent=1)
S_raw.assign(step_corrected=S_cor.step.values).to_csv(f"{D}/unit_validation_steps.csv", index=False)
print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}, indent=1))
# annual level relative to reference, raw vs corrected, for affected stations
lv = pd.DataFrame({y: (np.log(cor[aff]) .sub(ref, axis=0))[cor.index.year == y].mean() for y in range(2021, 2026)})
lr = pd.DataFrame({y: (np.log(raw[aff]).sub(ref, axis=0))[raw.index.year == y].mean() for y in range(2021, 2026)})
print("median log-ratio to reference by year  raw:", lr.median().round(2).to_dict(), " corrected:", lv.median().round(2).to_dict())
