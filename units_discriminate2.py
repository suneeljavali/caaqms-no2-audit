# Discriminate mislabelling hypotheses at every national regime transition (ppb <-> ug, stable 30-day runs on both sides):
#  A: NO, NO2 reported in ppb under a ug/m3 label  -> log NO2 steps by ~ln(1.88)=0.63, log NOx flat
#  B: NOx reported as the ug/m3 sum under a ppb label -> log NO2 flat, log NOx steps
import glob, pandas as pd, numpy as np, json
R = "./data/india_raw"
FILES = {f.split("/")[-1][:-4]: f for f in glob.glob(f"{R}/*/*.csv")}
U = pd.read_parquet("./data/rerun/units_national_daily.parquet")
rows = []
for code, g in U.groupby("code"):
    v = g.set_index("day").regime; v = v[v != ""]
    if v.nunique() < 2: continue
    ch = v.index[1:][v.values[1:] != v.values[:-1]]; keep = []
    for d0 in ch:
        b = v[v.index < d0].tail(30); a = v[v.index >= d0].head(30)
        if len(b) == 30 and len(a) == 30 and b.nunique() == 1 and a.nunique() == 1 and b.iloc[0] != a.iloc[0]: keep.append((d0, b.iloc[0], a.iloc[0]))
    if not keep: continue
    nm = FILES[code]
    d = pd.read_csv(nm, usecols=lambda c: c in ("timestamp", "no2", "nox", "no")); d["t"] = pd.to_datetime(d.timestamp, errors="coerce")
    for c in ("no2", "nox", "no"): d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[(d.no2 > 0.5) & (d.nox > 0.5)]; dd = d.groupby(d.t.dt.normalize())[["no2", "nox"]].mean()
    for d0, frm, to in keep:
        b = dd[(dd.index >= d0 - pd.Timedelta(days=30)) & (dd.index < d0)]; a = dd[(dd.index >= d0) & (dd.index < d0 + pd.Timedelta(days=30))]
        if len(a) < 15 or len(b) < 15: continue
        sgn = 1 if frm == "ppb" else -1          # orient every step as ppb -> ug
        rows.append(dict(code=code, state=g.state.iloc[0], date=d0, step_no2=sgn * (np.log(a.no2).mean() - np.log(b.no2).mean()), step_nox=sgn * (np.log(a.nox).mean() - np.log(b.nox).mean())))
R = pd.DataFrame(rows); R.to_csv("./data/rerun/units_transitions.csv", index=False)
A = (R.step_no2 - np.log(1.88)).abs() < 0.25; B = (R.step_no2.abs() < 0.25) & (R.step_nox.abs() > 0.3)
res = dict(transitions=len(R), stations=int(R.code.nunique()), median_step_no2=float(R.step_no2.median()), median_step_nox=float(R.step_nox.median()),
           share_consistent_A=float(A.mean()), share_consistent_B=float(B.mean()), share_neither=float((~A & ~B).mean()))
json.dump(res, open("./data/rerun/units_transitions_summary.json", "w"), indent=1)
print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}, indent=1))
print(R[["step_no2", "step_nox"]].describe().round(3))

# ---- placebo: random dates at stations whose regime never changes; relative step d = step_no2 - step_nox
rng = np.random.default_rng(0); pl = []
stable = [c for c, g in U.groupby("code") if (g.regime[g.regime != ""].nunique() == 1) and (g.regime != "").sum() > 400]
for code in rng.choice(stable, min(120, len(stable)), replace=False):
    nm = FILES[code]
    d = pd.read_csv(nm, usecols=lambda c: c in ("timestamp", "no2", "nox")); d["t"] = pd.to_datetime(d.timestamp, errors="coerce")
    for c in ("no2", "nox"): d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d[(d.no2 > 0.5) & (d.nox > 0.5) & (d.t >= "2019-01-01") & (d.t < "2025-01-01")]; dd = d.groupby(d.t.dt.normalize())[["no2", "nox"]].mean()
    if len(dd) < 200: continue
    for d0 in rng.choice(dd.index[45:-45], 2, replace=False):
        b = dd[(dd.index >= d0 - pd.Timedelta(days=30)) & (dd.index < d0)]; a = dd[(dd.index >= d0) & (dd.index < d0 + pd.Timedelta(days=30))]
        if len(a) >= 15 and len(b) >= 15:
            pl.append(dict(code=code, step_no2=np.log(a.no2).mean() - np.log(b.no2).mean(), step_nox=np.log(a.nox).mean() - np.log(b.nox).mean()))
PL = pd.DataFrame(pl); PL.to_csv("./data/rerun/units_placebo.csv", index=False)
R["d"] = R.step_no2 - R.step_nox; PL["d"] = PL.step_no2 - PL.step_nox
from scipy.stats import mannwhitneyu
# station-level: one value (median d) per station to avoid pseudo-replication
rs = R.groupby("code").d.median(); ps = PL.groupby("code").d.median()
res.update(dict(rel_step_median=float(R.d.median()), placebo_rel_step_median=float(PL.d.median()), placebo_abs_p95=float(np.percentile(np.abs(PL.d), 95)),
                share_rel_step_beyond_placebo95=float((np.abs(R.d) > np.percentile(np.abs(PL.d), 95)).mean()),
                station_level_p=float(mannwhitneyu(rs.abs(), ps.abs(), alternative="greater").pvalue), n_station_transition=len(rs), n_station_placebo=len(ps)))
json.dump(res, open("./data/rerun/units_transitions_summary.json", "w"), indent=1)
print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}, indent=1))
