# National unit audit (15-min archive, 2019-2024): daily NO2-channel unit regime for every station with NO, NO2, NOx.
import zipfile, pandas as pd, numpy as np, sys
sys.path.insert(0, "./src"); from units import classify_records, daily_regime
import glob, os
R = "./data/india_raw"; meta = pd.read_csv(f"{R}/stations.csv").drop_duplicates("station_code").set_index("station_code")
daily = []
for nm in sorted(glob.glob(f"{R}/*/*.csv")):
    code = os.path.basename(nm)[:-4]
    nm_state = nm.split("/")[-2]
    try: d = pd.read_csv(nm, usecols=lambda c: c in ("timestamp", "no2", "no", "nox"))
    except Exception: continue
    if not {"no2", "no", "nox"} <= set(d.columns): continue
    d["t"] = pd.to_datetime(d.timestamp, errors="coerce"); d = d[(d.t >= "2019-01-01") & (d.t < "2025-01-01")].dropna(subset=["t"])
    if len(d) < 5000: continue
    for c in ("no2", "no", "nox"): d[c] = pd.to_numeric(d[c], errors="coerce")
    lab = classify_records(d.no.values, d.no2.values, d.nox.values)
    reg = daily_regime(d.t, lab, minh=48)
    daily.append(pd.DataFrame({"code": code, "state": nm_state, "city": meta.city.get(code), "day": reg.index, "regime": reg.values}))
A = pd.concat(daily); A.to_parquet("./data/rerun/units_national_daily.parquet")
A["year"] = A.day.dt.year; det = A[A.regime != ""]
print("stations:", A.code.nunique(), "| station-days:", len(A), "| determined:", len(det))
y = det.groupby("year").agg(days=("regime", "size"), ppb_share=("regime", lambda s: (s == "ppb").mean()))
st = det.groupby(["year", "code"]).regime.apply(lambda s: (s == "ppb").mean()).reset_index()
y["stations"] = st.groupby("year").code.nunique(); y["stations_any_ppb"] = st[st.regime > 0.05].groupby("year").code.nunique()
y["stations_mostly_ppb"] = st[st.regime > 0.5].groupby("year").code.nunique()
print(y.round(3).to_string())
ever = det.groupby("code").regime.apply(lambda s: (s == "ppb").sum()); print("stations with >=30 ppb days in 2019-2024:", int((ever >= 30).sum()), "of", det.code.nunique())
s2 = det[det.year.isin([2023, 2024])].groupby("state").agg(stations=("code", "nunique"), ppb_share=("regime", lambda s: (s == "ppb").mean())).sort_values("ppb_share", ascending=False)
print(s2.round(3).head(15).to_string())
