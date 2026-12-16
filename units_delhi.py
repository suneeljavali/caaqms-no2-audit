# Apply the unit classifier to all Delhi stations (hourly archive), 2021-2025
import pandas as pd, numpy as np, os, sys
sys.path.insert(0, "./src"); from units import classify_records, daily_regime
D = "./data"; st = pd.read_csv(f"{D}/stations.csv"); out = []
for _, r in st.iterrows():
    df = pd.concat([pd.read_csv(f"{D}/cpcb_raw/{y}/{r.file}") for y in range(2021, 2026) if os.path.exists(f"{D}/cpcb_raw/{y}/{r.file}")], ignore_index=True)
    t = pd.to_datetime(df.Timestamp); f = lambda c: pd.to_numeric(df[c], errors="coerce").values
    lab = classify_records(f("NO (µg/m³)"), f("NO2 (µg/m³)"), f("NOx (ppb)"))
    reg = daily_regime(t, lab, minh=12)
    out.append(pd.DataFrame({"name": r["name"], "day": reg.index, "regime": reg.values}))
    yr = reg.index.year; s = pd.crosstab(yr, reg.values)
    print(f"{r['name'][:28]:28s}", " ".join(f"{y}:{int(s.loc[y].get('ppb',0)):3d}p/{int(s.loc[y].get('ug',0)):3d}u/{int(s.loc[y].get('',0)):3d}?" for y in s.index))
pd.concat(out).to_csv(f"{D}/units_delhi_daily.csv", index=False)
