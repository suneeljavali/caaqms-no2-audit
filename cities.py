# City configurations: stations with >=60% hourly NO2 coverage in 2023-24, and a 2.0 x 1.75 deg analysis window
import pandas as pd, numpy as np, json, os
R = "./data/india_raw"; OUT = "./data/cities"
C = pd.read_csv(f"{R}/coverage_2023_24.csv"); C = C[C.no2_cov_h > 0.6]
GROUPS = {
    "mumbai":    lambda c: c.city.isin(["Mumbai", "Navi Mumbai", "Mira-Bhayandar"]),
    "hyderabad": lambda c: c.city.isin(["Hyderabad"]),
    "chennai":   lambda c: c.city.isin(["Chennai"]),
    "kolkata":   lambda c: c.city.isin(["Kolkata", "Howrah"]),
    "bengaluru": lambda c: c.city.fillna("").str.contains("Bangalore|Bengaluru"),
}
for name, sel in GROUPS.items():
    s = C[sel(C)].copy().reset_index(drop=True)
    lat0 = round(s.lat.mean() * 4) / 4; lon0 = round(s.lon.mean() * 4) / 4
    box = [lon0 - 1.0, lat0 - 0.875, lon0 + 1.0, lat0 + 0.875]            # W,S,E,N  (57 x 50 TROPOMI pixels at 0.035 deg)
    over = int(round(13.5 - s.lon.mean() / 15))                            # TROPOMI overpass hour (UTC)
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    s.rename(columns={"code": "id"}).assign(name=s.code, file=s.state + "/" + s.code + ".csv").to_csv(f"{OUT}/{name}/stations.csv", index=False)
    json.dump(dict(city=name, box=box, overpass_utc=over, n_stations=len(s), source="india15"), open(f"{OUT}/{name}/config.json", "w"))
    inbox = ((s.lon > box[0] + 0.1) & (s.lon < box[2] - 0.1) & (s.lat > box[1] + 0.1) & (s.lat < box[3] - 0.1)).all()
    print(name, len(s), "stations; box", box, "overpass", over, "UTC; all inside:", inbox)
