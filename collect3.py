# Aggregate eval3 outputs across cities, data variants and settings into tidy tables for the paper.
import json, os, glob, pandas as pd, numpy as np
O = "./data/out"; R = "./results"; os.makedirs(R, exist_ok=True)
CITIES = ["delhi", "mumbai", "hyderabad", "bengaluru", "chennai", "kolkata"]
SET = {"dev": "Within 2023", "within2024": "Within 2024", "final": "2023→2024", "final_spatial": "2023→2024 spatial blocks",
       "final_buf5": "2023→2024 5-km buffer", "final_elig23": "2023→2024 eligibility 2023"}
VAR = {"unit": "corrected", "raw": "raw", "unitTO": "corrected, training-only", "clean": "stable stations"}
mets, cons, strata, meta = [], [], [], []
for c in CITIES:
    for v, vl in VAR.items():
        d = f"{O}/{c}_{v}"
        for tag, sl in SET.items():
            f = f"{d}/eval3_{tag}.json"
            if not os.path.exists(f): continue
            J = json.load(open(f)); M = pd.read_csv(f"{d}/eval3_metrics_{tag}.csv")
            M.insert(0, "setting", sl); M.insert(0, "variant", vl); M.insert(0, "city", c.capitalize()); mets.append(M)
            for x in J["contrasts"]:
                cons.append(dict(city=c.capitalize(), variant=vl, setting=sl, contrast=x["contrast"], label=x["label"], dRMSE=x["dRMSE"],
                                 ci_station_night=x["ci_station_night"], ci_station=x["ci_station"], ci_week=x["ci_week"], ci_station_x_week=x["ci_station_x_week"],
                                 stations_worse=x["stations_worse"], stations_better=x["stations_better"], station_d_median=x["station_d_median"],
                                 station_d_q25=x["station_d_q25"], station_d_q75=x["station_d_q75"]))
            for x in J.get("strata", []): strata.append(dict(city=c.capitalize(), variant=vl, setting=sl, **{k: (str(v_) if isinstance(v_, list) else v_) for k, v_ in x.items()}))
            meta.append(dict(city=c.capitalize(), variant=vl, setting=sl, n_stations=J["n_stations"], n_night_all=J["n_night_all"], n_night_common=J["n_night_common"],
                             n_station_nights=J["n_station_nights_common"], nn_train_km_median=J["nn_train_km"]["median"], nn_train_km_min=J["nn_train_km"]["min"],
                             **{"cov_" + k: v_ for k, v_ in J["coverage_night"].items()}))
MET = pd.concat(mets); MET.to_csv(f"{R}/all_metrics.csv", index=False)
CON = pd.DataFrame(cons)
for k in ("ci_station_night", "ci_station", "ci_week", "ci_station_x_week"):
    CON[k + "_lo"] = CON[k].str[0]; CON[k + "_hi"] = CON[k].str[1]; CON = CON.drop(columns=k)
CON.to_csv(f"{R}/all_contrasts.csv", index=False)
pd.DataFrame(strata).to_csv(f"{R}/all_strata.csv", index=False); pd.DataFrame(meta).to_csv(f"{R}/all_meta.csv", index=False)
print(len(MET), len(CON), len(strata), len(meta))
