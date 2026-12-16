# Extract every number quoted in the revised manuscript and response letter into results/numbers.json.
import json, pandas as pd, numpy as np, os, glob
R = "./results"; O = "./data/out"
MET = pd.read_csv(f"{R}/all_metrics.csv"); CON = pd.read_csv(f"{R}/all_contrasts.csv"); META = pd.read_csv(f"{R}/all_meta.csv")
ST = pd.read_csv(f"{R}/all_strata.csv"); FS = pd.read_csv(f"{R}/fold_schemes_identical_hours.csv")
AUD = json.load(open(f"{R}/audit/audit_numbers.json"))
CITIES = ["Delhi", "Mumbai", "Hyderabad", "Bengaluru", "Chennai", "Kolkata"]; SETS = ["Within 2023", "Within 2024", "2023→2024"]
N = {"audit": AUD}
def m(city, var, sett, model, col="RMSE"):
    q = MET[(MET.city == city) & (MET.variant == var) & (MET.setting == sett) & (MET.model == model)]
    return float(q[col].iloc[0]) if len(q) else None
def con(city, var, sett, c):
    q = CON[(CON.city == city) & (CON.variant == var) & (CON.setting == sett) & (CON.contrast == c)]
    return q.iloc[0].to_dict() if len(q) else None
# --- satellite block across 18 tests (corrected and raw), matched constraints and first-submission pairing
for var in ("corrected", "raw"):
    for cn, key in (("ours_nonet - ml_plain_mono_nonet", "matched"), ("ours_nonet - ml_plain_nonet", "orig")):
        xs = [con(c, var, s, cn) for c in CITIES for s in SETS]; xs = [x for x in xs if x]
        N[f"sat_{key}_{var}"] = dict(n=len(xs), worse=sum(x["dRMSE"] > 0 for x in xs), sig_worse=sum(x["ci_station_lo"] > 0 for x in xs),
            sig_better=sum(x["ci_station_hi"] < 0 for x in xs), sig_worse_sn=sum(x["ci_station_night_lo"] > 0 for x in xs), sig_better_sn=sum(x["ci_station_night_hi"] < 0 for x in xs),
            sig_worse_wk=sum(x["ci_week_lo"] > 0 for x in xs), sig_better_wk=sum(x["ci_week_hi"] < 0 for x in xs),
            sig_worse_sxw=sum(x["ci_station_x_week_lo"] > 0 for x in xs), sig_better_sxw=sum(x["ci_station_x_week_hi"] < 0 for x in xs),
            min=min(x["dRMSE"] for x in xs), max=max(x["dRMSE"] for x in xs),
            better_list=[f'{x["city"]}, {x["setting"]}' for x in xs if x["dRMSE"] < 0])
# --- snapshot bias across 18 tests
for var in ("corrected", "raw"):
    b = [(c, s, m(c, var, s, "snapshot", "Bias")) for c in CITIES for s in SETS if m(c, var, s, "snapshot", "Bias") is not None]
    N[f"snap_{var}"] = dict(n=len(b), neg=sum(x[2] < 0 for x in b), min=min(x[2] for x in b), pos=[f"{c}, {s}" for c, s, v in b if v >= 0],
                            ranges={c: [round(min(v for cc, s, v in b if cc == c), 1), round(max(v for cc, s, v in b if cc == c), 1)] for c in CITIES})
# --- best R2 per city (all settings, corrected, gridded+network excluding references?), confirmatory table
for var in ("corrected", "raw"):
    q = MET[(MET.variant == var) & MET.setting.isin(SETS) & ~MET.model.isin(["netmean_ref", "nn_ref", "clim_ref"])]
    best = q.loc[q.groupby("city").R2.idxmax()]
    N[f"bestR2_{var}"] = {r.city: dict(R2=r.R2, model=r.model, setting=r.setting) for r in best.itertuples()}
    q2 = MET[(MET.variant == var) & MET.setting.isin(SETS)]
    best2 = q2.loc[q2.groupby("city").R2.idxmax()]
    N[f"bestR2_incl_ref_{var}"] = {r.city: dict(R2=r.R2, model=r.model, setting=r.setting) for r in best2.itertuples()}
conf = MET[(MET.variant == "corrected") & (MET.setting == "2023→2024")]
N["conf_best"] = {c: conf[conf.city == c].sort_values("RMSE").iloc[0][["model", "RMSE", "R2"]].to_dict() for c in CITIES}
N["conf_best_gridded"] = {c: conf[(conf.city == c) & (conf.setting_info == "gridded")].sort_values("RMSE").iloc[0][["model", "RMSE", "R2"]].to_dict() for c in CITIES}
N["conf_best_network"] = {c: conf[(conf.city == c) & (conf.setting_info == "network")].sort_values("RMSE").iloc[0][["model", "RMSE", "R2"]].to_dict() for c in CITIES}
N["delhi_conf"] = {mm: dict(RMSE=m("Delhi", "corrected", "2023→2024", mm), R2=m("Delhi", "corrected", "2023→2024", mm, "R2"), Bias=m("Delhi", "corrected", "2023→2024", mm, "Bias"),
                            site=m("Delhi", "corrected", "2023→2024", mm, "site_rmse_hourw"), temp=m("Delhi", "corrected", "2023→2024", mm, "temporal_rmse"),
                            share=m("Delhi", "corrected", "2023→2024", mm, "site_share_sq"), site_sw=m("Delhi", "corrected", "2023→2024", mm, "site_rmse_stationw"))
                  for mm in conf[conf.city == "Delhi"].model}
# --- three-way (raw / corrected / stable) and training-only
tw = []
for c in CITIES:
    for var in ("raw", "corrected", "corrected, training-only", "stable stations"):
        if m(c, var, "2023→2024", "ml_plain_nonet") is None: continue
        x = con(c, var, "2023→2024", "ours_nonet - ml_plain_mono_nonet")
        tw.append(dict(city=c, variant=var, n_st=int(META[(META.city == c) & (META.variant == var) & (META.setting == "2023→2024")].n_stations.iloc[0]),
                       RMSE=m(c, var, "2023→2024", "ml_plain_nonet"), R2=m(c, var, "2023→2024", "ml_plain_nonet", "R2"), Bias=m(c, var, "2023→2024", "ml_plain_nonet", "Bias"),
                       snap_bias=m(c, var, "2023→2024", "snapshot", "Bias"), net_R2=m(c, var, "2023→2024", "netmean_ref", "R2"),
                       sat=x["dRMSE"] if x else None, sat_lo=x["ci_station_lo"] if x else None, sat_hi=x["ci_station_hi"] if x else None))
pd.DataFrame(tw).to_csv(f"{R}/three_way.csv", index=False); N["three_way"] = tw
# --- smearing factors
sm = pd.concat([pd.read_csv(f) for f in glob.glob(f"{O}/*/smear_*.csv")]); N["smear"] = dict(min=float(sm.smear.min()), max=float(sm.smear.max()), median=float(sm.smear.median()), n=len(sm))
# --- coverage by estimator (confirmatory, corrected)
cov = META[(META.variant == "corrected") & (META.setting == "2023→2024")]
N["coverage"] = {r.city: {k[4:]: v for k, v in r._asdict().items() if k.startswith("cov_")} for r in cov.itertuples()}
N["nn_km"] = {f"{r.city}|{r.setting}": r.nn_train_km_median for r in META[META.variant == "corrected"].itertuples()}
json.dump(N, open(f"{R}/numbers.json", "w"), indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
print(json.dumps({k: N[k] for k in ("sat_matched_corrected", "sat_orig_corrected", "sat_matched_raw", "snap_corrected", "snap_raw", "bestR2_corrected", "smear")}, indent=1, default=str))
