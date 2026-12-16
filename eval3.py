# Evaluation for the revision: common-sample metrics with formulas stated in the paper, coverage by estimator,
# exact RMSE decomposition, paired contrasts with four resampling schemes, per-station variability, stratified
# satellite effects and diurnal curves. Usage: eval3.py <preds parquet> <tag>   (AQ_OUT = run folder)
import numpy as np, pandas as pd, json, os, sys
D = os.environ["AQ_OUT"]; F, TAG = sys.argv[1], sys.argv[2]
p = pd.read_parquet(f"{D}/{F}"); st = pd.read_csv(f"{D}/stations.csv")
META = ["t", "s", "obs", "night", "hour_ist", "month", "year", "fold", "nn_train_km"]
EST = [c for c in p.columns if c not in META and not c.startswith("x_")]
GRID = [m for m in ["cf_raw", "cf_lin", "box", "clim_ref", "snapshot", "rf_snapshot", "ml_plain_nonet", "ml_plain_mono_nonet", "anchor_nonet",
                    "anchor_mono_nonet", "ours_nonet", "ours_nomono_nonet", "tc_nonet"] if m in EST]
NETW = [m for m in ["idw", "cf_resid_idw", "nn_ref", "netmean_ref", "ml_plain", "ours"] if m in EST]
OTHER = [m for m in EST if m not in GRID + NETW]
out = {"tag": TAG, "n_stations": int(p.s.nunique())}
nt = p[(p.night == 1) & p.obs.notna()].copy()
out["coverage_night"] = {m: float(nt[m].notna().mean()) for m in EST}          # share of night station-hours with a prediction
out["n_night_all"] = int(len(nt))
common = nt.dropna(subset=GRID + NETW).copy()                                  # identical evaluation hours for every estimator
out["n_night_common"] = int(len(common)); out["n_station_nights_common"] = int(common.groupby(["s", common.t // 24]).ngroups)
ist = pd.Timestamp("2023-01-01") + pd.to_timedelta(common.t.values, "h") + pd.Timedelta(hours=5.5)
common["night_id"] = (ist - pd.Timedelta(hours=12)).normalize().values
common["week"] = (common.t.values // (24 * 7)).astype(int)
def metrics(q, m):
    e = q[m].values - q.obs.values; o = q.obs.values; N = len(e)
    g = pd.DataFrame({"s": q.s.values, "e": e}).groupby("s").e
    b = g.transform("mean").values                                              # station mean error (site-level offset)
    site = np.sqrt(np.mean(b ** 2)); temp = np.sqrt(np.mean((e - b) ** 2))       # hour-weighted: RMSE^2 = site^2 + temp^2 exactly
    sw = np.sqrt(np.mean(g.mean().values ** 2))                                 # station-weighted site RMSE (as in the first submission)
    return dict(n=N, RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))), Bias=float(e.mean()),
                R2=float(1 - np.sum(e ** 2) / np.sum((o - o.mean()) ** 2)), r=float(np.corrcoef(o, q[m].values)[0, 1]),
                site_rmse_hourw=float(site), temporal_rmse=float(temp), site_share_sq=float(site ** 2 / np.mean(e ** 2)), site_rmse_stationw=float(sw))
rows = []
for m in EST:
    if m not in common: continue
    d = metrics(common, m); d.update(model=m, setting_info=("gridded" if m in GRID else "network" if m in NETW else "other"))
    fm = [metrics(g, m) for _, g in common.groupby("fold")]
    d["fold_RMSE_mean"] = float(np.mean([x["RMSE"] for x in fm])); d["fold_RMSE_sd"] = float(np.std([x["RMSE"] for x in fm], ddof=1))
    d["fold_R2_mean"] = float(np.mean([x["R2"] for x in fm])); rows.append(d)
M = pd.DataFrame(rows)
for grp, ref in (("gridded", "clim_ref"), ("network", "netmean_ref")):
    if ref in common:
        mse_ref = M.loc[M.model == ref, "RMSE"].values[0] ** 2; sel = M.setting_info == grp
        M.loc[sel, "skill_vs_ref"] = 1 - M.loc[sel, "RMSE"] ** 2 / mse_ref
        M.loc[sel, "rank_in_setting"] = M.loc[sel, "RMSE"].rank().astype(int)
M.to_csv(f"{D}/eval3_metrics_{TAG}.csv", index=False)
# ---- paired contrasts on identical hours: dRMSE = RMSE(A) - RMSE(B); positive = A worse
CON = [("ours_nonet", "ml_plain_nonet", "satellite block, as in first submission (constraints differ)"),
       ("ours_nonet", "ml_plain_mono_nonet", "satellite block, both monotone-constrained"),
       ("ours_nomono_nonet", "ml_plain_nonet", "satellite block, both unconstrained"),
       ("ml_plain_mono_nonet", "ml_plain_nonet", "constraints only"),
       ("anchor_nonet", "ml_plain_nonet", "raw anchor (column + age), unconstrained"),
       ("anchor_mono_nonet", "ml_plain_mono_nonet", "raw anchor, constrained"),
       ("ours_nonet", "anchor_mono_nonet", "trapping + advection + ratio beyond raw anchor, constrained"),
       ("tc_nonet", "ml_plain_nonet", "time-contiguous CTM/met inputs"),
       ("ours", "ml_plain", "satellite block, network setting"),
       ("rf_snapshot", "snapshot", "random-forest vs boosting day-only snapshot")]
CON = [c for c in CON if c[0] in common and c[1] in common]
o = common.obs.values; B = 1000
def sse_by(key):
    g = common.groupby(key).indices; ks = list(g)
    return ks, {m: np.array([np.sum((common[m].values[g[k]] - o[g[k]]) ** 2) for k in ks]) for m in set(sum([[a, b] for a, b, _ in CON], []))}, np.array([len(g[k]) for k in ks])
schemes = {"station_night": ["s", "night_id"], "station": ["s"], "week": ["week"]}
cache = {k: sse_by(v) for k, v in schemes.items()}
# two-way (station x week) pigeonhole bootstrap: resample stations and weeks independently, keep their crossings
sw_keys = common.groupby(["s", "week"]).indices; S_ids = np.unique(common.s); W_ids = np.unique(common.week)
SW = {m: {} for m in set(sum([[a, b] for a, b, _ in CON], []))}; CNT = {}
for (s_, w_), ix in sw_keys.items():
    CNT[(s_, w_)] = len(ix)
    for m in SW: SW[m][(s_, w_)] = np.sum((common[m].values[ix] - o[ix]) ** 2)
si = {s_: i for i, s_ in enumerate(S_ids)}; wi = {w_: i for i, w_ in enumerate(W_ids)}
mat = {m: np.zeros((len(S_ids), len(W_ids))) for m in SW}; cm = np.zeros((len(S_ids), len(W_ids)))
for (s_, w_), n in CNT.items():
    cm[si[s_], wi[w_]] = n
    for m in SW: mat[m][si[s_], wi[w_]] = SW[m][(s_, w_)]
rng = np.random.default_rng(7)
res = []
for a, b, lab in CON:
    d0 = float(np.sqrt(np.mean((common[a] - common.obs) ** 2)) - np.sqrt(np.mean((common[b] - common.obs) ** 2)))
    r = dict(contrast=f"{a} - {b}", label=lab, dRMSE=d0)
    for nm, (ks, sse, cnt) in cache.items():
        idx = rng.integers(0, len(ks), (B, len(ks)))
        d = np.sqrt(sse[a][idx].sum(1) / cnt[idx].sum(1)) - np.sqrt(sse[b][idx].sum(1) / cnt[idx].sum(1))
        r[f"ci_{nm}"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    dd = []
    for _ in range(B):
        i = rng.integers(0, len(S_ids), len(S_ids)); j = rng.integers(0, len(W_ids), len(W_ids))
        n = cm[np.ix_(i, j)].sum()
        dd.append(np.sqrt(mat[a][np.ix_(i, j)].sum() / n) - np.sqrt(mat[b][np.ix_(i, j)].sum() / n))
    r["ci_station_x_week"] = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
    ps = common.groupby("s").apply(lambda g: np.sqrt(np.mean((g[a] - g.obs) ** 2)) - np.sqrt(np.mean((g[b] - g.obs) ** 2)))
    r.update(stations_worse=int((ps > 0).sum()), stations_better=int((ps < 0).sum()), station_d_median=float(ps.median()),
             station_d_q25=float(ps.quantile(.25)), station_d_q75=float(ps.quantile(.75)))
    res.append(r)
out["contrasts"] = res
# ---- stratified satellite effect (matched constraints) with station-cluster intervals
def strat(col, bins, labels, a="ours_nonet", b="ml_plain_mono_nonet"):
    if a not in common or b not in common: return []
    x = pd.cut(common[col], bins, labels=labels) if bins is not None else common[col]
    rr = []
    for lv in (labels if labels is not None else sorted(x.dropna().unique())):
        q = common[x == lv]
        if len(q) < 200 or q.s.nunique() < 3: rr.append(dict(stratum=f"{col}={lv}", n=int(len(q)), stations=int(q.s.nunique()))); continue
        g = q.groupby("s").indices; ks = list(g); cnt = np.array([len(g[k]) for k in ks])
        sa = np.array([np.sum((q[a].values[g[k]] - q.obs.values[g[k]]) ** 2) for k in ks]); sb = np.array([np.sum((q[b].values[g[k]] - q.obs.values[g[k]]) ** 2) for k in ks])
        idx = rng.integers(0, len(ks), (B, len(ks))); d = np.sqrt(sa[idx].sum(1) / cnt[idx].sum(1)) - np.sqrt(sb[idx].sum(1) / cnt[idx].sum(1))
        rr.append(dict(stratum=f"{col}={lv}", n=int(len(q)), stations=int(q.s.nunique()), station_nights=int(q.groupby(["s", "night_id"]).ngroups),
                       dRMSE=float(np.sqrt(sa.sum() / cnt.sum()) - np.sqrt(sb.sum() / cnt.sum())), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                       rmse_base=float(np.sqrt(sb.sum() / cnt.sum()))))
    return rr
common["season"] = np.select([common.month.isin([11, 12, 1, 2]), common.month.isin([3, 4, 5, 6]), common.month.isin([7, 8, 9])], ["winter", "summer", "monsoon"], "post-monsoon")
q3 = lambda c: [-np.inf] + list(common[c].quantile([1 / 3, 2 / 3]).values) + [np.inf]
cen = (st.lat.mean(), st.lon.mean()); dcen = np.hypot((st.lat - cen[0]) * 111, (st.lon - cen[1]) * 111 * np.cos(np.radians(cen[0])))
common["dist_centre_km"] = dcen.values[common.s.values]
S_ = []
S_ += strat("x_anc_age", [-1, 12, 24, 1e9], ["<=12h", "12-24h", ">24h"])
S_ += strat("x_pix_today", [-0.5, 0.5, 1.5], ["pixel missing", "pixel valid"])
if common.x_anc_cityfrac.notna().sum() > 0: S_ += strat("x_anc_cityfrac", q3("x_anc_cityfrac"), ["low valid share", "mid", "high valid share"])
S_ += strat("season", None, ["winter", "summer", "monsoon", "post-monsoon"])
S_ += strat("x_blh", q3("x_blh"), ["low BLH", "mid BLH", "high BLH"])
S_ += strat("dist_centre_km", q3("dist_centre_km"), ["core", "middle", "periphery"])
S_ += strat("nn_train_km", q3("nn_train_km"), ["near training site", "mid", "far from training sites"])
out["strata"] = S_
# ---- nearest-training-site distance by fold and station
out["nn_train_km"] = {"median": float(common.groupby("s").nn_train_km.first().median()), "min": float(common.nn_train_km.min()), "max": float(common.nn_train_km.max())}
# ---- diurnal curves: all available station-hours, and a fixed sample of station-days complete in all 24 h
allp = p[p.obs.notna()].dropna(subset=[m for m in ["snapshot", "cf_raw", "ml_plain_nonet"] if m in p])
allp = allp.assign(sday=(allp.t.values + 5) // 24)
full = allp.groupby(["s", "sday"]).hour_ist.transform("nunique") == 24
cols = [m for m in ["snapshot", "cf_raw", "ml_plain_nonet", "ours_nonet"] if m in allp]
dc = pd.concat({"all": allp.groupby("hour_ist")[["obs"] + cols].mean().assign(n=allp.groupby("hour_ist").size()),
                "complete_days": allp[full].groupby("hour_ist")[["obs"] + cols].mean().assign(n=allp[full].groupby("hour_ist").size())}, axis=1)
dc.to_csv(f"{D}/eval3_diurnal_{TAG}.csv")
json.dump(out, open(f"{D}/eval3_{TAG}.json", "w"), indent=1, default=float)
print(TAG, "common night rows", out["n_night_common"]); print(M[["model", "RMSE", "Bias", "R2", "rank_in_setting"]].round(2).to_string(index=False))
