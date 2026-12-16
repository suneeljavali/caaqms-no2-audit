# Revised protocol. MODE=dev: leave-station-out within 2023 only (all design choices made here).
# MODE=final: train on 2023 (training stations), test on 2024 at held-out stations (space+time out-of-sample).
import numpy as np, pandas as pd, lightgbm as lgb, sys, time
from sklearn.linear_model import LinearRegression, RidgeCV
MODE = sys.argv[1]; TARGET = sys.argv[2] if len(sys.argv) > 2 else "log"
import os; D = os.environ.get("AQ_OUT", "./data")
tab = pd.read_parquet(f"{D}/table.parquet"); st = pd.read_csv(f"{D}/stations.csv")
obs = np.load(f"{D}/obs.npy"); cfn = np.load(f"{D}/cf_no2.npy"); NT, S = obs.shape
uo = np.load(f"{D}/u_obs.npy"); vo = np.load(f"{D}/v_obs.npy")
yr = tab.year.values.reshape(NT, S)[:, 0]
if os.environ.get("AQ_ELIG2023") == "1":   # sensitivity: eligibility from 2023 coverage only (>= 60% of hours)
    cov23 = np.isfinite(obs[yr == 2023]).mean(0); drop = cov23 < 0.6
    obs[:, drop] = np.nan; tab.loc[np.isin(tab.s.values, np.where(drop)[0]), "obs"] = np.nan
    print("eligibility 2023: dropped", int(drop.sum()), "stations", flush=True)
HAVE_SITE = os.path.exists(f"{D}/site_roads.csv")
sr = pd.read_csv(f"{D}/site_roads.csv") if HAVE_SITE else None
SITE = None if not HAVE_SITE else pd.DataFrame({"log_maj500": np.log1p(sr.maj_len_500m), "log_maj1k": np.log1p(sr.maj_len_1000m), "log_maj2k": np.log1p(sr.maj_len_2000m),
                     "log_all1k": np.log1p(sr.all_len_1000m), "log_dmaj": np.log(sr.dist_major_km + 0.05),
                     "clim_col": tab.clim_col.values.reshape(NT, S)[0]})
K = 5; fold_of = np.random.default_rng(0).permutation(np.arange(S) % K)
FOLDS = os.environ.get("AQ_FOLDS", "random")
if FOLDS == "spatial":   # spatial blocks: k-means on station coordinates, whole blocks held out
    from sklearn.cluster import KMeans
    _st = pd.read_csv(f"{D}/stations.csv"); xy = np.c_[_st.lat.values, _st.lon.values * np.cos(np.radians(_st.lat.values.mean()))]
    fold_of = KMeans(n_clusters=K, n_init=20, random_state=0).fit_predict(xy)
la, lo = np.radians(st.lat.values), np.radians(st.lon.values)
BUF = float(os.environ.get("AQ_BUFFER_KM", "0"))      # >0: drop training stations within BUF km of any test station of the fold
dkm = 6371 * np.arccos(np.clip(np.sin(la)[:, None]*np.sin(la)[None] + np.cos(la)[:, None]*np.cos(la)[None]*np.cos(lo[:, None]-lo[None]), -1, 1))
train_years = (2024,) if MODE == "within2024" else (2023,)
CLIM = os.environ.get("AQ_CLIM", "all")              # all: two-year column mean (as before); train: training-year mean only
if CLIM == "train": tab["clim_col"] = tab["clim24_col"] if MODE == "within2024" else tab["clim23_col"]
MODSET = os.environ.get("AQ_MODELS", "full")
def idw_of(A, Wt):
    M = np.isfinite(A).astype("float32"); den = M @ Wt.T
    x = (np.nan_to_num(A) @ Wt.T) / np.maximum(den, 1e-12); x[den == 0] = np.nan; return x
def network_feats(train_mask):
    Wt = 1.0 / np.maximum(dkm, 1.0) ** 2; np.fill_diagonal(Wt, 0); Wt = Wt * train_mask[None, :]
    tr_rows = np.isin(yr, train_years)
    mu = np.nanmean(np.log1p(obs[tr_rows]), 0); sd = np.nanstd(np.log1p(obs[tr_rows]), 0)   # station stats, training period
    anom = (np.log1p(obs) - mu) / sd                                       # standardized log-anomaly
    dd = np.where(train_mask[None, :] & ~np.eye(S, dtype=bool), dkm, np.inf); order = np.argsort(dd, 1)
    nn = np.full((NT, S), np.nan, "float32")
    for r in range(3):
        v = obs[:, order[:, r]]; m = np.isnan(nn) & np.isfinite(v); nn[m] = v[m]
    gu, gv = idw_of(uo, Wt), idw_of(vo, Wt)
    R = np.where(np.isfinite(cfn), obs - cfn, np.nan)
    return dict(idw=idw_of(obs, Wt), idw_resid=idw_of(R, Wt), nn_val=nn, anom_idw=idw_of(anom, Wt),
                g_u=gu, g_v=gv, g_ws=np.hypot(gu, gv))
tab["hs"], tab["hc"] = np.sin(2*np.pi*tab.hour_ist/24), np.cos(2*np.pi*tab.hour_ist/24)
tab["ds"], tab["dc"] = np.sin(2*np.pi*tab.doy/365.25), np.cos(2*np.pi*tab.doy/365.25)
tab["anc_ratio"] = tab.anc_col / tab.clim_col                               # time-varying anomaly, not a site constant
BASE = ["cf_no2", "cf_o3", "cf_co", "cf_pm", "blh", "u10", "v10", "ws", "t2m", "sp", "vent", "elev", "hs", "hc", "ds", "dc", "dow"]
NET = ["idw", "idw_resid", "nn_val", "anom_idw", "g_u", "g_v", "g_ws"]
S_ANC = ["anc_col", "anc_age", "anc_ratio"]; S_TRAP = ["trap"]; S_ADV = ["adv_col", "up_dist", "trap_adv"]
SAT = S_ANC + S_TRAP + S_ADV
MONO = {"blh": -1, "ws": -1, "g_ws": -1, "vent": -1, "trap": 1, "trap_adv": 1}
P = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, num_threads=2, verbose=-1, seed=0)
TC_F = ["cf_no2_l1", "cf_no2_l2", "cf_no2_l3", "cf_no2_l4", "blh_l1", "blh_l2", "ws_l1", "ws_l2"]
for c, L in [("cf_no2", 1), ("cf_no2", 2), ("cf_no2", 3), ("cf_no2", 4), ("blh", 1), ("blh", 2), ("ws", 1), ("ws", 2)]:
    a = tab[c].values.reshape(NT, S); b = np.full_like(a, np.nan); b[L:] = a[:-L]; tab[f"{c}_l{L}"] = b.ravel()
A_RAW = ["anc_col", "anc_age"]
MODELS2 = {"ml_plain_nonet": (BASE, False), "ml_plain_mono_nonet": (BASE, True), "anchor_nonet": (BASE + A_RAW, False),
           "anchor_mono_nonet": (BASE + A_RAW, True), "ours_nonet": (BASE + SAT, True), "ours_nomono_nonet": (BASE + SAT, False),
           "tc_nonet": (BASE + TC_F, False), "ml_plain": (BASE + NET, False), "ours": (BASE + NET + SAT, True)}
MODELS = {"ml_plain": (BASE + NET, False), "ml_plain_mono": (BASE + NET, True), "ours": (BASE + NET + SAT, True),
          "ours_nomono": (BASE + NET + SAT, False), "ours_noadv": (BASE + NET + S_ANC + S_TRAP, True),
          "ours_notrap": (BASE + NET + S_ANC + ["adv_col", "up_dist"], True),
          "ml_plain_nonet": (BASE, False), "ml_plain_mono_nonet": (BASE, True), "ours_nonet": (BASE + SAT, True)}
if MODE != "final" and MODSET == "full":   # development / diagnostic settings: main models only (ablations run in the confirmatory setting)
    MODSET = "mid"; MODELS2 = {k: MODELS2[k] for k in ("ml_plain_nonet", "ml_plain_mono_nonet", "ours_nonet", "ml_plain", "ours")}
MODELS = MODELS2 if MODSET in ("full", "mid") else {k: MODELS2[k] for k in ("ml_plain_nonet", "ml_plain_mono_nonet", "ours_nonet", "ml_plain")}
if MODE == "dev" and TARGET == "raw": MODELS = {k: MODELS[k] for k in ("ml_plain", "ours", "ml_plain_nonet", "ours_nonet")}
fwd = (np.log1p if TARGET == "log" else (lambda x: x)); inv = (np.expm1 if TARGET == "log" else (lambda x: x))
SMEAR = []
def fit_predict(Tr, y, Te, feats, mono):
    p = dict(P)
    if mono: p["monotone_constraints"] = [MONO.get(f, 0) for f in feats]; p["monotone_constraints_method"] = "advanced"
    m = lgb.train(p, lgb.Dataset(Tr[feats], fwd(y)), 500)
    smear = np.mean(np.exp(fwd(y) - m.predict(Tr[feats]))) if TARGET == "log" else 1.0   # Duan smearing (back-transform bias)
    SMEAR.append(dict(n_train=len(y), smear=smear, n_feats=len(feats), mono=mono))
    return inv(m.predict(Te[feats])) * smear if TARGET == "log" else m.predict(Te[feats]), m
has_y = np.isfinite(tab.obs.values); yrow = tab.year.values
tr_year = np.isin(yrow, train_years); te_year = (yrow == 2023) if MODE == "dev" else (yrow == 2024)
out = []
for k in range(K):
    t0 = time.time(); trm = fold_of != k; tem = fold_of == k
    if BUF > 0:
        near = (dkm[:, fold_of == k] < BUF).any(1); trm = trm & ~near
    dtr = np.where(trm[None, :], dkm, np.inf); np.fill_diagonal(dtr, np.inf); nn_dist = dtr.min(1)
    for c, v in network_feats(trm).items(): tab[c] = v.ravel()
    tr = has_y & trm[tab.s.values] & tr_year; te = has_y & tem[tab.s.values] & te_year
    Tr, Te = tab[tr], tab[te]; y = Tr.obs.values
    pred = Te[["t", "s", "obs", "night", "hour_ist", "month", "year"]].copy()
    for c in ("anc_age", "blh", "ws", "anc_cityfrac", "pix_today", "cf_no2"): pred["x_" + c] = Te[c].values
    pred["nn_train_km"] = nn_dist[Te.s.values]
    # references: hour-by-season climatology of training stations (gridded-information setting; no concurrent observations)
    sea = lambda m: np.select([np.isin(m, [11, 12, 1, 2]), np.isin(m, [3, 4, 5, 6]), np.isin(m, [7, 8, 9])], [0, 1, 2], 3)
    key_tr = Tr.hour_ist.values * 10 + sea(Tr.month.values); key_te = Te.hour_ist.values * 10 + sea(Te.month.values)
    clim_tab = pd.Series(y).groupby(key_tr).mean(); pred["clim_ref"] = clim_tab.reindex(key_te).values
    # network references (concurrent observations of training stations): network mean and nearest training station
    om = np.where(trm[None, :], obs, np.nan); netmean = np.nanmean(om, 1)
    pred["netmean_ref"] = netmean[Te.t.values]; pred["nn_ref"] = Te.nn_val.values
    pred["cf_raw"] = Te.cf_no2.values
    lin = np.full(len(Te), np.nan)
    for h in range(24):
        a = (Tr.hour_ist == h).values & np.isfinite(Tr.cf_no2.values); b = (Te.hour_ist == h).values
        if a.sum() < 50 or b.sum() == 0: continue
        lin[b] = LinearRegression().fit(Tr.cf_no2.values[a, None], y[a]).predict(np.nan_to_num(Te.cf_no2.values[b, None], nan=np.nanmean(Tr.cf_no2)))
    pred["cf_lin"] = lin; pred["idw"] = Te.idw.values; pred["cf_resid_idw"] = Te.cf_no2.values + Te.idw_resid.values
    a = np.isfinite(Tr.trap.values); bb = np.isfinite(Te.trap.values); bx = np.full(len(Te), np.nan)
    if a.sum() >= 50 and bb.sum() > 0: bx[bb] = LinearRegression().fit(Tr.trap.values[a, None], y[a]).predict(Te.trap.values[bb, None])
    pred["box"] = bx
    for name, (feats, mono) in MODELS.items(): pred[name] = fit_predict(Tr, y, Te, feats, mono)[0]
    # ---- two-stage hybrid: site-level LUR (ridge) for mean log-NO2 + boosted model for the hourly anomaly ----
    if HAVE_SITE:
        trs = np.where(trm)[0]; tes = np.where(tem)[0]
        ly = np.log1p(obs); site_mu = np.nanmean(ly[np.isin(yr, train_years)], 0)          # observed site means (train period)
        Xs = SITE.copy(); Xs["cf_mean"] = np.nanmean(cfn[np.isin(yr, train_years)], 0)
        mu_x, sd_x = Xs.iloc[trs].mean(), Xs.iloc[trs].std()
        Z = ((Xs - mu_x) / sd_x).values
        lur = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Z[trs], site_mu[trs])               # alpha by LOO over training sites
        site_hat = lur.predict(Z); site_const = np.full(S, site_mu[trs].mean())
        an_tr = np.log1p(y) - site_mu[Tr.s.values]
        for name, feats in {"h_plain": BASE + NET, "h_ours": BASE + NET + SAT, "h_plain_nonet": BASE, "h_ours_nonet": BASE + SAT}.items():
            p_ = dict(P); p_["monotone_constraints"] = [MONO.get(f, 0) for f in feats]; p_["monotone_constraints_method"] = "advanced"
            if name.startswith("h_plain"): p_.pop("monotone_constraints"); p_.pop("monotone_constraints_method")
            m = lgb.train(p_, lgb.Dataset(Tr[feats], an_tr), 500)
            smear = np.mean(np.exp(an_tr - m.predict(Tr[feats])))
            a_hat = m.predict(Te[feats])
            pred[name] = np.expm1(site_hat[Te.s.values] + a_hat) * smear
            if name == "h_ours": pred["h_ours_nolur"] = np.expm1(site_const[Te.s.values] + a_hat) * smear
        pred["lur_const"] = np.expm1(site_hat[Te.s.values])
        if k == 0: print("LUR alpha", lur.alpha_, "coef", dict(zip(Xs.columns, lur.coef_.round(3))), flush=True)
    if MODE == "final" or TARGET == "log":     # day-only snapshot: overpass-hour model held until next overpass
        feats = MODELS2["ours"][0]; ov = (Tr.hour_ist == 13).values
        allte = tab[tem[tab.s.values] & te_year]
        sp_, _ = fit_predict(Tr[ov], y[ov], allte, feats, True)
        snap = pd.Series(sp_, index=pd.MultiIndex.from_arrays([allte.t.values, allte.s.values]))
        tt = Te.t.values; tov = tt - ((tt % 24 - 8) % 24)
        pred["snapshot"] = snap.reindex(pd.MultiIndex.from_arrays([tov, Te.s.values])).values
        if MODSET == "full":   # Griffin-type reference: random forest on overpass-hour TROPOMI + meteorology + CTM, held until the next overpass
            from sklearn.ensemble import RandomForestRegressor
            fr = BASE + SAT; Xo = Tr[ov][fr].fillna(-999).values
            rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, max_features=0.33, n_jobs=2, random_state=0).fit(Xo, np.log1p(y[ov]))
            sm = np.mean(np.exp(np.log1p(y[ov]) - rf.predict(Xo)))
            rp = pd.Series(np.expm1(rf.predict(allte[fr].fillna(-999).values)) * sm, index=pd.MultiIndex.from_arrays([allte.t.values, allte.s.values]))
            pred["rf_snapshot"] = rp.reindex(pd.MultiIndex.from_arrays([tov, Te.s.values])).values
    pred["fold"] = k; out.append(pred)
    print(f"{MODE}/{TARGET} fold {k}: train {tr.sum()} test {te.sum()} {time.time()-t0:.0f}s", flush=True)
TAGX = os.environ.get("AQ_TAG", "")
pd.DataFrame(SMEAR).to_csv(f"{D}/smear_{MODE}" + ("_spatial" if FOLDS == "spatial" else "") + TAGX + ".csv", index=False)
pd.concat(out).to_parquet(f"{D}/preds_{MODE}_{TARGET}" + ("_spatial" if FOLDS == "spatial" else "") + TAGX + ".parquet")
pd.DataFrame({"s": np.arange(S), "fold": fold_of}).to_csv(f"{D}/folds_{MODE}" + ("_spatial" if FOLDS == "spatial" else "") + TAGX + ".csv", index=False)
if MODE == "final" and MODSET == "full" and FOLDS == "random" and BUF == 0 and not TAGX:       # importance of the final model fitted on all stations, 2023
    for c, v in network_feats(np.ones(S, bool)).items(): tab[c] = v.ravel()
    A = tab[has_y & tr_year]; feats = MODELS2["ours_nonet"][0]; _, m = fit_predict(A, A.obs.values, A.iloc[:5], feats, True)
    pd.Series(m.feature_importance("gain"), index=feats).sort_values(ascending=False).to_csv(f"{D}/importance_final.csv")
print("DONE")
