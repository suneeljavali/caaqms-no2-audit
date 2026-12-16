# Assemble Supplementary File S1 / repository: code, manifests, stations, folds, configs, audit regimes, results and
# night-time out-of-fold predictions with target provenance.
import os, shutil, glob, json, hashlib, re
import numpy as np, pandas as pd
A = "."; OUT = os.environ.get("PKG", "package")
if os.path.exists(OUT): shutil.rmtree(OUT)
for d in ("src", "manifests", "stations", "audit", "folds", "config", "predictions", "results", "figures"): os.makedirs(f"{OUT}/{d}")
SRC = ["audit_lib.py", "units.py", "units_delhi.py", "units_national2.py", "units_discriminate2.py", "validate_units.py", "audit_revision.py", "cities.py",
       "dl_tropomi_city.py", "dl_era5_india.py", "dl_geoscf_dap.py", "build_city2.py", "run3.py", "eval3.py", "collect3.py", "compare_schemes.py", "numbers.py",
       "figures_revision.py", "package_s1.py"]
for f in SRC: shutil.copy(f"{A}/src/{f}", f"{OUT}/src/{f}")
for f in ("run_city.sh", "resume.sh"): shutil.copy(f"{A}/{f}", f"{OUT}/{f}")
# ---- manifests
rows = []
for f in sorted(glob.glob(f"{A}/data/cities/*/tropomi/2*.npz")):
    city = f.split("/")[-3]
    for k in np.load(f)["times"]:
        k = str(k); m = re.search(r"_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{5})_\d{2}_(\d{6})_", k)
        rows.append(dict(city=city, day=os.path.basename(f)[:8], file=k, start=m.group(1) if m else "", orbit=m.group(3) if m else "", processor=m.group(4) if m else ""))
pd.DataFrame(rows).to_csv(f"{OUT}/manifests/tropomi_files.csv", index=False)
open(f"{OUT}/manifests/data_sources.md", "w").write("""# Data sources and versions
- CPCB CAAQMS hourly, Delhi: Kaggle dataset yug201/delhi-air-quality-cpcb-hourly-2010-2026, version 1 (downloaded 14 Dec 2026 with kagglehub). Fields: "NO (µg/m³)", "NO2 (µg/m³)", "NOx (ppb)".
- CPCB CAAQMS 15-min, national: Kaggle dataset omsandeeppatil/indian-aqi-stations, version 10 (CC BY-SA 4.0). Fields: no, no2, nox (no unit labels).
- TROPOMI OFFL L2 NO2: MEEO cloud-optimised GeoTIFF mirror https://meeo-s5p.s3.amazonaws.com/COGT/OFFL/L2__NO2___/ ; files listed in tropomi_files.csv (processors 02.04.00-02.08.00).
- ERA5 single levels (128_159_blh, 128_165_10u, 128_166_10v, 128_167_2t, 128_134_sp): https://nsf-ncar-era5.s3.amazonaws.com/e5.oper.an.sfc/ , 2023-2024.
- GEOS-CF v1 aqc_tavg_1hr_g1440x721_v1 (no2, o3, co, pm25_rh35_gcc): https://opendap.nccs.nasa.gov/dods/gmao/geos-cf/assim/aqc_tavg_1hr_g1440x721_v1 , 2023-01-01 00:30Z to 2024-12-31 23:30Z; identical to the portal's per-hour rpl files (checked).
""")
ck = []
for f in sorted(glob.glob(f"{A}/data/out/*/table.parquet")):
    ck.append(dict(file=f.replace(A + "/", ""), sha256=hashlib.sha256(open(f, "rb").read()).hexdigest(), bytes=os.path.getsize(f)))
pd.DataFrame(ck).to_csv(f"{OUT}/manifests/checksums_feature_tables.csv", index=False)
# ---- stations
shutil.copy(f"{A}/results/stations_concordance.csv", f"{OUT}/stations/stations_concordance.csv")
shutil.copy(f"{A}/results/audit/tableS5_archive_match.csv", f"{OUT}/stations/archive_match_delhi.csv")
# ---- audit
shutil.copy(f"{A}/data/units_delhi_daily.csv", f"{OUT}/audit/units_delhi_daily.csv")
shutil.copy(f"{A}/data/rerun/units_national_daily.parquet", f"{OUT}/audit/units_national_daily.parquet")
for f in glob.glob(f"{A}/data/rerun/units_*.csv") + glob.glob(f"{A}/data/rerun/units_*.json") + glob.glob(f"{A}/results/audit/*"): shutil.copy(f, f"{OUT}/audit/")
# ---- folds, smearing, configs
for d in sorted(glob.glob(f"{A}/data/out/*_*")):
    tag = os.path.basename(d)
    for f in glob.glob(f"{d}/folds_*.csv"): shutil.copy(f, f"{OUT}/folds/{tag}_{os.path.basename(f)}")
    for f in glob.glob(f"{d}/smear_*.csv"): shutil.copy(f, f"{OUT}/config/{tag}_{os.path.basename(f)}")
    if os.path.exists(f"{d}/harmonisation.csv"): shutil.copy(f"{d}/harmonisation.csv", f"{OUT}/stations/{tag}_unit_status.csv")
cfg = dict(lightgbm=dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                         lambda_l2=5.0, num_boost_round=500, seed=0, target="ln(1+y)", back_transform="s*(exp(f)-1), Duan smearing on training rows"),
           random_forest_snapshot=dict(n_estimators=200, min_samples_leaf=20, max_features=0.33, random_state=0),
           monotone=dict(blh=-1, ws=-1, g_ws=-1, vent=-1, trap=1, trap_adv=1), folds=dict(k=5, random_seed=0, spatial="KMeans(n_clusters=5, n_init=20, random_state=0) on lat, lon*cos(lat)", buffer_km=5),
           bootstrap=dict(replicates=1000, seeds={"station_night/station/week/station_x_week": 7, "strata": 7}), night="solar elevation < 0 deg",
           overpass_hour_ist=13, snapshot_hold="until next 13:30 IST estimate")
json.dump(cfg, open(f"{OUT}/config/model_config.json", "w"), indent=1)
# ---- results and figures
for f in glob.glob(f"{A}/results/*.csv") + glob.glob(f"{A}/results/*.json"): shutil.copy(f, f"{OUT}/results/")
for d in sorted(glob.glob(f"{A}/data/out/*_*")):
    tag = os.path.basename(d); os.makedirs(f"{OUT}/results/benchmark/{tag}", exist_ok=True)
    for f in glob.glob(f"{d}/eval3_*") + glob.glob(f"{d}/importance_final.csv"): shutil.copy(f, f"{OUT}/results/benchmark/{tag}/")
for f in glob.glob(f"{A}/figures/*.png"): shutil.copy(f, f"{OUT}/figures/")
# ---- night-time predictions with target provenance
UN = pd.read_parquet(f"{A}/data/rerun/units_national_daily.parquet"); UD = pd.read_csv(f"{A}/data/units_delhi_daily.csv", parse_dates=["day"], keep_default_na=False)
T0 = pd.Timestamp("2023-01-01 00:00")
for d in sorted(glob.glob(f"{A}/data/out/*_*")):
    tag = os.path.basename(d); city, var = tag.split("_", 1)
    st = pd.read_csv(f"{d}/stations.csv"); raw = np.load(f"{A}/data/out/{city}_raw/obs.npy") if os.path.exists(f"{A}/data/out/{city}_raw/obs.npy") else None
    if city == "delhi": U = UD[UD.name.isin(st.name)].assign(key=lambda x: x.name)
    else: U = UN[UN.code.isin(st["id"].astype(str))].assign(key=lambda x: x.code)
    reg = U.set_index(["key", "day"]).regime
    keys = st.name.values if city == "delhi" else st["id"].astype(str).values
    if city != "delhi" and var == "clean":
        rawst = pd.read_csv(f"{A}/data/out/{city}_raw/stations.csv"); idx_raw = {k: i for i, k in enumerate(rawst["id"].astype(str))}
    elif city == "delhi" and var == "clean":
        rawst = pd.read_csv(f"{A}/data/out/{city}_raw/stations.csv"); idx_raw = {k: i for i, k in enumerate(rawst.name)}
    else: idx_raw = {k: i for i, k in enumerate(keys)}
    for f in sorted(glob.glob(f"{d}/preds_*.parquet")):
        p = pd.read_parquet(f); p = p[p.night == 1].copy()
        p["station_key"] = keys[p.s.values]
        ist_label = T0 + pd.to_timedelta(p.t.values, "h") + pd.Timedelta(hours=5)       # IST start-of-hour label of the source record
        p["utc_midpoint"] = (T0 + pd.to_timedelta(p.t.values, "h")).astype(str); p["ist_label"] = ist_label.astype(str)
        day = ist_label.normalize()
        p["unit_regime_of_day"] = reg.reindex(pd.MultiIndex.from_arrays([p.station_key.values, day])).fillna("").values
        if raw is not None: p["obs_raw_published"] = raw[p.t.values, [idx_raw[k] for k in p.station_key.values]]
        p["target_variant"] = var
        num = p.select_dtypes("float64").columns; p[num] = p[num].astype("float32")
        p.to_parquet(f"{OUT}/predictions/{tag}_{os.path.basename(f).replace('preds_', '').replace('_log', '')}", compression="zstd")
print("package", OUT, sum(os.path.getsize(os.path.join(r, x)) for r, _, fs in os.walk(OUT) for x in fs) / 1e6, "MB")
