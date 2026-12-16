# Build the station-hour table for one city: observations + ERA5 + GEOS-CF + TROPOMI-derived physics features.
# Usage: build_city.py <city> <raw|harm>
# Time convention: CPCB timestamps are period-START IST hours (verified from the solar-radiation cycle and by
# exact agreement of the hourly and 15-min archives); the period midpoint in UTC is an exact hour M = start - 5 h.
import numpy as np, pandas as pd, glob, os, sys, json
CITY, VAR = sys.argv[1], sys.argv[2]   # VAR: raw | unit | unitTO (per-year, training-only rule) | clean
D = "./data"
if CITY == "delhi":
    SRC = D; BOX = (76.25, 27.75, 78.25, 29.5); OVER = 8; st = pd.read_csv(f"{D}/stations.csv"); KIND = "delhi"
else:
    SRC = f"{D}/cities/{CITY}"; CFG = json.load(open(f"{SRC}/config.json")); BOX = tuple(CFG["box"]); OVER = CFG["overpass_utc"]
    st = pd.read_csv(f"{SRC}/stations.csv"); KIND = "india15"
if VAR == "clean":   # sensitivity: keep only stations never affected by unit-regime ambiguity (from the corresponding unit build)
    _h = pd.read_csv(f"{D}/out/{CITY}_unit/harmonisation.csv") if os.path.exists(f"{D}/out/{CITY}_unit/harmonisation.csv") else pd.read_csv(f"stations/{CITY}_unit_unit_status.csv"); st = st[~st["name"].isin(_h[_h.unit_affected].name)].reset_index(drop=True)
OUTD = f"{D}/out/{CITY}_{VAR}"; os.makedirs(OUTD, exist_ok=True); st.to_csv(f"{OUTD}/stations.csv", index=False)
W0, S0, E0, N0 = BOX
T0, T1 = pd.Timestamp("2023-01-01 00:00"), pd.Timestamp("2024-12-31 23:00")
times = pd.date_range(T0, T1, freq="h"); NT = len(times)

def load_station(r):
    """hourly, period-start IST: NO2 (ug/m3), NO (ug/m3), NOx (ppb), WS, WD"""
    if KIND == "delhi":
        df = pd.concat([pd.read_csv(f"{D}/cpcb_raw/{y}/{r.file}") for y in (2023, 2024)], ignore_index=True)
        x = pd.DataFrame({"no2": df["NO2 (µg/m³)"], "no": df["NO (µg/m³)"], "nox": df["NOx (ppb)"], "ws": df["WS (m/s)"], "wd": df["WD (deg)"]}).apply(pd.to_numeric, errors="coerce")
        x.index = pd.to_datetime(df.Timestamp)
    else:
        df = pd.read_csv(f"{D}/india_raw/{r.file}", usecols=lambda c: c in ("timestamp", "no2", "no", "nox", "ws", "wd"))
        df["t"] = pd.to_datetime(df.timestamp, errors="coerce"); df = df[(df.t >= "2022-12-31") & (df.t < "2025-01-02")]
        for c in ("no2", "no", "nox", "ws", "wd"):
            if c not in df: df[c] = np.nan
        x = df.set_index("t")[["no2", "no", "nox", "ws", "wd"]].apply(pd.to_numeric, errors="coerce")
        g = x.resample("h"); n = g.count(); x = g.mean(); x[n < 3] = np.nan       # >=3 of 4 quarter-hours
    return x
S = len(st); obs = np.full((NT, S), np.nan, "float32"); wso = np.full((NT, S), np.nan, "float32"); wdo = np.full((NT, S), np.nan, "float32")
harm_log = []
UNITS = {}
if VAR in ("unit", "unitTO"):
    if KIND == "delhi":
        U = pd.read_csv(f"{D}/units_delhi_daily.csv", parse_dates=["day"], keep_default_na=False)
        UNITS = {n: g.set_index("day").regime for n, g in U.groupby("name")}
    else:
        U = pd.read_parquet(f"{D}/units_national_daily.parquet"); U = U[U.code.isin(st["id"].astype(str))]
        UNITS = {c: g.set_index("day").regime for c, g in U.groupby("code")}
for j, r in st.iterrows():
    x = load_station(r)
    cl = x.nox / (x.no / 1.23 + x.no2 / 1.88); exact = (cl - 1).abs() < 0.02; valid = np.isfinite(cl)
    fr = exact[valid].groupby(x.index[valid].year).mean()
    f23, f24 = fr.get(2023, np.nan), fr.get(2024, np.nan)
    switched = bool(np.isfinite(f23) and np.isfinite(f24) and min(f23, f24) < 0.3 and max(f23, f24) > 0.8)
    nrep = 0
    if VAR == "harm" and switched:
        # map the non-closing regime onto the closing one: NO2 = NOx - NO (ppb -> ug/m3), where both are valid
        der = 1.88 * (x.nox - x.no / 1.23); m = (~exact) & valid & (der > 0.5)
        x.loc[m, "no2"] = der[m]; nrep = int(m.sum())
    ppb_days = und_days = 0; affected = False
    if VAR == "unit":
        # unit correction from the daily NO2-channel regime (classified against the independent NOx channel)
        reg = UNITS.get(str(r["id"]) if KIND == "india15" else r["name"])
        if reg is not None:
            day = x.index.normalize(); rg = reg.reindex(day).fillna("").values
            yrs = (day.year >= 2023) & (day.year <= 2024)
            affected = int(len(set(day[(rg == "ppb") & yrs]))) >= 7
            m = (rg == "ppb") & affected; x.loc[m, "no2"] = x.no2[m] * 1.88; ppb_days = int(len(set(day[m & yrs])))
            if affected:
                u = (rg == "") & yrs; x.loc[u, "no2"] = np.nan; und_days = int(len(set(day[u])))
    if VAR == "unitTO":
        # training-only rule: each year's targets are corrected using that year's records alone (affected: >= 7 ppb days in that year)
        reg = UNITS.get(str(r["id"]) if KIND == "india15" else r["name"])
        if reg is not None:
            day = x.index.normalize(); rg = reg.reindex(day).fillna("").values
            for yy in (2023, 2024):
                yrs = day.year == yy; aff_y = int(len(set(day[(rg == "ppb") & yrs]))) >= 7
                if aff_y:
                    affected = True; m = (rg == "ppb") & yrs; x.loc[m, "no2"] = x.no2[m] * 1.88; ppb_days += int(len(set(day[m])))
                    u = (rg == "") & yrs; x.loc[u, "no2"] = np.nan; und_days += int(len(set(day[u])))
    harm_log.append(dict(id=r["id"], name=r["name"], closure_2023=f23, closure_2024=f24, switched=switched, hours_replaced=nrep,
                         unit_affected=affected, ppb_days_2023_24=ppb_days, undetermined_days_set_missing=und_days))
    mid = x.index - pd.Timedelta(hours=5); idx = times.get_indexer(mid); ok = idx >= 0
    obs[idx[ok], j] = x.no2.values[ok]; wso[idx[ok], j] = x.ws.values[ok]; wdo[idx[ok], j] = x.wd.values[ok]
pd.DataFrame(harm_log).to_csv(f"{OUTD}/harmonisation.csv", index=False)
wso[(wso < 0) | (wso > 30)] = np.nan; wdo[(wdo < 0) | (wdo > 360)] = np.nan
uo = -wso * np.sin(np.radians(wdo)); vo = -wso * np.cos(np.radians(wdo))
np.save(f"{OUTD}/u_obs.npy", uo.astype("float32")); np.save(f"{OUTD}/v_obs.npy", vo.astype("float32"))
obs[(obs <= 0.5) | (obs > 1000)] = np.nan
for j in range(S):
    x = pd.Series(obs[:, j]); run = x.groupby((x != x.shift()).cumsum()).transform("size")
    obs[(run >= 6).values & ~np.isnan(obs[:, j]), j] = np.nan

def bilinear_weights(glat, glon, lat, lon):
    """indices/weights for bilinear interpolation on a regular (possibly descending) grid"""
    out = []
    for la, lo in zip(lat, lon):
        fi = np.interp(la, glat[::-1], np.arange(len(glat))[::-1]) if glat[0] > glat[-1] else np.interp(la, glat, np.arange(len(glat)))
        fj = np.interp(lo, glon, np.arange(len(glon)))
        i0, j0 = int(np.floor(fi)), int(np.floor(fj)); di, dj = fi - i0, fj - j0
        i1, j1 = min(i0 + 1, len(glat) - 1), min(j0 + 1, len(glon) - 1)
        out.append([(i0, j0, (1 - di) * (1 - dj)), (i1, j0, di * (1 - dj)), (i0, j1, (1 - di) * dj), (i1, j1, di * dj)])
    return out
def apply(field, W):  # field (T, nlat, nlon) -> (T, S)
    return np.stack([sum(w * field[:, i, j] for i, j, w in ws) for ws in W], 1)

# ---------------- ERA5 ----------------
e5 = {}
for code, name in [("159_blh", "blh"), ("165_10u", "u10"), ("166_10v", "v10"), ("167_2t", "t2m"), ("134_sp", "sp")]:
    arrs, tt = [], []
    for f in sorted(glob.glob(f"{SRC}/era5/{code}_*.npz")):
        z = np.load(f); arrs.append(z["data"]); tt.append(z["time"]); glat, glon = z["lat"], z["lon"]
    a = np.concatenate(arrs); t = pd.Timestamp("1900-01-01") + pd.to_timedelta(np.concatenate(tt), "h")
    W = bilinear_weights(glat, glon, st.lat.values, st.lon.values)
    full = np.full((NT, S), np.nan, "float32"); idx = times.get_indexer(t); ok = idx >= 0
    full[idx[ok]] = apply(a[ok], W); e5[name] = full
    if name == "u10": e5_grid = (glat, glon)

# ---------------- GEOS-CF (hourly means at hh:30 UTC) ----------------
z = np.load(f"{SRC}/geoscf/grid.npz"); W = bilinear_weights(z["lat"], z["lon"], st.lat.values, st.lon.values)
cf_t = pd.date_range("2023-01-01 00:30", "2024-12-31 23:30", freq="h")
cf = np.full((len(cf_t), 4, S), np.nan, "float32")
for k, d in enumerate(pd.date_range("2023-01-01", "2024-12-31")):
    f = f"{SRC}/geoscf/{d:%Y%m%d}.npy"
    if os.path.exists(f):
        a = np.load(f)                                   # (24, 4, nlat, nlon)
        for v in range(4): cf[k * 24:(k + 1) * 24, v] = apply(a[:, v], W)
# value at midpoint M = mean of means centred at M-0.5h and M+0.5h
cfM = np.full((NT, 4, S), np.nan, "float32"); cfM[1:] = 0.5 * (cf[:-1] + cf[1:])[: NT - 1]; cfM[0] = cf[0]
ppb2ug = {"NO2": 1.88e9, "O3": 1.96e9, "CO": 1.145e9}   # mol/mol -> ug/m3 at 25 C, 1 atm
cf_no2, cf_o3, cf_co, cf_pm = cfM[:, 0] * ppb2ug["NO2"], cfM[:, 1] * ppb2ug["O3"], cfM[:, 2] * ppb2ug["CO"], cfM[:, 3]

# ---------------- TROPOMI ----------------
NY, NX, RES = 50, 57, 0.035
tlon = W0 + RES * (np.arange(NX) + 0.5); tlat = N0 - RES * (np.arange(NY) + 0.5)
days = pd.date_range("2023-01-01", "2024-12-31"); TC = np.full((len(days), NY, NX), np.nan, "float32")
for k, d in enumerate(days):
    f = f"{SRC}/tropomi/{d:%Y%m%d}.npz"
    if os.path.exists(f):
        c = np.load(f)["col"]
        if c.shape == (NY, NX): TC[k] = c
def smooth3(a):  # nan-aware 3x3 mean (~10 km), reduces pixel noise
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)), constant_values=np.nan)
    stk = np.stack([p[:, i:i + NY, j:j + NX] for i in range(3) for j in range(3)])
    return np.nanmean(stk, 0)
import warnings; warnings.filterwarnings("ignore")
TCs = smooth3(TC); clim = np.nanmean(TC, 0)              # static long-term column map (source-pattern proxy)
def pix(la, lo):
    return np.clip(np.round((N0 - la) / RES - 0.5).astype(int), 0, NY - 1), np.clip(np.round((lo - W0) / RES - 0.5).astype(int), 0, NX - 1)
si, sj = pix(st.lat.values, st.lon.values)
# most recent valid overpass at/before each hour (look back <= 3 days)
hrs = times.hour.values; dayidx = (times.normalize() - days[0]).days.values
base = np.where(hrs >= OVER, dayidx, dayidx - 1)
anc = np.full((NT, S), np.nan, "float32"); age = np.full((NT, S), np.nan, "float32"); ancday = np.full((NT, S), -1)
for lag in range(4):
    dd = base - lag; okd = dd >= 0
    v = np.full((NT, S), np.nan, "float32"); v[okd] = TCs[dd[okd]][:, si, sj]
    m = np.isnan(anc) & ~np.isnan(v); anc[m] = v[m]
    hours_since = (times - (days[np.clip(dd, 0, None)] + pd.Timedelta(hours=OVER))).total_seconds().values / 3600
    age[m] = np.broadcast_to(hours_since[:, None], (NT, S))[m]; ancday[m] = np.broadcast_to(dd[:, None], (NT, S))[m]
# advected anchor: sample the overpass field at the upwind point, using station-mean wind since the overpass
u, v = e5["u10"], e5["v10"]
cu = np.nancumsum(np.nan_to_num(u), 0); cv = np.nancumsum(np.nan_to_num(v), 0)
adv = np.full((NT, S), np.nan, "float32"); upd = np.full((NT, S), np.nan, "float32")
for j in range(S):
    a = age[:, j]; ok = ~np.isnan(a) & (a <= 30)
    h = np.where(ok, np.minimum(a, 12), 0).astype(int)            # cap travel window at 12 h
    t_idx = np.arange(NT); s_idx = np.clip(t_idx - h, 0, NT - 1)
    mu = (cu[t_idx, j] - cu[s_idx, j]) / np.maximum(h, 1); mv = (cv[t_idx, j] - cv[s_idx, j]) / np.maximum(h, 1)
    dx_km = -mu * h * 3.6; dy_km = -mv * h * 3.6                 # upwind displacement
    la = st.lat[j] + dy_km / 111.0; lo = st.lon[j] + dx_km / (111.0 * np.cos(np.radians(st.lat[j])))
    pi, pj = pix(la, lo); dsel = ancday[:, j]
    inbox = (la > N0 - NY * RES) & (la < N0) & (lo > W0) & (lo < W0 + NX * RES)
    val = np.where(ok & inbox & (dsel >= 0), TCs[np.clip(dsel, 0, None), pi, pj], np.nan)
    adv[:, j] = val; upd[:, j] = np.hypot(dx_km, dy_km)
clim_st = clim[si, sj]
yr_d = days.year.values
clim23_st = np.nanmean(TC[yr_d == 2023], 0)[si, sj]; clim24_st = np.nanmean(TC[yr_d == 2024], 0)[si, sj]
cityfrac_d = np.isfinite(TC).mean((1, 2))                                   # share of valid (QA>=0.75) pixels in the city window per day
pixvalid_d = np.isfinite(TC[:, si, sj])                                     # station pixel valid on that day (before smoothing)
anc_cityfrac = np.where(ancday >= 0, cityfrac_d[np.clip(ancday, 0, None)], np.nan).astype("float32")
ov_day = np.where(hrs >= OVER, dayidx, dayidx - 1)                           # most recent overpass day for each hour
pix_today = np.where(ov_day[:, None] >= 0, pixvalid_d[np.clip(ov_day, 0, None)], False).astype("float32")

# ---------------- solar geometry ----------------
def solar_elev(t, la, lo):
    doy = t.dayofyear.values[:, None]; hr = (t.hour.values + t.minute.values / 60)[:, None]
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = 0.006918 - 0.399912*np.cos(g) + 0.070257*np.sin(g) - 0.006758*np.cos(2*g) + 0.000907*np.sin(2*g) - 0.002697*np.cos(3*g) + 0.00148*np.sin(3*g)
    eqt = 229.18 * (0.000075 + 0.001868*np.cos(g) - 0.032077*np.sin(g) - 0.014615*np.cos(2*g) - 0.040849*np.sin(2*g))
    tst = hr * 60 + eqt + 4 * lo[None, :]; ha = np.radians(tst / 4 - 180)
    lr = np.radians(la)[None, :]
    return np.degrees(np.arcsin(np.sin(lr)*np.sin(decl) + np.cos(lr)*np.cos(decl)*np.cos(ha)))
elev = solar_elev(times, st.lat.values, st.lon.values).astype("float32")

# ---------------- assemble long table ----------------
blh = e5["blh"]; ws = np.hypot(u, v)
MW = 46.0055e6                                                    # ug/mol
F = dict(
    obs=obs, cf_no2=cf_no2, cf_o3=cf_o3, cf_co=cf_co, cf_pm=cf_pm,
    blh=blh, u10=u, v10=v, ws=ws, t2m=e5["t2m"] - 273.15, sp=e5["sp"] / 100, vent=blh * ws,
    elev=elev, anc_col=anc * 1e6, anc_age=age, adv_col=adv * 1e6, up_dist=upd,
    trap=anc * MW / np.maximum(blh, 20),                          # column / mixed-layer depth -> ug/m3 (box model)
    trap_adv=adv * MW / np.maximum(blh, 20),
    clim_col=np.broadcast_to(clim_st * 1e6, (NT, S)).astype("float32"),
    clim23_col=np.broadcast_to(clim23_st * 1e6, (NT, S)).astype("float32"), clim24_col=np.broadcast_to(clim24_st * 1e6, (NT, S)).astype("float32"),
    anc_cityfrac=anc_cityfrac, pix_today=pix_today,
)
lst = (times + pd.Timedelta(hours=5.5))                          # IST wall clock of the midpoint
tab = pd.DataFrame({k: np.asarray(x, "float32").ravel() for k, x in F.items()})
tab["t"] = np.repeat(np.arange(NT), S); tab["s"] = np.tile(np.arange(S), NT)
tab["hour_ist"] = np.repeat(lst.hour.values, S); tab["doy"] = np.repeat(lst.dayofyear.values, S)
tab["dow"] = np.repeat(lst.dayofweek.values, S); tab["year"] = np.repeat(lst.year.values, S)
tab["month"] = np.repeat(lst.month.values, S)
tab["night"] = (tab.elev < 0).astype("int8")
tab.to_parquet(f"{OUTD}/table.parquet")
np.save(f"{OUTD}/obs.npy", obs); np.save(f"{OUTD}/cf_no2.npy", cf_no2.astype("float32"))
print("stations", S, "rows", len(tab), "obs coverage", np.isfinite(obs).mean().round(3))
print(tab.describe().T[["mean", "50%", "count"]].round(3).to_string())
