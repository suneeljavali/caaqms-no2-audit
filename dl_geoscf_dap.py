# GEOS-CF v1 hourly surface (aqc_tavg_1hr) from the NCCS OPeNDAP aggregation over an all-India window, in 24-h requests,
# then cut to each city window as dl_geoscf_multi.py did. Values match the portal's per-hour rpl files (checked 2023-01-01 00:30Z).
import netCDF4, numpy as np, json, os, datetime as dt, time, threading
from concurrent.futures import ThreadPoolExecutor
U = "https://opendap.nccs.nasa.gov/dods/gmao/geos-cf/assim/aqc_tavg_1hr_g1440x721_v1"
D = "./data/cities"; CITIES = ["delhi", "mumbai", "hyderabad", "bengaluru", "chennai", "kolkata"]
d0 = netCDF4.Dataset(U); lat = d0["lat"][:].data; lon = d0["lon"][:].data; tt = d0["time"][:]
i0 = int(np.argmin(np.abs(tt - netCDF4.date2num(dt.datetime(2023, 1, 1, 0, 30), d0["time"].units))))
LA0, LA1, LO0, LO1 = 404, 482, 1004, 1082                     # 11-29.5 N, 71-90.5 E
NT = 731 * 24; VARS = ["no2", "o3", "co", "pm25_rh35_gcc"]
CACHE = "./data/geoscf_india.npy"
A = np.lib.format.open_memmap(CACHE, mode="r+") if os.path.exists(CACHE) else np.lib.format.open_memmap(CACHE, mode="w+", dtype="float32", shape=(NT, 4, LA1 - LA0, LO1 - LO0))
if not os.path.exists(CACHE + ".done.npy"): done = np.zeros((4, 731), bool)
else: done = np.load(CACHE + ".done.npy")
loc = threading.local(); lock = threading.Lock()
def job(a):
    k, day = a
    if done[k, day]: return
    if not hasattr(loc, "d"): loc.d = netCDF4.Dataset(U)
    for tr in range(6):
        try:
            x = loc.d[VARS[k]][i0 + day * 24:i0 + day * 24 + 24, 0, LA0:LA1, LO0:LO1]
            A[day * 24:day * 24 + 24, k] = np.ma.filled(x.astype("float32"), np.nan); done[k, day] = True; return
        except Exception as ex:
            time.sleep(5 * (tr + 1));
            try: loc.d = netCDF4.Dataset(U)
            except Exception: pass
    print("FAIL", VARS[k], day, flush=True)
jobs = [(k, day) for day in range(731) for k in range(4)]
with ThreadPoolExecutor(6) as ex:
    for i, _ in enumerate(ex.map(job, jobs)):
        if i % 200 == 0:
            with lock: np.save(CACHE + ".done.npy", done); A.flush()
            print("jobs", i, flush=True)
np.save(CACHE + ".done.npy", done); A.flush()
A[A > 1e10] = np.nan
glat, glon = lat[LA0:LA1], lon[LO0:LO1]
for c in CITIES:
    b = json.load(open(f"{D}/{c}/config.json"))["box"]; out = f"{D}/{c}/geoscf"; os.makedirs(out, exist_ok=True)
    la = np.where((glat >= b[1]) & (glat <= b[3]))[0]; lo = np.where((glon >= b[0]) & (glon <= b[2]))[0]
    np.savez(f"{out}/grid.npz", lat=glat[la], lon=glon[lo], vars=np.array(["NO2", "O3", "CO", "PM25"]))
    S = np.asarray(A[:, :, la.min():la.max() + 1, lo.min():lo.max() + 1])
    for i in range(731):
        dd = dt.date(2023, 1, 1) + dt.timedelta(days=i); np.save(f"{out}/{dd:%Y%m%d}.npy", S[i * 24:(i + 1) * 24])
    print("CITY", c, S.shape, np.isfinite(S).mean(), flush=True)
print("missing jobs", int((~done).sum())); print("CFDONE")
