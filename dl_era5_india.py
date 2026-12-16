# ERA5 hourly BLH, u10, v10, t2m, sp (NSF NCAR mirror on AWS), read once per file over an all-India window by HTTP
# range reads, then cut to each city window exactly as dl_era5_city.py did (lat in [S,N], lon in [W,E]).
import fsspec, h5py, numpy as np, os, json, calendar
from concurrent.futures import ThreadPoolExecutor
CITIES = ["delhi", "mumbai", "hyderabad", "bengaluru", "chennai", "kolkata"]
CFG = {c: json.load(open(f"./data/cities/{c}/config.json"))["box"] for c in CITIES}
V = {"159_blh": "BLH", "165_10u": "VAR_10U", "166_10v": "VAR_10V", "167_2t": "VAR_2T", "134_sp": "SP"}
def job(a):
    ym, code = a
    outs = {c: f"./data/cities/{c}/era5/{code}_{ym}.npz" for c in CITIES}
    if all(os.path.exists(f) for f in outs.values()): return
    y, m = int(ym[:4]), int(ym[4:]); nd = calendar.monthrange(y, m)[1]
    u = f"https://nsf-ncar-era5.s3.amazonaws.com/e5.oper.an.sfc/{ym}/e5.oper.an.sfc.128_{code}.ll025sc.{ym}0100_{ym}{nd:02d}23.nc"
    for k in range(4):
        try:
            f = h5py.File(fsspec.open(u, block_size=2**22, client_kwargs={"trust_env": True}).open(), "r")
            lat = f["latitude"][:]; lon = f["longitude"][:]
            la = np.where((lat >= 11) & (lat <= 30.5))[0]; lo = np.where((lon >= 71) & (lon <= 90.5))[0]
            v = [x for x in f.keys() if x.upper() == V[code] or x == V[code]][0]
            A = f[v][:, la.min():la.max() + 1, lo.min():lo.max() + 1]; t = f["time"][:]
            glat, glon = lat[la.min():la.max() + 1], lon[lo.min():lo.max() + 1]
            for c, (W, S_, E, N) in CFG.items():
                os.makedirs(os.path.dirname(outs[c]), exist_ok=True)
                a1 = np.where((glat >= S_) & (glat <= N))[0]; o1 = np.where((glon >= W) & (glon <= E))[0]
                np.savez_compressed(outs[c], data=A[:, a1.min():a1.max() + 1, o1.min():o1.max() + 1].astype("float32"), time=t,
                                    lat=glat[a1.min():a1.max() + 1], lon=glon[o1.min():o1.max() + 1])
            print("ok", ym, code, flush=True); return
        except Exception as e: print("retry", ym, code, e, flush=True)
jobs = [(f"{y}{m:02d}", c) for y in (2023, 2024) for m in range(1, 13) for c in V]
with ThreadPoolExecutor(4) as ex: list(ex.map(job, jobs))
print("ERA5DONE")
