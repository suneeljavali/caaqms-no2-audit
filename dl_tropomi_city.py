# TROPOMI OFFL L2 NO2 tropospheric column over Delhi NCR (window read from MEEO COG mirror)
import rasterio, re, urllib.request, numpy as np, os, datetime as dt, sys, json
CITY = sys.argv[1]; DAYS = None; CFG = json.load(open(f"./data/cities/{CITY}/config.json"))
from rasterio.windows import from_bounds
from concurrent.futures import ThreadPoolExecutor
os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".tif"
B = "https://meeo-s5p.s3.amazonaws.com/"
OUT = f"./data/cities/{CITY}/tropomi"; os.makedirs(OUT, exist_ok=True)
BOX = tuple(CFG["box"])  # W,S,E,N
def read(key):
    with rasterio.open("/vsicurl/" + B + key) as s:
        w = from_bounds(*BOX, s.transform)
        w = rasterio.windows.Window(int(round(w.col_off)), int(round(w.row_off)), 57, 50)  # fixed 0.035 deg grid
        return s.read(1, window=w, boundless=True, fill_value=s.nodata or -9999).astype("float32")
def day(d):
    fn = f"{OUT}/{d:%Y%m%d}.npz"
    if os.path.exists(fn): return
    for k in range(3):
        try:
            x = urllib.request.urlopen(B + f"?list-type=2&prefix=COGT/OFFL/L2__NO2___/{d:%Y/%m/%d}/", timeout=60).read().decode()
            break
        except Exception: x = ""
    keys = re.findall(r"<Key>([^<]*PRODUCT_nitrogendioxide_tropospheric_column_4326\.tif)</Key>", x)
    cols, qas, times = [], [], []
    for k in keys:
        st = re.search(r"____(\d{8}T\d{6})_", k).group(1)
        t = dt.datetime.strptime(st, "%Y%m%dT%H%M%S")
        if not (CFG['overpass_utc'] - 3 <= t.hour <= CFG['overpass_utc'] + 1): continue          # orbits starting 05-09 UTC can cross Delhi near 08 UTC
        try:
            c = read(k); q = read(k.replace("PRODUCT_nitrogendioxide_tropospheric_column", "PRODUCT_qa_value"))
        except Exception as e:
            print("err", k, e, flush=True); continue
        good = (c > -1) & (q >= 75 if q.max() > 1.5 else q >= 0.75)
        if good.sum() == 0: continue
        cols.append(np.where(good, c, np.nan)); times.append(k.split("/")[-1])
    if cols:
        np.savez_compressed(fn, col=np.nanmean(np.stack(cols), 0).astype("float32"), times=np.array(times))
    else:
        np.savez_compressed(fn, col=np.full((1, 1), np.nan, "float32"), times=np.array([]))
# save grid once
if not os.path.exists(f"{OUT}/grid.npz"):
    x = urllib.request.urlopen(B + "?list-type=2&prefix=COGT/OFFL/L2__NO2___/2024/01/15/").read().decode()
    k = [k for k in re.findall(r"<Key>([^<]*)", x) if k.endswith("tropospheric_column_4326.tif")][0]
    with rasterio.open("/vsicurl/" + B + k) as s:
        w = from_bounds(*BOX, s.transform); tr = s.window_transform(w)
        np.savez(f"{OUT}/grid.npz", transform=np.array(tr)[:6], h=int(round(w.height)), wdt=int(round(w.width)))
days = [dt.date(2023, 1, 1) + dt.timedelta(days=i) for i in range(731)]
with ThreadPoolExecutor(8) as ex:
    for i, _ in enumerate(ex.map(day, days)):
        if i % 50 == 0: print("day", i, flush=True)
print("DONE")
