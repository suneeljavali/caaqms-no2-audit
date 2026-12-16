# Compare fold schemes (random, spatial blocks, 5-km buffer) on identical night-time station-hours (Reviewer 2, comment 3).
import pandas as pd, numpy as np, os, json
O = "./data/out"; R = "./results"; rows = []
MODELS = ["cf_raw", "cf_lin", "clim_ref", "snapshot", "ml_plain_nonet", "ours_nonet", "idw", "cf_resid_idw", "netmean_ref", "nn_ref", "ml_plain", "ours"]
for c in ["delhi", "mumbai", "hyderabad", "bengaluru", "chennai", "kolkata"]:
    d = f"{O}/{c}_unit"; F = {"random": "preds_final_log.parquet", "spatial": "preds_final_log_spatial.parquet", "buffer5km": "preds_final_log_buf5.parquet"}
    if not all(os.path.exists(f"{d}/{f}") for f in F.values()): continue
    P = {k: pd.read_parquet(f"{d}/{f}") for k, f in F.items()}
    keys = None
    for k, p in P.items():
        q = p[(p.night == 1) & p.obs.notna()].dropna(subset=[m for m in MODELS if m in p])
        kk = set(zip(q.t, q.s)); keys = kk if keys is None else keys & kk
    for k, p in P.items():
        q = p[(p.night == 1)].set_index(["t", "s"]); q = q.loc[sorted(keys)]
        nn = q.groupby("s").nn_train_km.first()
        for m in MODELS:
            if m not in q: continue
            e = q[m] - q.obs
            rows.append(dict(city=c.capitalize(), scheme=k, model=m, n=len(q), stations=int(q.index.get_level_values("s").nunique()),
                             nn_km_median=float(nn.median()), RMSE=float(np.sqrt(np.mean(e ** 2))), Bias=float(e.mean()),
                             R2=float(1 - np.sum(e ** 2) / np.sum((q.obs - q.obs.mean()) ** 2))))
D = pd.DataFrame(rows); D.to_csv(f"{R}/fold_schemes_identical_hours.csv", index=False)
print(D.pivot_table(index=["city", "model"], columns="scheme", values="RMSE").round(1).to_string())
