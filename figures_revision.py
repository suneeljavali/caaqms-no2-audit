# Figures 3 and 4 of the revised manuscript from the collected benchmark results.
import os, glob as _glob, pathlib, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK)]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime)).read_text(encoding="utf-8"))
except (OSError, ValueError):
    apply_figure_style = lambda **k: None; panel_letter = lambda *a, **k: None
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
O = "./data/out"; R = "./results"; FIG = os.environ.get("FIG_OUT", "./figures"); os.makedirs(FIG, exist_ok=True)
CITIES = ["delhi", "mumbai", "hyderabad", "bengaluru", "chennai", "kolkata"]
apply_figure_style()
# ---------- Figure 3: diurnal cycles (confirmatory, corrected), all station-hours and complete station-days
fig, axs = plt.subplots(2, 3, figsize=(6.8, 4.4), sharex=True)
col = {"obs": "k", "snapshot": "#d55e00", "cf_raw": "#009e73", "ml_plain_nonet": "#0072b2"}
lab = {"obs": "Observed", "snapshot": "Day-only snapshot", "cf_raw": "GEOS-CF raw", "ml_plain_nonet": "LightGBM (met + CTM)"}
for ax, c in zip(axs.ravel(), CITIES):
    d = pd.read_csv(f"{O}/{c}_unit/eval3_diurnal_final.csv", header=[0, 1], index_col=0)
    h = d.index.values.astype(int)
    ax.axvspan(-0.5, 5.5, color="0.92", lw=0); ax.axvspan(18.5, 23.5, color="0.92", lw=0)
    for m in ["cf_raw", "ml_plain_nonet", "snapshot", "obs"]:
        ax.plot(h, d[("all", m)].values, color=col[m], lw=1.6 if m == "obs" else 1.1, label=lab[m])
    ax.plot(h, d[("complete_days", "obs")].values, color="k", lw=0.9, ls="--", label="Observed, complete station-days")
    ax.set_title(c.capitalize(), fontsize=9); ax.set_xlim(-0.5, 23.5); ax.set_xticks([0, 6, 12, 18])
for ax in axs[1]: ax.set_xlabel("Hour (IST)")
for ax in axs[:, 0]: ax.set_ylabel("NO$_2$ (µg m$^{-3}$)")
h_, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.04)); fig.tight_layout(rect=(0, 0.07, 1, 1))
# Methods:
# 1. Confirmatory setting (trained on 2023, tested on 2024 at held-out stations; random station folds; unit-corrected data).
# 2. Solid lines: mean over all held-out station-hours with an observation at each hour of day (sample differs between hours).
# 3. Dashed line: observed mean over station-days with observations in all 24 hours (fixed sample across hours).
# 4. The snapshot is the 13:30 IST overpass-hour estimate held until the next overpass, so hours before 13:30 carry the previous day's value.
# 5. Shaded hours are mostly night.
fig.savefig(f"{FIG}/Figure3_diurnal.png"); print("fig3", {k: v for k, v in render_check(fig, final_width_in=6.8, min_pt=7).items() if v}); plt.close(fig)
# ---------- Figure 4: satellite block and ablations
C = pd.read_csv(f"{R}/all_contrasts.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 4.0), gridspec_kw=dict(width_ratios=[1, 1.15]))
SETS = ["Within 2023", "Within 2024", "2023→2024"]
rows = [(c.capitalize(), s) for c in CITIES for s in SETS]
y = np.arange(len(rows))[::-1]; XL = (-8, 16)
for i, (c, s) in enumerate(rows):
    for var, mk, off in (("corrected", "o", 0.12), ("raw", "o", -0.12)):
        q = C[(C.city == c) & (C.setting == s) & (C.variant == var) & (C.contrast == "ours_nonet - ml_plain_mono_nonet")]
        if not len(q): continue
        q = q.iloc[0]; sig = q.ci_station_lo > 0 or q.ci_station_hi < 0
        cl = "#0072b2" if var == "corrected" else "0.55"; hi_ = min(q.ci_station_hi, XL[1]); lo_ = max(q.ci_station_lo, XL[0])
        a.plot([lo_, hi_], [y[i] + off] * 2, color=cl, lw=1)
        if q.ci_station_hi > XL[1]: a.plot(XL[1], y[i] + off, ">", ms=3, color=cl)
        a.plot(q.dRMSE, y[i] + off, mk, ms=4, mfc=("#0072b2" if var == "corrected" else "white"), mec=("#0072b2" if var == "corrected" else "0.45"))
a.set_xlim(XL[0] - 0.5, XL[1] + 1); a.axvline(0, color="0.5", lw=0.8); a.set_yticks(y); a.set_yticklabels([f"{c}, {s}" for c, s in rows], fontsize=7)
a.set_xlabel("ΔRMSE, TROPOMI/physics block (µg m$^{-3}$)"); a.set_title("Satellite block, matched constraints", fontsize=9)
a.plot([], [], "o", ms=4, color="#0072b2", label="Corrected"); a.plot([], [], "o", ms=4, mfc="white", mec="0.45", label="Raw"); a.legend(fontsize=7, loc="lower right")
panel_letter(a, "a")
AB = [("ml_plain_mono_nonet - ml_plain_nonet", "Constraints only", "#7f7f7f"), ("anchor_mono_nonet - ml_plain_mono_nonet", "Raw anchor", "#e69f00"),
      ("ours_nonet - anchor_mono_nonet", "Trapping + advection", "#cc79a7"), ("ours_nonet - ml_plain_mono_nonet", "Full block", "#0072b2"),
      ("ours - ml_plain", "Full block, network", "#56b4e9"), ("tc_nonet - ml_plain_nonet", "Time-contiguous", "#009e73")]
yy = np.arange(len(CITIES))[::-1]
for j, (cn, lb, colr) in enumerate(AB):
    for i, c in enumerate(CITIES):
        q = C[(C.city == c.capitalize()) & (C.setting == "2023→2024") & (C.variant == "corrected") & (C.contrast == cn)]
        if not len(q): continue
        q = q.iloc[0]; yv = yy[i] + 0.36 - j * 0.145
        b.plot([max(q.ci_station_lo, XL[0]), min(q.ci_station_hi, XL[1])], [yv] * 2, color=colr, lw=1); b.plot(q.dRMSE, yv, "o", ms=3.5, color=colr, label=lb if i == 0 else None)
        if q.ci_station_hi > XL[1]: b.plot(XL[1], yv, ">", ms=3, color=colr)
b.set_xlim(XL[0] - 0.5, XL[1] + 1); b.axvline(0, color="0.5", lw=0.8); b.set_yticks(yy); b.set_yticklabels([c.capitalize() for c in CITIES], fontsize=8)
b.set_xlabel("ΔRMSE vs. matched baseline (µg m$^{-3}$)"); b.set_title("Ablations, 2023→2024, corrected", fontsize=9)
b.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
panel_letter(b, "b"); fig.tight_layout()
# Methods:
# 1. Night-time RMSE differences on identical held-out station-hours (common sample of all estimators); positive = the first model is worse.
# 2. (a) TROPOMI/physics block added to the monotone-constrained met + CTM model, for 6 cities x 3 settings; filled = corrected targets, open = raw targets.
# 3. (b) Confirmatory setting, corrected targets: each ablation compared with its matched baseline (same constraints, same information setting).
# 4. Bars: 95% intervals from 1000 bootstrap resamples of whole stations; arrowheads mark intervals cut at +16 (Chennai; full values in Table S10).
fig.savefig(f"{FIG}/Figure4_satellite_ablation.png"); print("fig4", {k: v for k, v in render_check(fig, final_width_in=6.8, min_pt=6.5).items() if v}); plt.close(fig)
# ---------- Figure S2: diurnal cycles on complete station-days, with sample sizes
fig, axs = plt.subplots(2, 3, figsize=(6.8, 4.4), sharex=True)
for ax, c in zip(axs.ravel(), CITIES):
    d = pd.read_csv(f"{O}/{c}_unit/eval3_diurnal_final.csv", header=[0, 1], index_col=0); h = d.index.values.astype(int)
    for mname in ["cf_raw", "ml_plain_nonet", "snapshot", "obs"]:
        ax.plot(h, d[("complete_days", mname)].values, color=col[mname], lw=1.6 if mname == "obs" else 1.1, label=lab[mname])
    n = int(d[("complete_days", "n")].iloc[0]); na = int(d[("all", "n")].min()); nb = int(d[("all", "n")].max())
    ax.set_title(f"{c.capitalize()}\ncomplete {n}/h; all {na}–{nb}/h", fontsize=7); ax.set_xlim(-0.5, 23.5); ax.set_xticks([0, 6, 12, 18])
for ax in axs[1]: ax.set_xlabel("Hour (IST)")
for ax in axs[:, 0]: ax.set_ylabel("NO$_2$ (µg m$^{-3}$)")
h_, l_ = axs[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.04)); fig.tight_layout(rect=(0, 0.08, 1, 1))
# Methods:
# 1. Confirmatory setting, corrected targets; station-days with observations in all 24 hours only (identical sample at every hour).
# 2. Titles give station-hours per hour on complete days and the range per hour over all station-hours.
fig.savefig(f"{FIG}/FigureS2_diurnal_complete_days.png"); print("figS2", {k: v for k, v in render_check(fig, final_width_in=6.8, min_pt=6.5).items() if v}); plt.close(fig)
