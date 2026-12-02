# -*- coding: utf-8 -*-
"""
43d. 生成 Fig. 4 方案 B 预览图（上：全年 44 站逐日三线；下：全年 52 周配对 ΔRMSE 柱状图，600 DPI）
"""
import os
import gc
import warnings
import numpy as np
import pandas as pd
import joblib
import chinese_calendar as conc
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 4.2,
    "ytick.major.size": 4.2,
})

BASE_DIR = "/home/wangzonghan/bisheshuju"
DATA_FILE = f"{BASE_DIR}/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet"
HOURLY_MODEL_PATH = f"{BASE_DIR}/Results/Models_随机森林/best_rf_model_terrain.pkl"
HOURLY_FEAT_PATH = f"{BASE_DIR}/Results/Models_随机森林/best_features_list_terrain.pkl"
DAILY_PRED_CSV = f"{BASE_DIR}/Results/Models_对照组_日均RF/Daily_Model_Test_Results_14808.csv"

TS_CSV = "/home/wangzonghan/1/EP_Fig1_Fig4_Stats/EP_44Stations_Daily_TimeSeries_2025.csv"
WEEKLY_CSV = "/home/wangzonghan/1/EP_Fig1_Fig4_Stats/EP_44Stations_Weekly_RMSE_2025.csv"
OUT_PNG = "/home/wangzonghan/1/EP_Figures/Fig4_OptionB.png"

def batch_predict(model, X, batch_size=25000):
    preds = []
    for i in range(0, X.shape[0], batch_size):
        bp = model.predict(X[i:i+batch_size])
        if hasattr(bp, "get"):
            bp = bp.get()
        elif hasattr(bp, "to_numpy"):
            bp = bp.to_numpy()
        preds.extend(bp)
    return np.array(preds, dtype=np.float64)

# 1. 复现 44 留出站 14,808 站-日真值预测
df_hourly = pd.read_parquet(DATA_FILE)
df_hourly["date"] = pd.to_datetime(df_hourly["date"])
if "month" not in df_hourly.columns:
    df_hourly["month"] = df_hourly["date"].dt.month
    df_hourly["day_of_week"] = df_hourly["date"].dt.dayofweek
    df_hourly["is_weekend"] = df_hourly["day_of_week"].isin([5, 6]).astype(int)
    df_hourly["season"] = (df_hourly["month"] % 12 // 3 + 1).astype(int)
    df_hourly["is_holiday"] = df_hourly["date"].apply(lambda x: 1 if conc.is_holiday(x) else 0)

sites_info = df_hourly[["site_code", "lon", "lat"]].drop_duplicates().reset_index(drop=True)
kmeans = KMeans(n_clusters=int(len(sites_info) * 0.15), random_state=42)
sites_info["cluster"] = kmeans.fit_predict(sites_info[["lon", "lat"]])
test_sites = (
    sites_info.groupby("cluster")
    .apply(lambda g: g.sample(1, random_state=42))["site_code"]
    .values
)

test_df = df_hourly[df_hourly["site_code"].isin(test_sites)].copy()
del df_hourly
gc.collect()

hr_model = joblib.load(HOURLY_MODEL_PATH)
hr_feats = joblib.load(HOURLY_FEAT_PATH)
test_df["pred_hourly"] = batch_predict(hr_model, test_df[hr_feats].astype("float32").values)
del hr_model
gc.collect()

daily_agg = (
    test_df.groupby(["date", "site_code"])
    .agg(obs_daily=("pm25_hourly", "mean"), pred_hourly_agg=("pred_hourly", "mean"))
    .reset_index()
)
df_dir = pd.read_csv(DAILY_PRED_CSV)
df_dir["date"] = pd.to_datetime(df_dir["date"])
daily_agg = pd.merge(
    daily_agg,
    df_dir[["date", "site_code", "predicted_pm25"]].rename(columns={"predicted_pm25": "pred_direct_daily"}),
    on=["date", "site_code"],
    how="inner",
)

# 按 7 天固定周箱计算 2025 全年 52 周配对站-日 RMSE
daily_agg["doy"] = daily_agg["date"].dt.dayofyear
daily_agg["week_idx"] = np.minimum((daily_agg["doy"] - 1) // 7, 51)
w_rows = []
for wk, g in daily_agg.groupby("week_idx"):
    r_h = float(np.sqrt(mean_squared_error(g["obs_daily"], g["pred_hourly_agg"])))
    r_d = float(np.sqrt(mean_squared_error(g["obs_daily"], g["pred_direct_daily"])))
    w_rows.append({
        "week_idx": int(wk) + 1,
        "mid_date": g["date"].min() + (g["date"].max() - g["date"].min()) / 2,
        "n_station_days": int(len(g)),
        "rmse_hourly": r_h,
        "rmse_direct": r_d,
        "drmse": r_d - r_h,
    })
wdf = pd.DataFrame(w_rows)
wdf.to_csv(WEEKLY_CSV, index=False)
wins = int((wdf["drmse"] > 0).sum())
print(f"Weekly ΔRMSE > 0 (Hourly better): {wins}/{len(wdf)} weeks, mean ΔRMSE = {wdf['drmse'].mean():+.2f}, max = {wdf['drmse'].max():+.2f}")

# 2. 绘制方案 B 双面板图
ts_df = pd.read_csv(TS_CSV)
ts_df["date"] = pd.to_datetime(ts_df["date"])
ts_df = ts_df.sort_values("date").reset_index(drop=True)

C_OBS = "#4D4D4D"
C_HOURLY = "#0072B2"
C_DIRECT = "#D62728"

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(10.2, 5.8), dpi=600, sharex=True,
    gridspec_kw={"height_ratios": [1.65, 1.0], "hspace": 0.10}
)
fig.patch.set_facecolor("white")

# Panel (a): Full-year 3-line daily series
l1, = ax1.plot(ts_df["date"], ts_df["obs_mean"], color=C_OBS, lw=1.20, zorder=3, label="Observed")
l2, = ax1.plot(ts_df["date"], ts_df["hourly_agg_mean"], color=C_HOURLY, lw=1.25, zorder=4, label="Hourly-to-daily")
l3, = ax1.plot(ts_df["date"], ts_df["direct_daily_mean"], color=C_DIRECT, lw=1.15, ls="--", zorder=5, label="Direct daily")

ax1.axhline(75.0, color="#666666", lw=0.95, ls=":", zorder=2)
ax1.text(
    pd.Timestamp("2025-07-02"), 77.5,
    r"GB 3095-2012 Class II (75 $\mathrm{\mu g/m^3}$)",
    fontsize=10.8, color="#333333", ha="center", va="bottom"
)
ax1.set_ylim(0, 112)
ax1.set_yticks([0, 25, 50, 75, 100])
ax1.set_ylabel(r"Daily $\mathrm{PM_{2.5}}$ ($\mathrm{\mu g/m^3}$)", fontsize=12.5, labelpad=6)
ax1.tick_params(axis="both", labelsize=11.0, pad=4)
ax1.text(0.012, 0.94, "(a)", transform=ax1.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")

ax1.legend(
    handles=[l1, l2, l3],
    loc="lower center", bbox_to_anchor=(0.50, 1.025),
    ncol=3, frameon=False, fontsize=12.5,
    handlelength=2.6, handletextpad=0.5, columnspacing=2.4,
)

# Panel (b): Weekly station-day RMSE reduction (Direct - Hourly)
bar_colors = [C_HOURLY if v >= 0 else C_DIRECT for v in wdf["drmse"]]
ax2.bar(wdf["mid_date"], wdf["drmse"], width=5.2, color=bar_colors, edgecolor="none", alpha=0.88, zorder=3)
ax2.axhline(0.0, color="#000000", lw=0.90, zorder=4)

ymax = max(2.6, float(np.ceil(wdf["drmse"].max() * 1.18 * 2) / 2))
ymin = min(-1.0, float(np.floor(wdf["drmse"].min() * 1.25 * 2) / 2))
ax2.set_ylim(ymin, ymax)
ax2.set_ylabel(r"Weekly $\Delta$RMSE ($\mathrm{\mu g/m^3}$)", fontsize=12.5, labelpad=6)
ax2.set_xlabel("Month (2025)", fontsize=12.5, labelpad=6)
ax2.tick_params(axis="both", labelsize=11.0, pad=4)
ax2.text(0.012, 0.92, "(b)", transform=ax2.transAxes, fontsize=12.5, fontweight="bold", va="top", ha="left")
ax2.text(
    0.988, 0.91,
    f"Hourly-to-daily lower RMSE in {wins}/52 weeks",
    transform=ax2.transAxes, fontsize=10.5, color="#1A3A5C", ha="right", va="top"
)

ax2.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

for ax in (ax1, ax2):
    for spine in ax.spines.values():
        spine.set_color("#000000")
        spine.set_linewidth(1.0)

fig.savefig(OUT_PNG, dpi=600, bbox_inches="tight", pad_inches=0.06, facecolor="white")
plt.close(fig)
print(f"Saved Option B preview: {OUT_PNG}")
