# -*- coding: utf-8 -*-
"""
===============================================================================
43. EP 补充实验：Fig. 1 规范重绘、44 站全年三线时序、配对正态性诊断与非春节雾霾案例核查
===============================================================================
用途：
  一次性补齐《Environmental Pollution》修改实施方案中剩余 4 项依赖服务器原始数据的任务，
  无需重新训练任何模型，预计运行时间 30-90 秒：
    1) 重绘 Fig. 1 (Fig1_StudyArea_SpatialSplit_EP.png, 300 dpi)：
       - 合并原附录 Fig. S4 进入正文：254 个训练/验证站（白色圆点）+ 44 个空间留出测试站（红色五角星）
       - 加粗省界、稀疏经度标注（隔一度标注：115°E, 117°E, 119°E, 121°E, 123°E）
       - 删除红色研究区边界框、删除右上角冗余文字框、删除 "Land Elevation" 字样
       - 高程色标单位 "m" 置于 1400 最右侧，图例仅保留两类站点并置于右上角海域空白处
    2) 导出 44 站 2025 全年逐日三线序列 (EP_44Stations_Daily_TimeSeries_2025.csv)
       并绘制新 Fig. 4 出版级三线时间序列图 (Fig4_44Stations_Annual_TimeSeries_EP.png, 300 dpi)
    3) 44 站配对 RMSE 差值正态性与非参数稳健检验 (EP_44Stations_Paired_Stats_Diagnostics.json
       及 EP_44Stations_PerStation_Metrics.csv)：
       - Shapiro-Wilk 正态性检验、Wilcoxon 符号秩检验、配对 t 检验、均值/中位数/95% CI
    4) 非春节真实冬季雾霾事件双路径对比核查 (EP_Winter_Haze_Episode_Analysis.json)：
       - 排除春节窗口 (2025-01-28 至 2025-02-04)，评估 2025-01-15 及 Top-5 非春节重污染日
         的双路径 RMSE、ME、超标命中率 (POD/CSI)

输出目录：/home/wangzonghan/bisheshuju/Results/EP_Supplementary_Stats/
===============================================================================
"""

import os
import gc
import json
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import joblib
import chinese_calendar as conc
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

warnings.filterwarnings("ignore")

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif", "Liberation Serif"]
plt.rcParams["axes.unicode_minus"] = False

# =============================================================================
# 0. 基础路径配置（与 40 / 41 / 42 号脚本 100% 对齐）
# =============================================================================
BASE_DIR = "/home/wangzonghan/bisheshuju"
DATA_FILE = f"{BASE_DIR}/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet"

HOURLY_MODEL_PATH = f"{BASE_DIR}/Results/Models_随机森林/best_rf_model_terrain.pkl"
HOURLY_FEAT_PATH = f"{BASE_DIR}/Results/Models_随机森林/best_features_list_terrain.pkl"

DAILY_MODEL_PATH = f"{BASE_DIR}/Results/Models_对照组_日均RF/best_rf_daily_model.pkl"
DAILY_FEAT_PATH = f"{BASE_DIR}/Results/Models_对照组_日均RF/best_features_list_daily.pkl"
DAILY_PRED_CSV = f"{BASE_DIR}/Results/Models_对照组_日均RF/Daily_Model_Test_Results_14808.csv"

DEM_NC_PATH = f"{BASE_DIR}/GEBCO/GEBCO_2025_YRD_1km_with_slope.nc"
PROVINCE_SHP_PATH = "/home/yanchengzhu/Map/GIS/中国_省.shp"

OUTPUT_DIR = f"{BASE_DIR}/Results/EP_Supplementary_Stats"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def batch_predict(model, X, batch_size=25000):
    preds = []
    for i in range(0, X.shape[0], batch_size):
        batch_pred = model.predict(X[i : i + batch_size])
        if hasattr(batch_pred, "get"):
            batch_pred = batch_pred.get()
        elif hasattr(batch_pred, "to_numpy"):
            batch_pred = batch_pred.to_numpy()
        preds.extend(batch_pred)
    return np.array(preds, dtype=np.float64)


def calc_metrics(obs, pred):
    obs = np.asarray(obs, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    return {
        "N": int(len(obs)),
        "Obs_Mean": float(np.mean(obs)),
        "Pred_Mean": float(np.mean(pred)),
        "R2": float(r2_score(obs, pred)) if len(obs) > 2 else np.nan,
        "RMSE": float(np.sqrt(mean_squared_error(obs, pred))),
        "MAE": float(mean_absolute_error(obs, pred)),
        "ME": float(np.mean(pred - obs)),
        "NMB_pct": float(np.sum(pred - obs) / np.sum(obs) * 100.0) if np.sum(obs) > 0 else np.nan,
    }


def calc_exceedance(obs, pred, threshold=75.0):
    obs_e = np.asarray(obs) >= threshold
    pred_e = np.asarray(pred) >= threshold
    tp = int(np.sum(obs_e & pred_e))
    fn = int(np.sum(obs_e & (~pred_e)))
    fp = int(np.sum((~obs_e) & pred_e))
    tn = int(np.sum((~obs_e) & (~pred_e)))
    pod = tp / (tp + fn) * 100.0 if (tp + fn) > 0 else np.nan
    far = fp / (tp + fp) * 100.0 if (tp + fp) > 0 else np.nan
    csi = tp / (tp + fn + fp) * 100.0 if (tp + fn + fp) > 0 else np.nan
    return {
        "Obs_Exceed_Stations": int(tp + fn),
        "TP_Hits": tp,
        "FN_Misses": fn,
        "FP_FalseAlarms": fp,
        "TN": tn,
        "POD_pct": float(pod) if not np.isnan(pod) else None,
        "FAR_pct": float(far) if not np.isnan(far) else None,
        "CSI_pct": float(csi) if not np.isnan(csi) else None,
    }


# =============================================================================
# 1. 重绘出版级 Fig. 1（合并原 S4：254 白点训练站 + 44 红星测试站 + 规范要素）
# =============================================================================
def plot_fig1_study_area(sites_train, sites_test, out_path):
    print("\n[Task 1/4] 正在绘制出版级 Fig. 1 (Study Area & Spatial Split)...")
    import glob
    dem_path = DEM_NC_PATH
    if not os.path.exists(dem_path):
        nc_list = sorted(glob.glob(f"{BASE_DIR}/GEBCO/*.nc"))
        if not nc_list:
            raise FileNotFoundError(f"在 {BASE_DIR}/GEBCO/ 下未找到任何 .nc 地形文件")
        dem_path = nc_list[0]
        print(f"  ℹ️ 自动匹配地形文件: {dem_path}")

    ds = None
    for eng in [None, "netcdf4", "h5netcdf", "scipy"]:
        try:
            ds = xr.open_dataset(dem_path) if eng is None else xr.open_dataset(dem_path, engine=eng)
            break
        except Exception:
            continue
    if ds is None:
        raise RuntimeError(f"所有引擎均无法读取地形文件: {dem_path}")

    lon_name = "lon" if "lon" in ds.coords else "longitude"
    lat_name = "lat" if "lat" in ds.coords else "latitude"
    elev_name = next((v for v in ["z_high", "elevation", "DEM", "dem", "z"] if v in ds.data_vars), list(ds.data_vars)[0])

    lon = ds[lon_name].values
    lat = ds[lat_name].values
    elev = ds[elev_name].values.astype(np.float32)
    ds.close()

    # 海洋像元掩膜（<= 0 m 设为 NaN，底部铺柔和浅海蓝）
    land_elev = np.where(elev > 0, elev, np.nan)

    # 柔和科研地形色带（低地浅绿 -> 浅米黄 -> 浅褐 -> 高山浅灰白，视觉干净不抢站点）
    terrain_cmap = LinearSegmentedColormap.from_list(
        "ep_terrain",
        [
            (0.00, "#CBE2B8"),
            (0.15, "#DCE8BE"),
            (0.35, "#EFE7C2"),
            (0.60, "#D8B994"),
            (0.82, "#B79275"),
            (1.00, "#EFEAE4"),
        ],
    )

    lon_min, lon_max = float(np.min(lon)), float(np.max(lon))
    lat_min, lat_max = float(np.min(lat)), float(np.max(lat))

    fig = plt.figure(figsize=(7.2, 6.8), dpi=300)
    proj = ccrs.PlateCarree()
    ax = fig.add_axes([0.11, 0.16, 0.84, 0.80], projection=proj)
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=proj)

    # 浅海蓝底色
    ax.set_facecolor("#D9EAF4")

    # 地形栅格
    mesh = ax.pcolormesh(
        lon,
        lat,
        land_elev,
        cmap=terrain_cmap,
        vmin=0,
        vmax=1400,
        shading="auto",
        transform=proj,
        zorder=2,
    )

    # 海岸线与加粗省界（批注 FYL-11：省界线画粗一点）
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.75, edgecolor="#3A4A58", zorder=4)
    if os.path.exists(PROVINCE_SHP_PATH):
        provinces = list(shpreader.Reader(PROVINCE_SHP_PATH).geometries())
        ax.add_geometries(
            provinces,
            crs=proj,
            facecolor="none",
            edgecolor="#262626",
            linewidth=1.15,
            zorder=5,
        )
    else:
        ax.add_feature(cfeature.STATES.with_scale("10m"), linewidth=1.15, edgecolor="#262626", zorder=5)

    # 绘制站点（批注 附录最终版-03：灰色训练站改为白色圆点；44 留出站保留红色五角星）
    ax.scatter(
        sites_train["lon"].values,
        sites_train["lat"].values,
        s=26,
        c="#FFFFFF",
        edgecolors="#222222",
        linewidths=0.65,
        marker="o",
        label=f"Training & validation stations (n = {len(sites_train)})",
        transform=proj,
        zorder=7,
    )
    ax.scatter(
        sites_test["lon"].values,
        sites_test["lat"].values,
        s=95,
        c="#D62728",
        edgecolors="#5C0A0A",
        linewidths=0.55,
        marker="*",
        label=f"Held-out test stations (n = {len(sites_test)})",
        transform=proj,
        zorder=9,
    )

    # 经纬度刻度（批注 FYL-10：经度空一度标注 -> 每 2° 标注一次）
    lon_ticks = np.arange(np.ceil(lon_min), np.floor(lon_max) + 0.1, 2.0)
    lat_ticks = np.arange(np.ceil(lat_min * 2) / 2.0, np.floor(lat_max * 2) / 2.0 + 0.1, 1.5)
    ax.set_xticks(lon_ticks, crs=proj)
    ax.set_yticks(lat_ticks, crs=proj)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=False, number_format=".0f"))
    ax.yaxis.set_major_formatter(LatitudeFormatter(number_format=".1f"))
    ax.tick_params(axis="both", which="major", labelsize=10.5, length=4.5, width=0.9, direction="out")
    ax.gridlines(draw_labels=False, xlocs=lon_ticks, ylocs=lat_ticks, linestyle=":", linewidth=0.55, color="#7A8A96", alpha=0.55, zorder=3)

    # 边框加粗规范
    for spine in ax.spines.values():
        spine.set_edgecolor("#222222")
        spine.set_linewidth(1.0)

    # 紧凑图例：置于右上角黄海海域空白处，仅保留监测站点（批注 FYL-08 & FYL-11）
    leg = ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#666666",
        fontsize=9.5,
        borderpad=0.55,
        handletextpad=0.45,
        markerscale=1.0,
    )
    leg.set_zorder(12)
    leg.get_frame().set_linewidth(0.8)

    # 底部横向高程色标（批注 FYL-10：去掉 "Land Elevation" 文字，单位 "m" 放 1400 最右边）
    cax = fig.add_axes([0.15, 0.065, 0.72, 0.026])
    cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="max")
    cbar.set_ticks([0, 200, 400, 600, 800, 1000, 1200, 1400])
    cbar.ax.tick_params(labelsize=9.8, length=3.5, width=0.8)
    cbar.outline.set_linewidth(0.8)
    cax.text(
        1.045,
        0.5,
        "m",
        transform=cax.transAxes,
        va="center",
        ha="left",
        fontsize=10.5,
        fontweight="bold",
        color="#222222",
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print(f"  ✅ 已保存 Fig. 1: {out_path}")


# =============================================================================
# 2. 绘制出版级 Fig. 4（44 站 2025 全年三线时间序列图，批注 FYL-21）
# =============================================================================
def plot_fig4_annual_timeseries(ts_df, out_path):
    print("\n[Task 2/4] 正在绘制出版级 Fig. 4 (44-Station 2025 Annual Time Series)...")
    dates = pd.to_datetime(ts_df["date"])

    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=300)

    # 冬季 (DJF) 淡灰底纹突出重污染高发季
    ax.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-28"), color="#F0F2F5", alpha=0.8, zorder=0)
    ax.axvspan(pd.Timestamp("2025-12-01"), pd.Timestamp("2025-12-31"), color="#F0F2F5", alpha=0.8, zorder=0)

    # 细线：逐日 44 站均值（完全相同的日期与站点集，无差异平滑）
    ax.plot(dates, ts_df["obs_mean"], color="#222222", lw=0.75, alpha=0.35, zorder=2)
    ax.plot(dates, ts_df["hourly_agg_mean"], color="#1F77B4", lw=0.75, alpha=0.35, zorder=3)
    ax.plot(dates, ts_df["direct_daily_mean"], color="#E07B24", lw=0.75, alpha=0.35, zorder=3)

    # 粗线：统一的 7 日居中滑动平均（三线采用完全一致的 7d 窗口）
    ax.plot(
        dates,
        ts_df["obs_roll7"],
        color="#1A1A1A",
        lw=1.75,
        label="Ground Observations (44 held-out stations)",
        zorder=5,
    )
    ax.plot(
        dates,
        ts_df["hourly_agg_roll7"],
        color="#1B6CA8",
        lw=1.65,
        label="Hourly-to-Daily Aggregation (Predict-then-Aggregate)",
        zorder=6,
    )
    ax.plot(
        dates,
        ts_df["direct_daily_roll7"],
        color="#D96B1F",
        lw=1.55,
        linestyle="--",
        label="Direct Daily Training (Smooth-then-Predict)",
        zorder=6,
    )

    # 中国 GB 3095-2012 二级日均标准参考线 (75 ug/m3)
    ax.axhline(75.0, color="#B22222", linestyle=":", linewidth=1.15, alpha=0.85, zorder=4)
    ax.text(
        pd.Timestamp("2025-07-02"),
        77.5,
        "GB 3095-2012 Grade II (75 $\\mu$g m$^{-3}$)",
        color="#B22222",
        fontsize=9.2,
        ha="center",
        va="bottom",
    )

    ax.set_xlim(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))
    ymax = max(120.0, float(np.nanmax(ts_df["obs_mean"])) * 1.08)
    ax.set_ylim(0, ymax)

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlabel("Month in 2025", fontsize=11, fontweight="bold", labelpad=5)
    ax.set_ylabel("Daily Mean PM$_{2.5}$ ($\\mu$g m$^{-3}$)", fontsize=11, fontweight="bold")
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        fontsize=9.0,
        columnspacing=1.2,
        handlelength=2.2,
    )

    # 顶部中段空白区（夏季低值区上方）轻注：细线=逐日值，粗线=7日滑动平均
    ax.text(
        0.50,
        0.95,
        "Thin lines: daily 44-station means  |  Thick lines: 7-day centered moving averages",
        transform=ax.transAxes,
        fontsize=8.3,
        color="#555555",
        va="top",
        ha="center",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print(f"  ✅ 已保存 Fig. 4: {out_path}")


# =============================================================================
# 3. 主流程
# =============================================================================
def main():
    print("=" * 85)
    print("🚀 启动 43 号脚本：Fig. 1 重绘 + 44 站全年时序 + 配对正态性诊断 + 非春节雾霾案例")
    print("=" * 85)

    # 读取 2025 小时数据集并精确复现 254 / 44 空间留出划分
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
    sites_info["spatial_cluster"] = kmeans.fit_predict(sites_info[["lon", "lat"]])
    test_sites = (
        sites_info.groupby("spatial_cluster")
        .apply(lambda x: x.sample(n=1, random_state=42))
        .reset_index(drop=True)["site_code"]
        .tolist()
    )
    sites_test = sites_info[sites_info["site_code"].isin(test_sites)].reset_index(drop=True)
    sites_train = sites_info[~sites_info["site_code"].isin(test_sites)].reset_index(drop=True)
    print(f"✅ 复现空间留出划分: 训练/验证站 = {len(sites_train)}, 留出测试站 = {len(sites_test)}")

    # Task 1: 绘制 Fig. 1
    fig1_path = os.path.join(OUTPUT_DIR, "Fig1_StudyArea_SpatialSplit_EP.png")
    plot_fig1_study_area(sites_train, sites_test, fig1_path)

    # 获取 44 站双路径逐日预测（14,808 站-日）
    test_df_hourly = df_hourly[df_hourly["site_code"].isin(test_sites)].copy()
    del df_hourly
    gc.collect()

    hr_model = joblib.load(HOURLY_MODEL_PATH)
    hr_feats = joblib.load(HOURLY_FEAT_PATH)
    test_df_hourly["pred_hourly"] = batch_predict(
        hr_model, test_df_hourly[hr_feats].astype("float32").values
    )
    del hr_model
    gc.collect()

    daily_agg = (
        test_df_hourly.groupby(["date", "site_code", "lon", "lat"])
        .agg(
            obs_daily=("pm25_hourly", "mean"),
            pred_hourly_agg=("pred_hourly", "mean"),
            valid_hours=("pm25_hourly", "count"),
        )
        .reset_index()
    )

    if os.path.exists(DAILY_PRED_CSV):
        df_dir_csv = pd.read_csv(DAILY_PRED_CSV)
        df_dir_csv["date"] = pd.to_datetime(df_dir_csv["date"])
        daily_agg = pd.merge(
            daily_agg,
            df_dir_csv[["date", "site_code", "predicted_pm25"]].rename(
                columns={"predicted_pm25": "pred_direct_daily"}
            ),
            on=["date", "site_code"],
            how="inner",
        )
    else:
        numeric_cols = test_df_hourly.select_dtypes(include=[np.number]).columns.tolist()
        exclude_cols = ["lon", "lat", "month", "day_of_week", "is_weekend", "season", "is_holiday", "hour", "pred_hourly"]
        cols_to_mean = [c for c in numeric_cols if c not in exclude_cols]
        df_daily_feat = (
            test_df_hourly.groupby(["date", "site_code", "lon", "lat"])[cols_to_mean]
            .mean()
            .reset_index()
        )
        df_daily_feat["month"] = df_daily_feat["date"].dt.month
        df_daily_feat["day_of_week"] = df_daily_feat["date"].dt.dayofweek
        df_daily_feat["is_weekend"] = df_daily_feat["day_of_week"].isin([5, 6]).astype(int)
        df_daily_feat["season"] = (df_daily_feat["month"] % 12 // 3 + 1).astype(int)
        df_daily_feat["is_holiday"] = df_daily_feat["date"].apply(lambda x: 1 if conc.is_holiday(x) else 0)
        dy_model = joblib.load(DAILY_MODEL_PATH)
        dy_feats = joblib.load(DAILY_FEAT_PATH)
        df_daily_feat["pred_direct_daily"] = batch_predict(
            dy_model, df_daily_feat[dy_feats].astype("float32").values
        )
        del dy_model
        gc.collect()
        daily_agg = pd.merge(
            daily_agg,
            df_daily_feat[["date", "site_code", "pred_direct_daily"]],
            on=["date", "site_code"],
            how="inner",
        )

    print(f"✅ 已对齐双路径 44 站逐日测试集: N = {len(daily_agg):,} 站-日")

    # Task 2: 导出 44 站全年逐日三线序列 & 绘制 Fig. 4
    ts_df = (
        daily_agg.groupby("date")
        .agg(
            n_stations=("site_code", "nunique"),
            obs_mean=("obs_daily", "mean"),
            hourly_agg_mean=("pred_hourly_agg", "mean"),
            direct_daily_mean=("pred_direct_daily", "mean"),
            obs_std=("obs_daily", "std"),
            obs_exceed_cnt=("obs_daily", lambda x: int(np.sum(x >= 75.0))),
            hourly_exceed_cnt=("pred_hourly_agg", lambda x: int(np.sum(x >= 75.0))),
            direct_exceed_cnt=("pred_direct_daily", lambda x: int(np.sum(x >= 75.0))),
        )
        .reset_index()
        .sort_values("date")
        .reset_index(drop=True)
    )
    ts_df["obs_roll7"] = ts_df["obs_mean"].rolling(7, center=True, min_periods=4).mean()
    ts_df["hourly_agg_roll7"] = ts_df["hourly_agg_mean"].rolling(7, center=True, min_periods=4).mean()
    ts_df["direct_daily_roll7"] = ts_df["direct_daily_mean"].rolling(7, center=True, min_periods=4).mean()

    ts_csv_path = os.path.join(OUTPUT_DIR, "EP_44Stations_Daily_TimeSeries_2025.csv")
    ts_df.to_csv(ts_csv_path, index=False, encoding="utf-8-sig")
    print(f"  ✅ 已导出全年三线 CSV ({len(ts_df)} 天): {ts_csv_path}")

    fig4_path = os.path.join(OUTPUT_DIR, "Fig4_44Stations_Annual_TimeSeries_EP.png")
    plot_fig4_annual_timeseries(ts_df, fig4_path)

    # Task 3: 44 站配对 RMSE 差值正态性与非参数稳健检验（批注 正文最终版-01）
    print("\n[Task 3/4] 正在计算 44 站配对 RMSE 差值正态性诊断与非参数检验...")
    site_rows = []
    for sc, sdf in daily_agg.groupby("site_code"):
        m_h = calc_metrics(sdf["obs_daily"], sdf["pred_hourly_agg"])
        m_d = calc_metrics(sdf["obs_daily"], sdf["pred_direct_daily"])
        site_rows.append({
            "site_code": sc,
            "lon": float(sdf["lon"].iloc[0]),
            "lat": float(sdf["lat"].iloc[0]),
            "n_days": int(len(sdf)),
            "rmse_hourly": m_h["RMSE"],
            "rmse_direct": m_d["RMSE"],
            "dRMSE_direct_minus_hourly": m_d["RMSE"] - m_h["RMSE"],
            "mae_hourly": m_h["MAE"],
            "mae_direct": m_d["MAE"],
            "dMAE_direct_minus_hourly": m_d["MAE"] - m_h["MAE"],
            "r2_hourly": m_h["R2"],
            "r2_direct": m_d["R2"],
        })
    site_df = pd.DataFrame(site_rows).sort_values("dRMSE_direct_minus_hourly", ascending=False)
    site_csv_path = os.path.join(OUTPUT_DIR, "EP_44Stations_PerStation_Metrics.csv")
    site_df.to_csv(site_csv_path, index=False, encoding="utf-8-sig")

    diffs = site_df["dRMSE_direct_minus_hourly"].values
    shapiro_stat, shapiro_p = stats.shapiro(diffs)
    dagostino_stat, dagostino_p = stats.normaltest(diffs)
    t_stat, t_p = stats.ttest_rel(site_df["rmse_direct"].values, site_df["rmse_hourly"].values)
    w_stat, w_p = stats.wilcoxon(site_df["rmse_direct"].values, site_df["rmse_hourly"].values)

    # 10,000 次站点级 Bootstrap 95% CI（均值 & 中位数）
    rng = np.random.default_rng(42)
    boot_means = np.empty(10000)
    boot_medians = np.empty(10000)
    for b in range(10000):
        samp = rng.choice(diffs, size=len(diffs), replace=True)
        boot_means[b] = np.mean(samp)
        boot_medians[b] = np.median(samp)

    diag_json = {
        "N_Stations": int(len(diffs)),
        "Definition": "dRMSE = RMSE_direct - RMSE_hourly (positive = hourly-to-daily has lower RMSE)",
        "Summary_Stats": {
            "Mean_dRMSE": float(np.mean(diffs)),
            "SD_dRMSE": float(np.std(diffs, ddof=1)),
            "Mean_95CI_Bootstrap": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
            "Median_dRMSE": float(np.median(diffs)),
            "IQR_Q25_Q75": [float(np.percentile(diffs, 25)), float(np.percentile(diffs, 75))],
            "Median_95CI_Bootstrap": [float(np.percentile(boot_medians, 2.5)), float(np.percentile(boot_medians, 97.5))],
            "Min_dRMSE": float(np.min(diffs)),
            "Max_dRMSE": float(np.max(diffs)),
            "Skewness": float(stats.skew(diffs)),
            "Kurtosis_Excess": float(stats.kurtosis(diffs)),
            "Stations_Improved_Count": int(np.sum(diffs > 0)),
            "Stations_Improved_pct": float(np.mean(diffs > 0) * 100.0),
        },
        "Normality_Tests": {
            "Shapiro_Wilk_W": float(shapiro_stat),
            "Shapiro_Wilk_p": float(shapiro_p),
            "Normal_at_0.05": bool(shapiro_p >= 0.05),
            "DAgostino_K2": float(dagostino_stat),
            "DAgostino_p": float(dagostino_p),
        },
        "Paired_Hypothesis_Tests": {
            "Wilcoxon_SignedRank_Stat": float(w_stat),
            "Wilcoxon_SignedRank_p": float(w_p),
            "Paired_Student_t_Stat": float(t_stat),
            "Paired_Student_t_p": float(t_p),
        },
    }
    diag_path = os.path.join(OUTPUT_DIR, "EP_44Stations_Paired_Stats_Diagnostics.json")
    with open(diag_path, "w", encoding="utf-8") as f:
        json.dump(diag_json, f, indent=2, ensure_ascii=False)
    print(f"  ✅ 配对差值诊断完成: Mean dRMSE={np.mean(diffs):.3f}, Median={np.median(diffs):.3f}, "
          f"Shapiro p={shapiro_p:.4g}, Wilcoxon p={w_p:.4g}, Improved={int(np.sum(diffs > 0))}/44")

    # Task 4: 非春节真实冬季雾霾事件核查（批注 FYL-27）
    print("\n[Task 4/4] 正在核查非春节真实冬季雾霾事件（含 2025-01-15 及 Top-5 非春节重污染日）...")
    spring_fest_start = pd.Timestamp("2025-01-28")
    spring_fest_end = pd.Timestamp("2025-02-04")
    winter_ts = ts_df[
        (pd.to_datetime(ts_df["date"]).dt.month.isin([12, 1, 2]))
        & (~((pd.to_datetime(ts_df["date"]) >= spring_fest_start) & (pd.to_datetime(ts_df["date"]) <= spring_fest_end)))
    ].copy()
    top5_dates = winter_ts.sort_values("obs_mean", ascending=False).head(5)["date"].dt.strftime("%Y-%m-%d").tolist()

    target_dates = ["2025-01-15"] + [d for d in top5_dates if d != "2025-01-15"]
    episodes_report = {
        "Excluded_Spring_Festival_Window": "2025-01-28 to 2025-02-04",
        "Top5_NonSpringFestival_Winter_Haze_Days": top5_dates,
        "Day_Details": {},
    }
    for d_str in target_dates:
        sub = daily_agg[daily_agg["date"] == pd.Timestamp(d_str)]
        if len(sub) == 0:
            continue
        m_h = calc_metrics(sub["obs_daily"], sub["pred_hourly_agg"])
        m_d = calc_metrics(sub["obs_daily"], sub["pred_direct_daily"])
        exc_h = calc_exceedance(sub["obs_daily"], sub["pred_hourly_agg"], 75.0)
        exc_d = calc_exceedance(sub["obs_daily"], sub["pred_direct_daily"], 75.0)
        episodes_report["Day_Details"][d_str] = {
            "Active_Stations": int(len(sub)),
            "Obs_Mean_ugm3": float(sub["obs_daily"].mean()),
            "Obs_Max_ugm3": float(sub["obs_daily"].max()),
            "Hourly_to_Daily": {**m_h, **exc_h},
            "Direct_Daily": {**m_d, **exc_d},
            "RMSE_Reduction_ugm3": float(m_d["RMSE"] - m_h["RMSE"]),
            "RMSE_Reduction_pct": float((m_d["RMSE"] - m_h["RMSE"]) / m_d["RMSE"] * 100.0) if m_d["RMSE"] > 0 else np.nan,
        }

    ep_path = os.path.join(OUTPUT_DIR, "EP_Winter_Haze_Episode_Analysis.json")
    with open(ep_path, "w", encoding="utf-8") as f:
        json.dump(episodes_report, f, indent=2, ensure_ascii=False)
    print(f"  ✅ 非春节冬季雾霾核查完成 (Top-5: {top5_dates}): {ep_path}")
    print("\n🎉 43 号脚本全部 4 项任务已完成！")


if __name__ == "__main__":
    main()
