import os
import gc
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

try:
    import rmm
    rmm.reinitialize(managed_memory=True)
except ImportError:
    pass

warnings.filterwarnings("ignore")

# =============================================================================
# 1. 路径配置
# =============================================================================
BASE_DIR = "/home/wangzonghan/bisheshuju"
DATA_FILE = f"{BASE_DIR}/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet"
HOURLY_MODEL_PATH = f"{BASE_DIR}/Results/Models_随机森林/best_rf_model_terrain.pkl"
HOURLY_FEAT_PATH = f"{BASE_DIR}/Results/Models_随机森林/best_features_list_terrain.pkl"
DAILY_PRED_CSV = f"{BASE_DIR}/Results/Models_对照组_日均RF/Daily_Model_Test_Results_14808.csv"

CACHE_CSV = "EP_Fig1_Fig4_Stats/EP_44Stations_Daily_Scatter_14808.csv"
OUT_FIG = "EP_Final_Figures/Fig3.png"
os.makedirs("EP_Fig1_Fig4_Stats", exist_ok=True)
os.makedirs("EP_Final_Figures", exist_ok=True)


def batch_predict(model, X, batch_size=20000):
    preds = []
    for i in range(0, X.shape[0], batch_size):
        bp = model.predict(X[i : i + batch_size])
        if hasattr(bp, "to_numpy"):
            bp = bp.to_numpy()
        preds.extend(bp)
    return np.asarray(preds, dtype=np.float64)


def load_daily_scatter_data():
    if os.path.exists(CACHE_CSV):
        print(f"✅ 读取缓存散点数据: {CACHE_CSV}")
        return pd.read_csv(CACHE_CSV)

    import chinese_calendar as conc

    print("📥 首次运行：加载 2025 小时数据集并计算 44 站日尺度双路径预测...")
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

    daily_agg.to_csv(CACHE_CSV, index=False, encoding="utf-8-sig")
    print(f"💾 已缓存 14,808 站日散点数据 -> {CACHE_CSV} (N = {len(daily_agg):,})")
    return daily_agg


def plot_fig3(df):
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif", "Liberation Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False

    y_obs = df["obs_daily"].values.astype(float)
    y_hr = df["pred_hourly_agg"].values.astype(float)
    y_dir = df["pred_direct_daily"].values.astype(float)

    vmax_axis = 250.0
    bins = 125
    edges = np.linspace(0, vmax_axis, bins + 1)

    # 先计算两个面板的共享最大频数，确保共享色标严格可比
    H1, _, _ = np.histogram2d(y_obs, y_hr, bins=[edges, edges])
    H2, _, _ = np.histogram2d(y_obs, y_dir, bins=[edges, edges])
    cmax = max(H1.max(), H2.max())
    norm = LogNorm(vmin=1, vmax=cmax)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), dpi=600)
    fig.subplots_adjust(left=0.075, right=0.885, bottom=0.14, top=0.95, wspace=0.08)

    panels = [
        (axes[0], y_hr, "(a)", "Hourly-to-daily"),
        (axes[1], y_dir, "(b)", "Direct daily"),
    ]

    last_mesh = None
    for idx, (ax, y_pred, tag, name) in enumerate(panels):
        r2 = r2_score(y_obs, y_pred)
        rmse = np.sqrt(mean_squared_error(y_obs, y_pred))
        mae = mean_absolute_error(y_obs, y_pred)
        slope, intercept = np.polyfit(y_obs, y_pred, 1)
        print(f"📊 {tag} {name}: N={len(y_obs):,} | Y={slope:.2f}X+{intercept:.2f} | R²={r2:.2f} | RMSE={rmse:.2f} | MAE={mae:.2f}")

        _, _, _, mesh = ax.hist2d(
            y_obs, y_pred,
            bins=[edges, edges],
            cmap="jet",
            norm=norm,
            cmin=1,
            zorder=2,
        )
        last_mesh = mesh

        # 1:1 黑色虚线
        ax.plot([0, vmax_axis], [0, vmax_axis], color="#1A1A1A", ls="--", lw=1.5, zorder=4)

        # 唯一一条精确红色回归拟合线（平滑贯穿 0–250，无任何重影）
        x_line = np.array([0.0, vmax_axis])
        ax.plot(x_line, slope * x_line + intercept, color="#D62728", ls="-", lw=1.8, zorder=5)

        # 左上角统计指标框（R 为斜体、上标 2 为正体）
        stats_text = (
            f"Y = {slope:.2f}X + {intercept:.2f}\n"
            f"$R^2$ = {r2:.2f}\n"
            f"RMSE = {rmse:.2f} $\\mu$g/m$^3$\n"
            f"MAE = {mae:.2f} $\\mu$g/m$^3$"
        )
        ax.text(
            0.045, 0.955, stats_text,
            transform=ax.transAxes,
            fontsize=10.5,
            va="top", ha="left",
            linespacing=1.35,
            bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#9AA5B1", alpha=0.92, lw=0.8),
            zorder=6,
        )

        # 右下角子图标号 (a) / (b)
        ax.text(
            0.94, 0.06, tag,
            transform=ax.transAxes,
            fontsize=12.5, fontweight="bold",
            va="bottom", ha="right",
            zorder=6,
        )

        ax.set_xlim(0, vmax_axis)
        ax.set_ylim(0, vmax_axis)
        ax.set_xticks(np.arange(0, 251, 50))
        ax.set_yticks(np.arange(0, 251, 50))
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", linewidth=0.6, color="#C8CFD6", alpha=0.75, zorder=1)
        ax.tick_params(axis="both", labelsize=10.5, width=0.9, length=4)
        for sp in ax.spines.values():
            sp.set_linewidth(1.0)
            sp.set_color("#222222")

        ax.set_xlabel(r"Measured PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=11.5, fontweight="bold", labelpad=6)
        if idx == 0:
            ax.set_ylabel(r"Predicted PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=11.5, fontweight="bold", labelpad=6)
        else:
            ax.tick_params(axis="y", labelleft=False)

    # 右侧共享对数色条
    cax = fig.add_axes([0.902, 0.14, 0.020, 0.81])
    cbar = fig.colorbar(last_mesh, cax=cax)
    cbar.set_label("Data Point Density (Count)", fontsize=11.5, fontweight="bold", labelpad=8)
    cbar.ax.tick_params(labelsize=10.5, width=0.9, length=3.5)
    cbar.outline.set_linewidth(1.0)

    fig.savefig(OUT_FIG, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"🎉 已生成 600 DPI 出版级 Fig. 3 -> {OUT_FIG}")


if __name__ == "__main__":
    df_daily = load_daily_scatter_data()
    plot_fig3(df_daily)
