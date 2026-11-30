# -*- coding: utf-8 -*-
"""
43b. 单独重绘正文 Fig. 1（600 DPI 终版，仅耗时 ~5 秒，无需重跑模型）
修复与优化项：
  1. 彻底修复苏北/太湖等低洼区蓝斑：改用 np.clip(elev, 0, None) + Cartopy 10m 矢量海洋遮罩（与 39 号原代码一致）
  2. 彻底消除图例遮挡站点：将两类站点图例水平居中置于地图框正上方（与底部横向高程色标上下对称，零遮挡）
  3. 采用 Environmental Pollution 经典低饱和自然分层设色地形色带（凸显白色训练站与红色测试星标）
  4. 严格遵循 FYL-08/10/11 & 附录批注 03：加粗省界、隔一度经度标注、去红框/去 Land Elevation、单位 m 置 1400 右侧
  5. 统一 600 DPI 高清输出 + Liberation Serif / Times New Roman 字体
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.cluster import KMeans

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

warnings.filterwarnings("ignore")

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = "/home/wangzonghan/bisheshuju"
DATA_FILE = f"{BASE_DIR}/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet"
DEM_NC_PATH = f"{BASE_DIR}/GEBCO/GEBCO_2025_YRD_1km_with_slope.nc"
PROVINCE_SHP_PATH = "/home/yanchengzhu/Map/GIS/中国_省.shp"
OUT_PATH = f"{BASE_DIR}/Results/EP_Supplementary_Stats/Fig1.png"


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    # 1. 精确复现 254 训练/验证站 + 44 空间留出测试站
    df = pd.read_parquet(DATA_FILE, columns=["site_code", "lon", "lat"])
    sites_info = df.drop_duplicates().reset_index(drop=True)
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
    print(f"✅ 站点数核对: 训练/验证站 = {len(sites_train)}, 留出测试站 = {len(sites_test)}")

    # 2. 安全读取 GEBCO 1-km 地形栅格
    dem_path = DEM_NC_PATH
    if not os.path.exists(dem_path):
        nc_list = sorted(glob.glob(f"{BASE_DIR}/GEBCO/*.nc"))
        dem_path = nc_list[0]
    ds = None
    for eng in [None, "netcdf4", "h5netcdf", "scipy"]:
        try:
            ds = xr.open_dataset(dem_path) if eng is None else xr.open_dataset(dem_path, engine=eng)
            break
        except Exception:
            continue

    lon_name = "lon" if "lon" in ds.coords else "longitude"
    lat_name = "lat" if "lat" in ds.coords else "latitude"
    elev_name = next((v for v in ["DEM", "z_high", "elevation", "dem", "z"] if v in ds.data_vars), list(ds.data_vars)[0])

    lon = ds[lon_name].values
    lat = ds[lat_name].values
    elev = ds[elev_name].values.astype(np.float32)
    ds.close()

    # 关键修复：陆地低洼处（<=0 m）截断到 0 而不是设为 NaN，杜绝苏北/太湖等陆地蓝斑
    elev_clean = np.clip(np.nan_to_num(elev, nan=0.0), 0.0, None)

    # Environmental Pollution 经典低饱和自然分层设色地形色带（克制耐看，高对比凸显白点与红星）
    ep_terrain = LinearSegmentedColormap.from_list(
        "ep_hypsometric",
        [
            (0.00, "#C4DFC3"),  # 0 m: 柔和灰绿平原
            (0.14, "#D7E6C4"),  # 200 m: 浅黄绿丘陵
            (0.32, "#ECE6C8"),  # 450 m: 柔和米黄台地
            (0.55, "#D9BD99"),  # 770 m: 浅棕山地
            (0.78, "#B48D6E"),  # 1100 m: 暖褐中山
            (1.00, "#EDE9E3"),  # 1400+ m: 浅灰白高山
        ],
    )

    lon_min, lon_max = 114.5, 123.0
    lat_min, lat_max = 27.0, 35.5

    fig = plt.figure(figsize=(7.2, 7.1), dpi=600)
    proj = ccrs.PlateCarree()
    ax = fig.add_axes([0.11, 0.14, 0.84, 0.78], projection=proj)
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=proj)

    # 1) 全陆地地形无缝渲染
    mesh = ax.pcolormesh(
        lon, lat, elev_clean,
        cmap=ep_terrain, vmin=0, vmax=1400,
        shading="auto", transform=proj, zorder=1
    )

    # 2) 用 Cartopy 10m 矢量海洋层平滑遮罩海域（只遮海、不遮内陆湖泊与低洼平原）
    ocean = cfeature.NaturalEarthFeature("physical", "ocean", "10m", facecolor="#E1EEF6")
    ax.add_feature(ocean, edgecolor="none", zorder=2)

    # 3) 海岸线与加粗省界（批注 FYL-11）
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.75, edgecolor="#3B4A58", zorder=4)
    if os.path.exists(PROVINCE_SHP_PATH):
        provinces = list(shpreader.Reader(PROVINCE_SHP_PATH).geometries())
        ax.add_geometries(provinces, crs=proj, facecolor="none", edgecolor="#222222", linewidth=1.15, zorder=5)
    else:
        ax.add_feature(cfeature.STATES.with_scale("10m"), linewidth=1.15, edgecolor="#222222", zorder=5)

    # 4) 绘制 254 白点训练/验证站 + 44 红星留出测试站（批注 附录最终版-03）
    ax.scatter(
        sites_train["lon"].values, sites_train["lat"].values,
        s=28, c="#FFFFFF", edgecolors="#222222", linewidths=0.7,
        marker="o", label=f"Training & validation stations (n = {len(sites_train)})",
        transform=proj, zorder=7
    )
    ax.scatter(
        sites_test["lon"].values, sites_test["lat"].values,
        s=100, c="#D62728", edgecolors="#5C0A0A", linewidths=0.55,
        marker="*", label=f"Held-out test stations (n = {len(sites_test)})",
        transform=proj, zorder=9
    )

    # 5) 经度隔一度标注（115, 117, 119, 121, 123°E），纬度 1.5° 标注（批注 FYL-10）
    lon_ticks = np.array([115.0, 117.0, 119.0, 121.0, 123.0])
    lat_ticks = np.array([27.0, 28.5, 30.0, 31.5, 33.0, 34.5])
    ax.set_xticks(lon_ticks, crs=proj)
    ax.set_yticks(lat_ticks, crs=proj)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=False, number_format=".0f"))
    ax.yaxis.set_major_formatter(LatitudeFormatter(number_format=".1f"))
    ax.tick_params(axis="both", which="major", labelsize=10.8, length=4.5, width=0.9, direction="out")
    ax.gridlines(draw_labels=False, xlocs=lon_ticks, ylocs=lat_ticks,
                 linestyle=":", linewidth=0.55, color="#7A8A96", alpha=0.55, zorder=3)

    for spine in ax.spines.values():
        spine.set_edgecolor("#222222")
        spine.set_linewidth(1.0)

    # 6) 图例水平居中置于地图框正上方（完全零遮挡，与底部横向高程色标上下对称）
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.015),
        ncol=2,
        frameon=False,
        fontsize=10.2,
        handletextpad=0.35,
        columnspacing=1.2,
    )

    # 7) 底部横向高程色标（无 Land Elevation 字样，单位 m 置于 1400 最右侧）
    cax = fig.add_axes([0.14, 0.055, 0.74, 0.025])
    cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="max")
    cbar.set_ticks([0, 200, 400, 600, 800, 1000, 1200, 1400])
    cbar.ax.tick_params(labelsize=10.2, length=3.5, width=0.85)
    cbar.outline.set_linewidth(0.85)
    cax.text(
        1.045, 0.5, "m",
        transform=cax.transAxes, va="center", ha="left",
        fontsize=10.8, fontweight="bold", color="#222222"
    )

    fig.savefig(OUT_PATH, dpi=600, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print(f"🎉 已生成 600 DPI 终版 Fig. 1: {OUT_PATH}")


if __name__ == "__main__":
    main()
