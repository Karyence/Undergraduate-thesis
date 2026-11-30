# -*- coding: utf-8 -*-
"""
43b. 单独重绘正文 Fig. 1（600 DPI 终版，仅耗时 ~5 秒，无需重跑模型）
三项精修：
  1. 彻底解决单位 "m" 与色标框重合：去掉右侧尖头改为规整矩形色标，将 "1400 m" 直接对齐标在最右侧刻度线上（与参考图一致，零重叠）
  2. 统一 Times New Roman / Liberation Serif 衬线字体（与 Fig. 2 完全一致，含刻度、图例与色标数字）
  3. 采用 Natural Earth / Tom Patterson 经典湿润亚热带地形色带（柔绿平原 -> 米黄低丘 -> 暖沙褐 -> 沉稳深褐高地，去掉不真实的泛白雪顶，高对比衬托白点与红星）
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

# 与 Fig. 2 完全统一的 Times New Roman 同源衬线字体配置
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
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

    # 陆地低洼处截断到 0，杜绝内陆蓝斑
    elev_clean = np.clip(np.nan_to_num(elev, nan=0.0), 0.0, None)

    # Natural Earth / Tom Patterson 经典湿润亚热带分层设色地形色带（无假雪顶，与白点/红星高对比）
    ep_terrain = LinearSegmentedColormap.from_list(
        "ep_natural_earth_humid",
        [
            (0.00, "#BFD8B8"),  # 0 m: 自然鼠尾草绿平原
            (0.11, "#D4E4BC"),  # 150 m: 柔和黄绿低地
            (0.25, "#EFE8BE"),  # 350 m: 温润米黄低丘
            (0.46, "#E0C293"),  # 650 m: 暖沙褐丘陵
            (0.71, "#C49368"),  # 1000 m: 沉稳赭石中低山
            (1.00, "#8F6348"),  # 1400 m: 深暖褐高地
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

    # 2) Cartopy 10m 矢量海洋遮罩（只遮海、不遮内陆低洼平原）
    ocean = cfeature.NaturalEarthFeature("physical", "ocean", "10m", facecolor="#E3EFF7")
    ax.add_feature(ocean, edgecolor="none", zorder=2)

    # 3) 海岸线与加粗省界
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.75, edgecolor="#3B4A58", zorder=4)
    if os.path.exists(PROVINCE_SHP_PATH):
        provinces = list(shpreader.Reader(PROVINCE_SHP_PATH).geometries())
        ax.add_geometries(provinces, crs=proj, facecolor="none", edgecolor="#222222", linewidth=1.15, zorder=5)
    else:
        ax.add_feature(cfeature.STATES.with_scale("10m"), linewidth=1.15, edgecolor="#222222", zorder=5)

    # 4) 254 白色圆点训练/验证站 + 44 红色五角星留出测试站
    ax.scatter(
        sites_train["lon"].values, sites_train["lat"].values,
        s=28, c="#FFFFFF", edgecolors="#222222", linewidths=0.72,
        marker="o", label=f"Training & validation stations (n = {len(sites_train)})",
        transform=proj, zorder=7
    )
    ax.scatter(
        sites_test["lon"].values, sites_test["lat"].values,
        s=102, c="#D62728", edgecolors="#5C0A0A", linewidths=0.55,
        marker="*", label=f"Held-out test stations (n = {len(sites_test)})",
        transform=proj, zorder=9
    )

    # 5) 经度隔一度标注，纬度 1.5° 标注
    lon_ticks = np.array([115.0, 117.0, 119.0, 121.0, 123.0])
    lat_ticks = np.array([27.0, 28.5, 30.0, 31.5, 33.0, 34.5])
    ax.set_xticks(lon_ticks, crs=proj)
    ax.set_yticks(lat_ticks, crs=proj)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=False, number_format=".0f"))
    ax.yaxis.set_major_formatter(LatitudeFormatter(number_format=".1f"))
    ax.tick_params(axis="both", which="major", labelsize=11.0, length=4.5, width=0.9, direction="out")
    ax.gridlines(draw_labels=False, xlocs=lon_ticks, ylocs=lat_ticks,
                 linestyle=":", linewidth=0.55, color="#7A8A96", alpha=0.55, zorder=3)

    for spine in ax.spines.values():
        spine.set_edgecolor("#222222")
        spine.set_linewidth(1.0)

    # 6) 图例水平居中置于地图框正上方（完全零遮挡）
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.015),
        ncol=2,
        frameon=False,
        fontsize=10.5,
        handletextpad=0.35,
        columnspacing=1.2,
    )

    # 7) 底部规整矩形高程色标：无尖头、无 Land Elevation，"1400 m" 直接干净标在最右刻度线上（零重合）
    cax = fig.add_axes([0.11, 0.055, 0.84, 0.025])
    cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cbar.set_ticks([0, 200, 400, 600, 800, 1000, 1200, 1400])
    cbar.set_ticklabels(["0", "200", "400", "600", "800", "1000", "1200", "1400 m"])
    cbar.ax.tick_params(labelsize=10.5, length=3.8, width=0.85)
    cbar.outline.set_linewidth(0.85)

    fig.savefig(OUT_PATH, dpi=600, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print(f"🎉 已生成 600 DPI 精修版 Fig. 1: {OUT_PATH}")


if __name__ == "__main__":
    main()