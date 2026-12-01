# -*- coding: utf-8 -*-
"""
43b. 单独重绘正文 Fig. 1（600 DPI 终版，约 5 秒）
参考真实发表的长三角地形与站点分布图 (ArcGIS 经典分层设色 DEM + 轻微山体阴影) 进行全面升级：
  1. 色带严格对齐经典 ArcGIS/科研出版级 DEM 分层设色（鲜明自然绿平原 -> 金黄低丘 -> 暖橙褐中山 -> 深褐/浅灰高脊），
     叠加 22% 柔和西北向山体阴影 (hillshade)，地形立体层次感与 ArcGIS 出图一致，同时保持白点训练站与红星留出站极高对比度
  2. 全图字号进一步放大至印刷级舒适大字（经纬度刻度 13.0 pt、上方图例 12.5 pt、色标刻度 12.5 pt），全部统一 Times/Liberation Serif 衬线体
  3. 保持零内陆蓝斑（np.clip + Cartopy 10m 矢量海洋遮罩）、零图例遮挡、零色标单位重合（1400 m）与 600 DPI 高清输出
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
from matplotlib.colors import LinearSegmentedColormap, Normalize, LightSource
from matplotlib.cm import ScalarMappable
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

warnings.filterwarnings("ignore")

# 与 Fig. 2 完全统一的 Times New Roman 同源衬线体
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
    import matplotlib.font_manager as fm
    print("🔤 实际加载字体:", fm.findfont(plt.rcParams["font.serif"][0]), "| fallback:", fm.findfont(fm.FontProperties(family="serif")))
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

    # 确保纬度升序，便于 hillshade 与 imshow 对齐
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        elev = elev[::-1, :]

    elev_clean = np.clip(np.nan_to_num(elev, nan=0.0), 0.0, None)

    # 经典 ArcGIS / 环境地学期刊 DEM 分层设色色带（参考长三角已发表地形与站点分布图）
    arcgis_dem_cmap = LinearSegmentedColormap.from_list(
        "arcgis_elevation_ep",
        [
            (0.00, "#75B36E"),  # 0 m: 鲜明自然绿平原
            (0.10, "#A9D17A"),  # 140 m: 浅草绿冲积平原
            (0.24, "#EAE28A"),  # 335 m: 明亮米黄低丘
            (0.42, "#F0BF60"),  # 590 m: 暖金黄丘陵
            (0.62, "#D1803B"),  # 870 m: 赭橙中低山
            (0.82, "#944D27"),  # 1150 m: 深暖褐山地
            (1.00, "#E5E2DC"),  # 1400+ m: 浅灰高山脊
        ],
    )
    norm = Normalize(vmin=0.0, vmax=1400.0)

    # 叠加柔和西北向山体阴影 (hillshade)，显著提升山脉立体层次感
    ls = LightSource(azdeg=315, altdeg=45)
    rgb_base = arcgis_dem_cmap(norm(elev_clean))[:, :, :3]
    rgb_shaded = ls.shade_rgb(rgb_base, elev_clean, blend_mode="overlay", vert_exag=0.012, fraction=0.75)

    lon_min, lon_max = 114.5, 123.0
    lat_min, lat_max = 27.0, 35.5

    fig = plt.figure(figsize=(7.6, 7.5), dpi=600)
    proj = ccrs.PlateCarree()
    ax = fig.add_axes([0.12, 0.145, 0.84, 0.77], projection=proj)
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=proj)

    # 1) 全陆地 3D 山体阴影地形高速渲染（跳过冗余重投影，3秒出图）
    ax.imshow(
        rgb_shaded,
        origin="lower",
        extent=[float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())],
        interpolation="bilinear",
        zorder=1,
    )

    # 2) 单一矢量源统一绘制：仅用中国省界矢量多边形裁剪海域 + 绘制海岸线与省界（杜绝两套底图重影）
    from shapely.geometry import box as shp_box
    from shapely.ops import unary_union
    provinces = list(shpreader.Reader(PROVINCE_SHP_PATH).geometries())
    land_union = unary_union(provinces)
    domain_box = shp_box(lon_min - 0.5, lat_min - 0.5, lon_max + 0.5, lat_max + 0.5)
    sea_mask = domain_box.difference(land_union)
    ax.add_geometries([sea_mask], crs=proj, facecolor="#DCECF7", edgecolor="none", zorder=2)
    ax.add_geometries(provinces, crs=proj, facecolor="none", edgecolor="#1E1E1E", linewidth=1.15, zorder=5)

    # 4) 254 白色圆点训练/验证站 + 44 红色五角星留出测试站
    ax.scatter(
        sites_train["lon"].values, sites_train["lat"].values,
        s=30, c="#FFFFFF", edgecolors="#1A1A1A", linewidths=0.75,
        marker="o", label=f"Training & validation stations (n = {len(sites_train)})",
        transform=proj, zorder=7
    )
    ax.scatter(
        sites_test["lon"].values, sites_test["lat"].values,
        s=95, c="#D62728", edgecolors="#5C0A0A", linewidths=0.60,
        marker="*", label=f"Held-out test stations (n = {len(sites_test)})",
        transform=proj, zorder=9
    )

    # 5) 放大版 Times 衬线经纬度刻度（隔一度经度标注）
    lon_ticks = np.array([115.0, 117.0, 119.0, 121.0, 123.0])
    lat_ticks = np.array([27.0, 28.5, 30.0, 31.5, 33.0, 34.5])
    ax.set_xticks(lon_ticks, crs=proj)
    ax.set_yticks(lat_ticks, crs=proj)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=False, number_format=".0f"))
    ax.yaxis.set_major_formatter(LatitudeFormatter(number_format=".1f"))
    ax.tick_params(axis="both", which="major", labelsize=13.5, length=5.0, width=1.0, direction="out")
    ax.gridlines(draw_labels=False, xlocs=lon_ticks, ylocs=lat_ticks,
                 linestyle=":", linewidth=0.55, color="#556677", alpha=0.50, zorder=3)

    for spine in ax.spines.values():
        spine.set_edgecolor("#1E1E1E")
        spine.set_linewidth(1.05)

    # 6) 放大版顶部居中无框图例（与底部色标对称，零遮挡）
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, 1.015),
        ncol=2,
        frameon=False,
        fontsize=15.5,
        markerscale=1.35,
        handlelength=1.0,
        handletextpad=0.18,
        columnspacing=1.2,
    )

    # 7) 底部规整矩形高程色标（大字号 12.2 pt，"1400 m" 零重合）
    cax = fig.add_axes([0.12, 0.052, 0.84, 0.026])
    sm = ScalarMappable(norm=norm, cmap=arcgis_dem_cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks([0, 200, 400, 600, 800, 1000, 1200, 1400])
    cbar.set_ticklabels(["0", "200", "400", "600", "800", "1000", "1200", "1400"])
    cbar.ax.tick_params(labelsize=13.0, length=4.2, width=0.95)
    cbar.set_label("Elevation (m)", fontsize=13.5, labelpad=6)
    cbar.outline.set_linewidth(0.95)

    fig.savefig(OUT_PATH, dpi=600, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print(f"🎉 已生成 600 DPI ArcGIS 经典色带+大字号版 Fig. 1: {OUT_PATH}")


if __name__ == "__main__":
    main()