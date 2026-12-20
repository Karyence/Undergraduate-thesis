#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
❀52_核查修正44站唯一名单与元旦前8小时真实气象补推.py
非破坏性（保留全部原始文件不覆盖）执行两项核心科学核查与重算：
1. 严格以 EP_44Stations_Daily_Scatter_14808.csv 中 44 个 site_code 为唯一验证集（其余 254 站为训练集），
   修正 ❀47（站点网格统计）与 ❀48（Fig. S4 逐月 RF-IDW 空间场及月度验证指标）中 n_init=10 导致的 11 站偏差。
2. 自动探测并按 3/6/7/8/9 号脚本同源物理降尺度提取 2024-12-31 16:00-23:00 UTC 真实 ERA5 气象场，
   仅重推 2025-01-01 单日 H/D 浓度场（不覆盖原立方体），全精度对比修复前后 Fig. 5、Fig. S4 与四套 GBD 2023 HIA 结果。
所有新增结果独立保存至 EP_BaseFix_Outputs/EP_V2_Canonical44_Jan1Fix/。
"""
import gc, glob, json, math, os, time, warnings
import joblib, numpy as np, pandas as pd, xarray as xr
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely import wkb

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Patch

try:
    import chinese_calendar as conc
except Exception:
    conc = None

try:
    from shapely import vectorized as shp_vec
    HAS_SV = True
except ImportError:
    HAS_SV = False

warnings.filterwarnings("ignore")
np.seterr(divide="ignore", invalid="ignore")

f32, f64 = np.float32, np.float64
NY = NX = 851
N_PIX = NY * NX
LON_1D = np.round(np.linspace(114.5, 123.0, NX), 3)
LAT_1D = np.round(np.linspace(27.0, 35.5, NY), 3)

BASE_DIR = "/home/wangzonghan/bisheshuju" if os.path.exists("/home/wangzonghan/bisheshuju") else os.path.expanduser("~/bisheshuju")
REPO_DIR = "/home/wangzonghan/1" if os.path.exists("/home/wangzonghan/1") else os.path.dirname(os.path.abspath(__file__))
ORIG_OUT = os.path.join(REPO_DIR, "EP_BaseFix_Outputs")
V2_DIR = os.path.join(ORIG_OUT, "EP_V2_Canonical44_Jan1Fix")

CUBE_DIR = "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/EP_UTC8_9Prov_Daily_Cube"
INF_DIR = "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/Inference_Features"
DATASET_PATH = f"{BASE_DIR}/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet"
POP_OLD_NC = f"{BASE_DIR}/Population/YRD_Population_1km_2025.nc"
COMP_LC_NC = f"{BASE_DIR}/LandCover/YRD_LandCover_Fractions_1km_9Prov_Complete.nc"
DEM_NC_PATH = f"{BASE_DIR}/GEBCO/GEBCO_2025_YRD_1km.nc"

HM_P = f"{BASE_DIR}/Results/Models_随机森林/best_rf_model_terrain.pkl"
HF_P = f"{BASE_DIR}/Results/Models_随机森林/best_features_list_terrain.pkl"
DM_P = f"{BASE_DIR}/Results/Models_对照组_日均RF/best_rf_daily_model.pkl"
DF_P = f"{BASE_DIR}/Results/Models_对照组_日均RF/best_features_list_daily.pkl"

ERA5_LAND_DIR = "/data/Climate/ERA5/ERA5-LAND"
ERA5_BLH_FILE = "/home/wangzonghan/ERA5-BLH/BLH.nc"

LC_NAMES = ["traffic", "forest", "shrubland", "grassland", "cropland", "building", "barren", "water", "wetland"]
MET_COLS = ["ERA5_BLH", "ERA5_D2M", "ERA5_T2M", "ERA5_TP", "ERA5_WIND"]

ALL_ALL = 9778482.153151562
INJ_ALL = 544064.6783178167
ALL_25P = 9639807.903181361
INJ_25P = 487780.743801078
Q_NE_25PLUS = (ALL_25P - INJ_25P) / ALL_ALL
Q_NE_ALL = (ALL_ALL - INJ_ALL) / ALL_ALL

PROV_EN = {
    "上海": "Shanghai", "江苏": "Jiangsu", "浙江": "Zhejiang", "安徽": "Anhui",
    "江西": "Jiangxi", "山东": "Shandong", "福建": "Fujian", "河南": "Henan",
    "湖北": "Hubei", "其他/海岸边缘": "Other/Coastal",
}


def bp(model, X, bs=250000):
    Xc = np.ascontiguousarray(X, dtype=f32)
    out = []
    for i in range(0, len(Xc), bs):
        p = model.predict(Xc[i:i + bs])
        p = p.get() if hasattr(p, "get") else (p.to_numpy() if hasattr(p, "to_numpy") else p)
        out.append(np.asarray(p, dtype=f64))
    return np.concatenate(out)


def _align_da_2d(da):
    d = da.squeeze(drop=True)
    yd = next(k for k in d.dims if k.lower() in ("lat", "latitude", "y"))
    xd = next(k for k in d.dims if k.lower() in ("lon", "longitude", "x"))
    d = d.transpose(yd, xd)
    yv, xv = np.asarray(d.coords[yd].values, dtype=f64), np.asarray(d.coords[xd].values, dtype=f64)
    arr = np.asarray(d.values, dtype=f64)
    if yv[0] > yv[-1]:
        yv, arr = yv[::-1], arr[::-1, :]
    if xv[0] > xv[-1]:
        xv, arr = xv[::-1], arr[:, ::-1]
    if len(yv) == NY and len(xv) == NX and np.allclose(yv, LAT_1D, atol=2e-3) and np.allclose(xv, LON_1D, atol=2e-3):
        return arr
    da2 = xr.DataArray(arr, dims=["lat", "lon"], coords={"lat": yv, "lon": xv})
    return np.asarray(da2.interp(lat=LAT_1D, lon=LON_1D, method="linear").values, dtype=f64)


def _open_nc(p):
    last_e = None
    for eng in ("netcdf4", "h5netcdf", "scipy", "rasterio"):
        try:
            return xr.open_dataset(p, engine=eng)
        except Exception as e:
            last_e = e
    raise last_e


def _rename_era5_coords(ds):
    rn = {}
    if "valid_time" in ds.coords or "valid_time" in ds.dims:
        rn["valid_time"] = "time"
    if "longitude" in ds.coords:
        rn["longitude"] = "lon"
    if "latitude" in ds.coords:
        rn["latitude"] = "lat"
    return ds.rename(rn) if rn else ds


def calc_site_metrics(obs, pred):
    m = (~np.isnan(obs)) & (~np.isnan(pred))
    obs, pred = obs[m], pred[m]
    if len(obs) < 15:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    nmb = float(np.sum(pred - obs) / np.sum(obs) * 100.0)
    nme = float(np.sum(np.abs(pred - obs)) / np.sum(obs) * 100.0)
    if np.std(obs) > 1e-6 and np.std(pred) > 1e-6:
        r2, rv = float(r2_score(obs, pred)), float(np.corrcoef(obs, pred)[0, 1])
    else:
        r2 = rv = np.nan
    return nmb, nme, r2, rv, float(np.sqrt(mean_squared_error(obs, pred)))


def probe_and_downscale_20241231_utc():
    info = {
        "era5_land_20241231_found": False,
        "era5_land_source_file": None,
        "era5_blh_20241231_found": False,
        "era5_blh_source_file": None,
        "era5_blh_time_bounds": None,
        "downscale_parity_check_20250101_00UTC": {},
    }
    out_8h = {}
    buf = 0.3
    min_lon, max_lon = float(LON_1D.min() - buf), float(LON_1D.max() + buf)
    min_lat, max_lat = float(LAT_1D.min() - buf), float(LAT_1D.max() + buf)

    land_cands = [os.path.join(ERA5_LAND_DIR, "era_land_20241231.nc")] + sorted(glob.glob(os.path.join(ERA5_LAND_DIR, "*202412*.nc")))[::-1]

    land_fp = None
    seen_l = set()
    for fp in land_cands:
        if not os.path.isfile(fp) or fp in seen_l:
            continue
        seen_l.add(fp)
        try:
            with _open_nc(fp) as ds_chk:
                ds_chk = _rename_era5_coords(ds_chk)
                if "t2m" in ds_chk.data_vars and "time" in ds_chk.coords:
                    ts = pd.to_datetime(ds_chk["time"].values)
                    if np.sum((ts >= pd.Timestamp("2024-12-31 16:00:00")) & (ts <= pd.Timestamp("2024-12-31 23:00:00"))) == 8:
                        land_fp = fp
                        break
        except Exception:
            continue

    _g0 = pd.read_parquet(os.path.join(INF_DIR, "YRD_Grid_Hourly_Features_Terrain_20250101.parquet"), columns=["lon", "lat", "hour", "DEM"])
    _g0 = _g0[np.rint(_g0["hour"].values).astype(int) == 0]
    Hhigh_arr = np.zeros(N_PIX, dtype=f64)
    _pid = np.clip(np.rint((_g0["lat"].values - 27.0) * 100).astype(int), 0, NY - 1) * NX + np.clip(np.rint((_g0["lon"].values - 114.5) * 100).astype(int), 0, NX - 1)
    Hhigh_arr[_pid] = np.clip(np.nan_to_num(_g0["DEM"].values, nan=0.0), 0.0, None)
    Hhigh_arr = Hhigh_arr.reshape(NY, NX)
    Hhigh_da = xr.DataArray(Hhigh_arr, dims=["lat", "lon"], coords={"lat": LAT_1D, "lon": LON_1D})

    def compute_month_gamma(month_files, Hlow_da):
        tms = []
        for mfp in month_files:
            try:
                with _open_nc(mfp) as dsm:
                    dsm = _rename_era5_coords(dsm)
                    ls = slice(max_lat, min_lat) if dsm.lat[0] > dsm.lat[-1] else slice(min_lat, max_lat)
                    sub = (dsm["t2m"].sel(lon=slice(min_lon, max_lon), lat=ls) - 273.15).load()
                    tms.append(sub)
            except Exception:
                continue
        if not tms:
            return 6.5 / 1000.0
        Tm = xr.concat(tms, dim="time").mean("time")
        mask = (Hlow_da > 0) & np.isfinite(Hlow_da)
        H1 = Hlow_da.where(mask).values.reshape(-1)
        T1 = Tm.where(mask).values.reshape(-1)
        v = np.isfinite(H1) & np.isfinite(T1)
        if np.sum(v) < 50:
            return 6.5 / 1000.0
        Hc = H1[v] - H1[v].mean()
        Tc = T1[v] - T1[v].mean()
        gamma = -float(np.mean(Tc * Hc) / np.mean(Hc * Hc))
        return float(np.clip(gamma * 1000.0, 4.0, 9.0)) / 1000.0

    if land_fp is not None:
        info["era5_land_20241231_found"] = True
        info["era5_land_source_file"] = land_fp
        with _open_nc(land_fp) as ds24:
            ds24 = _rename_era5_coords(ds24)
            ls = slice(max_lat, min_lat) if ds24.lat[0] > ds24.lat[-1] else slice(min_lat, max_lat)
            ds24 = ds24.sel(lon=slice(min_lon, max_lon), lat=ls).load()

        Hlow_da = Hhigh_da.interp(lon=ds24.lon, lat=ds24.lat, method="linear").clip(min=0.0)
        dec25_files = sorted(glob.glob(os.path.join(ERA5_LAND_DIR, "era_land_202512*.nc")))
        dec24_files = sorted(glob.glob(os.path.join(os.path.dirname(land_fp), "era_land_202412*.nc")))
        gamma_dec = compute_month_gamma(dec25_files if len(dec25_files) >= 28 else (dec24_files or [land_fp]), Hlow_da)
        info["gamma_dec_K_per_km"] = round(gamma_dec * 1000.0, 4)

        ts_all = pd.to_datetime(ds24["time"].values)
        sel_8 = (ts_all >= pd.Timestamp("2024-12-31 16:00:00")) & (ts_all <= pd.Timestamp("2024-12-31 23:00:00"))

        t2m_8 = ds24["t2m"].isel(time=sel_8) - 273.15
        Tsea_1km = (t2m_8 + gamma_dec * Hlow_da).interp(lon=LON_1D, lat=LAT_1D, method="linear", kwargs={"fill_value": "extrapolate"})
        out_8h["ERA5_T2M"] = (Tsea_1km - gamma_dec * Hhigh_da).transpose("lat", "lon", "time").values.reshape(N_PIX, 8).astype(f32)

        d2m_8 = ds24["d2m"].isel(time=sel_8) - 273.15
        out_8h["ERA5_D2M"] = d2m_8.interp(lon=LON_1D, lat=LAT_1D, method="linear", kwargs={"fill_value": "extrapolate"}).transpose("lat", "lon", "time").values.reshape(N_PIX, 8).astype(f32)

        tp_mm = ds24["tp"] * 1000.0
        tp_diff = tp_mm - tp_mm.shift(time=1)
        tp_hr = xr.where(tp_mm["time"].dt.hour == 1, tp_mm, tp_diff)
        tp_hr = tp_hr.where(tp_hr >= 0.0, 0.0).isel(time=sel_8)
        out_8h["ERA5_TP"] = tp_hr.interp(lon=LON_1D, lat=LAT_1D, method="linear", kwargs={"fill_value": "extrapolate"}).clip(min=0.0).transpose("lat", "lon", "time").values.reshape(N_PIX, 8).astype(f32)

        ws_8 = np.sqrt(ds24["u10"].isel(time=sel_8) ** 2 + ds24["v10"].isel(time=sel_8) ** 2)
        out_8h["ERA5_WIND"] = ws_8.interp(lon=LON_1D, lat=LAT_1D, method="linear", kwargs={"fill_value": "extrapolate"}).clip(min=0.0).transpose("lat", "lon", "time").values.reshape(N_PIX, 8).astype(f32)

        f_250101 = os.path.join(ERA5_LAND_DIR, "era_land_20250101.nc")
        pq_250101 = os.path.join(INF_DIR, "YRD_Grid_Hourly_Features_Terrain_20250101.parquet")
        if os.path.exists(f_250101) and os.path.exists(pq_250101):
            jan25_files = sorted(glob.glob(os.path.join(ERA5_LAND_DIR, "era_land_202501*.nc")))
            gamma_jan = compute_month_gamma(jan25_files, Hlow_da)
            with _open_nc(f_250101) as d01:
                d01 = _rename_era5_coords(d01)
                ls01 = slice(max_lat, min_lat) if d01.lat[0] > d01.lat[-1] else slice(min_lat, max_lat)
                d01 = d01.sel(lon=slice(min_lon, max_lon), lat=ls01).isel(time=0).load()
            t01_test = ((d01["t2m"] - 273.15 + gamma_jan * Hlow_da).interp(lon=LON_1D, lat=LAT_1D, method="linear", kwargs={"fill_value": "extrapolate"}) - gamma_jan * Hhigh_da).transpose("lat", "lon").values.reshape(N_PIX)
            d01_test = (d01["d2m"] - 273.15).interp(lon=LON_1D, lat=LAT_1D, method="linear", kwargs={"fill_value": "extrapolate"}).transpose("lat", "lon").values.reshape(N_PIX)
            w01_test = np.sqrt(d01["u10"] ** 2 + d01["v10"] ** 2).interp(lon=LON_1D, lat=LAT_1D, method="linear", kwargs={"fill_value": "extrapolate"}).clip(min=0.0).transpose("lat", "lon").values.reshape(N_PIX)
            g_ref = pd.read_parquet(pq_250101, columns=["lon", "lat", "hour", "ERA5_T2M", "ERA5_D2M", "ERA5_WIND"])
            g_ref = g_ref[np.rint(g_ref["hour"].values).astype(int) == 0]
            iy = np.clip(np.rint((g_ref["lat"].values - 27.0) * 100).astype(int), 0, NY - 1)
            ix = np.clip(np.rint((g_ref["lon"].values - 114.5) * 100).astype(int), 0, NX - 1)
            pid = iy * NX + ix
            r_t, r_d, r_w = np.zeros(N_PIX), np.zeros(N_PIX), np.zeros(N_PIX)
            r_t[pid], r_d[pid], r_w[pid] = g_ref["ERA5_T2M"].values, g_ref["ERA5_D2M"].values, g_ref["ERA5_WIND"].values
            info["downscale_parity_check_20250101_00UTC"] = {
                "T2M_rmse": float(np.sqrt(np.mean((t01_test - r_t) ** 2))),
                "D2M_rmse": float(np.sqrt(np.mean((d01_test - r_d) ** 2))),
                "WIND_rmse": float(np.sqrt(np.mean((w01_test - r_w) ** 2))),
            }
    else:
        info["era5_land_dir_sample"] = sorted(os.listdir(ERA5_LAND_DIR))[:20] if os.path.exists(ERA5_LAND_DIR) else []

    blh_cands = [ERA5_BLH_FILE] + sorted(glob.glob("/home/wangzonghan/ERA5-BLH/*.nc")) + sorted(glob.glob("/data/Climate/ERA5/*/*202412*.nc")) + sorted(glob.glob("/data/Climate/ERA5/*/*blh*.nc")) + sorted(glob.glob("/data/Climate/ERA5/*/*BLH*.nc"))

    seen_b = set()
    for bfp in blh_cands:
        if not os.path.isfile(bfp) or bfp in seen_b:
            continue
        seen_b.add(bfp)
        if "ERA5_BLH_1km_downscaled.nc" in bfp:
            continue
        try:
            with _open_nc(bfp) as dsb:
                dsb = _rename_era5_coords(dsb)
                bvar = next((v for v in dsb.data_vars if v.lower() == "blh"), None)
                if bvar is None or "time" not in dsb.coords:
                    continue
                tsb = pd.to_datetime(dsb["time"].values)
                if bfp == ERA5_BLH_FILE:
                    info["era5_blh_time_bounds"] = [str(tsb.min()), str(tsb.max())]
                sel_b = (tsb >= pd.Timestamp("2024-12-31 16:00:00")) & (tsb <= pd.Timestamp("2024-12-31 23:00:00"))
                if np.sum(sel_b) == 8:
                    lsb = slice(max_lat, min_lat) if dsb.lat[0] > dsb.lat[-1] else slice(min_lat, max_lat)
                    b_sub = dsb[bvar].isel(time=sel_b).sel(lon=slice(min_lon, max_lon), lat=lsb).load()
                    b_1km = b_sub.interp(lon=LON_1D, lat=LAT_1D, method="linear", kwargs={"fill_value": "extrapolate"}).clip(min=0.0).transpose("lat", "lon", "time").values.reshape(N_PIX, 8).astype(f32)
                    out_8h["ERA5_BLH"] = b_1km
                    info["era5_blh_20241231_found"] = True
                    info["era5_blh_source_file"] = bfp
                    break
        except Exception:
            continue

    if not info["era5_blh_20241231_found"]:
        blh_dir = os.path.dirname(ERA5_BLH_FILE)
        info["era5_blh_dir_listing"] = sorted(os.listdir(blh_dir)) if os.path.exists(blh_dir) else []
        info["climate_root_listing"] = sorted(os.listdir("/data/Climate/ERA5")) if os.path.exists("/data/Climate/ERA5") else []

    info["variables_with_true_20241231_16to23_UTC"] = sorted(list(out_8h.keys()))
    return info, out_8h


def reinfer_day1_20250101(true_utc_8h, cube_h_day0_orig, cube_d_day0_orig):
    hm, hf = joblib.load(HM_P), list(joblib.load(HF_P))
    dm, df = joblib.load(DM_P), list(joblib.load(DF_P))
    fp0 = os.path.join(INF_DIR, "YRD_Grid_Hourly_Features_Terrain_20250101.parquet")

    with _open_nc(POP_OLD_NC) as dpo:
        pv = [v for v in dpo.data_vars if dpo[v].size == N_PIX][0]
        old_p = np.maximum(np.nan_to_num(_align_da_2d(dpo[pv]).astype(f32), nan=0.0), 0.0).reshape(N_PIX)

    _lc_npz = np.load(os.path.join(ORIG_OUT, "EP_LandCover_9Prov_851x851.npz"))
    comp_lc = [np.asarray(_lc_npz[f"{c}_frac"], dtype=f32).reshape(N_PIX) for c in LC_NAMES]
    sea_m = np.isnan(comp_lc[0])
    st_cols = {"POPULATION": old_p}
    for i, c in enumerate(LC_NAMES):
        a = comp_lc[i].copy()
        a[sea_m] = 1.0 if c == "water" else 0.0
        st_cols[f"LC_{c}_frac"] = np.nan_to_num(a, nan=0.0).astype(f32)

    pdf = pd.read_parquet(fp0, columns=["lon", "lat", "hour", "DEM", "Slope", "AOD", "NDVI"] + MET_COLS)
    iy = np.clip(np.rint((pdf["lat"].values - 27.0) * 100).astype(np.int64), 0, NY - 1)
    ix = np.clip(np.rint((pdf["lon"].values - 114.5) * 100).astype(np.int64), 0, NX - 1)
    pid = iy * NX + ix
    hr = np.clip(np.rint(pdf["hour"].values).astype(np.int64), 0, 23)

    h0_mask = hr == 0
    dem_f, slp_f = np.zeros(N_PIX, dtype=f32), np.zeros(N_PIX, dtype=f32)
    dem_f[pid[h0_mask]] = np.nan_to_num(pdf["DEM"].values[h0_mask], nan=0.0).astype(f32)
    slp_f[pid[h0_mask]] = np.nan_to_num(pdf["Slope"].values[h0_mask], nan=0.0).astype(f32)
    st_cols["DEM"], st_cols["Slope"] = dem_f, slp_f

    a2, n2 = np.zeros((N_PIX, 24), dtype=f32), np.zeros((N_PIX, 24), dtype=f32)
    a2[pid, hr], n2[pid, hr] = pdf["AOD"].values, pdf["NDVI"].values
    aod, ndv = a2[:, 0].copy(), n2[:, 0].copy()
    e_utc = {}
    for v in MET_COLS:
        b = np.zeros((N_PIX, 24), dtype=f32)
        b[pid, hr] = pdf[v].values
        e_utc[v] = b
    del pdf

    dt = pd.Timestamp("2025-01-01")
    is_hol = 0.0
    if conc is not None:
        try:
            is_hol = 1.0 if conc.is_holiday(dt.date()) else 0.0
        except Exception:
            is_hol = 0.0
    cal = {
        "month": f32(1.0), "season": f32(1.0), "day_of_week": f32(dt.weekday()),
        "is_weekend": f32(1.0 if dt.weekday() in (5, 6) else 0.0), "is_holiday": f32(is_hol),
    }

    def run_single_day(use_true_8h):
        e_bjt = {}
        for v in MET_COLS:
            ba = np.empty((N_PIX, 24), dtype=f32)
            if use_true_8h and (v in true_utc_8h):
                ba[:, 0:8] = np.nan_to_num(true_utc_8h[v], nan=0.0).astype(f32)
            else:
                ba[:, 0:8] = e_utc[v][:, 0:1]
            ba[:, 8:24] = e_utc[v][:, 0:16]
            e_bjt[v] = ba

        vh = np.empty(N_PIX, dtype=f32)
        CK = 65000
        for p0 in range(0, N_PIX, CK):
            p1 = min(N_PIX, p0 + CK); cl = p1 - p0
            Xc = np.empty((cl * 24, len(hf)), dtype=f32)
            for j, fn in enumerate(hf):
                if fn == "hour": Xc[:, j] = np.tile(np.arange(24, dtype=f32), cl)
                elif fn == "AOD": Xc[:, j] = np.repeat(aod[p0:p1], 24)
                elif fn == "NDVI": Xc[:, j] = np.repeat(ndv[p0:p1], 24)
                elif fn in e_bjt: Xc[:, j] = e_bjt[fn][p0:p1, :].reshape(cl * 24)
                elif fn in cal: Xc[:, j] = cal[fn]
                elif fn in st_cols: Xc[:, j] = np.repeat(st_cols[fn][p0:p1], 24)
                else: Xc[:, j] = 0.0
            vh[p0:p1] = np.clip(bp(hm, Xc), 0.0, 300.0).reshape(cl, 24).mean(axis=1).astype(f32)

        X_dy = np.empty((N_PIX, len(df)), dtype=f32)
        for j, fn in enumerate(df):
            if fn in st_cols: X_dy[:, j] = st_cols[fn]
            elif fn == "AOD": X_dy[:, j] = aod
            elif fn == "NDVI": X_dy[:, j] = ndv
            elif fn in e_bjt: X_dy[:, j] = e_bjt[fn].mean(axis=1, dtype=f64).astype(f32)
            elif fn in cal: X_dy[:, j] = cal[fn]
            else: X_dy[:, j] = 0.0
        vd = np.clip(bp(dm, X_dy), 0.0, 300.0).astype(f32)
        return vh, vd

    vh_rep, vd_rep = run_single_day(use_true_8h=False)
    rep_err_h = float(np.max(np.abs(vh_rep.astype(f64) - np.asarray(cube_h_day0_orig, dtype=f64))))
    rep_err_d = float(np.max(np.abs(vd_rep.astype(f64) - np.asarray(cube_d_day0_orig, dtype=f64))))
    print(f"  -> Day-1 (2025-01-01) 基线复现校验 max|diff|: H={rep_err_h:.6f}, D={rep_err_d:.6f}", flush=True)

    vh_true, vd_true = run_single_day(use_true_8h=True)
    del hm, dm
    gc.collect()
    return vh_true, vd_true, rep_err_h, rep_err_d


def main():
    t0 = time.time()
    os.makedirs(V2_DIR, exist_ok=True)
    print("=" * 84)
    print("🚀 启动 ❀52：唯一标准 44 站对齐 + 2025-01-01 前 8 小时真实 ERA5 (2024-12-31 UTC) 核查补推")
    print("=" * 84, flush=True)

    st44_csv = os.path.join(REPO_DIR, "EP_Fig1_Fig4_Stats", "EP_44Stations_Daily_Scatter_14808.csv")
    assert os.path.exists(st44_csv), f"Missing canonical 44-station CSV: {st44_csv}"
    df_sc44 = pd.read_csv(st44_csv)
    canonical_44_list = sorted(df_sc44["site_code"].unique().tolist())
    canonical_44_set = set(canonical_44_list)
    assert len(canonical_44_set) == 44

    odf = pd.read_parquet(DATASET_PATH, columns=["site_code", "lon", "lat", "date", "pm25_hourly"])
    odf["dt"] = pd.to_datetime(odf["date"])
    odf["date_iso"] = odf["dt"].dt.strftime("%Y-%m-%d")
    odf["month"] = odf["dt"].dt.month
    dobs = odf.groupby(["site_code", "lon", "lat", "month", "date_iso"])["pm25_hourly"].mean().reset_index()
    dobs.rename(columns={"pm25_hourly": "pm25_daily"}, inplace=True)
    del odf

    sinfo = dobs[["site_code", "lon", "lat"]].drop_duplicates().reset_index(drop=True)
    s_n10 = sinfo.copy()
    s_n10["cl"] = KMeans(n_clusters=int(len(s_n10) * 0.15), random_state=42, n_init=10).fit_predict(s_n10[["lon", "lat"]])
    n10_set = set(s_n10.groupby("cl").apply(lambda x: x.sample(n=1, random_state=42)).reset_index(drop=True)["site_code"].tolist())

    overlap_n10 = sorted(list(canonical_44_set & n10_set))
    only_in_canonical = sorted(list(canonical_44_set - n10_set))
    only_in_n10 = sorted(list(n10_set - canonical_44_set))
    print(f"[1/4] 唯一标准 44 站核查: 与 n_init=10 重合 {len(overlap_n10)}/44 站，差异 {len(only_in_canonical)} 站", flush=True)

    print("[2/4] 探测 2024-12-31 16:00-23:00 UTC 真实气象数据并单日补推 2025-01-01...", flush=True)
    cube_h = np.load(f"{CUBE_DIR}/PM25_Daily_H_2025_365x724201_float32.npy", mmap_mode="r")
    cube_d = np.load(f"{CUBE_DIR}/PM25_Daily_D_2025_365x724201_float32.npy", mmap_mode="r")
    dlist = json.load(open(f"{CUBE_DIR}/dates_2025_UTC8_9Prov.json", "r", encoding="utf-8"))["dates"]
    assert dlist[0] == "2025-01-01" and len(dlist) == 365

    era5_info, true_utc_8h = probe_and_downscale_20241231_utc()
    print(f"  -> 2024-12-31 16-23 UTC 真实气象命中变量 ({len(true_utc_8h)}/5): {era5_info['variables_with_true_20241231_16to23_UTC']}", flush=True)
    print(f"  -> BLH.nc 时间范围: {era5_info['era5_blh_time_bounds']} | 降尺度同源校验: {era5_info['downscale_parity_check_20250101_00UTC']}", flush=True)

    vh1_old = np.asarray(cube_h[0], dtype=f64)
    vd1_old = np.asarray(cube_d[0], dtype=f64)
    if len(true_utc_8h) > 0:
        vh1_new_f32, vd1_new_f32, rep_eh, rep_ed = reinfer_day1_20250101(true_utc_8h, vh1_old, vd1_old)
    else:
        vh1_new_f32, vd1_new_f32 = cube_h[0].copy(), cube_d[0].copy()
        rep_eh = rep_ed = 0.0

    vh1_new = vh1_new_f32.astype(f64)
    vd1_new = vd1_new_f32.astype(f64)

    bnpz = np.load(os.path.join(ORIG_OUT, "EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz"), allow_pickle=True)
    pop_f = bnpz["pop_conserved"].astype(f64)
    mr_f = bnpz["mort_rate"].astype(f64)
    pcode = bnpz["prov_code"].astype(np.int32)
    porder = [str(x) for x in bnpz["prov_order"]]
    land9_f = bnpz["is_land_9prov"].astype(bool)
    lons_f = bnpz["lon"].astype(f64)
    lats_f = bnpz["lat"].astype(f64)
    pmk_all = pop_f > 0
    n_prov = len(porder)
    pc_pop = np.clip(pcode[pmk_all], 0, n_prov - 1)

    day1_stats = {
        "reproduction_max_abs_err_H_D": [rep_eh, rep_ed],
        "day1_domain_mean_H_old_new_diff": [float(vh1_old[pmk_all].mean()), float(vh1_new[pmk_all].mean()), float((vh1_new - vh1_old)[pmk_all].mean())],
        "day1_domain_mean_D_old_new_diff": [float(vd1_old[pmk_all].mean()), float(vd1_new[pmk_all].mean()), float((vd1_new - vd1_old)[pmk_all].mean())],
        "day1_PWE_H_old_new_diff": [float((pop_f[pmk_all]*vh1_old[pmk_all]).sum()/pop_f[pmk_all].sum()), float((pop_f[pmk_all]*vh1_new[pmk_all]).sum()/pop_f[pmk_all].sum()), float((pop_f[pmk_all]*(vh1_new-vh1_old)[pmk_all]).sum()/pop_f[pmk_all].sum())],
        "day1_PWE_D_old_new_diff": [float((pop_f[pmk_all]*vd1_old[pmk_all]).sum()/pop_f[pmk_all].sum()), float((pop_f[pmk_all]*vd1_new[pmk_all]).sum()/pop_f[pmk_all].sum()), float((pop_f[pmk_all]*(vd1_new-vd1_old)[pmk_all]).sum()/pop_f[pmk_all].sum())],
    }
    print(f"  -> 2025-01-01 单日 PWE 变化: H {day1_stats['day1_PWE_H_old_new_diff'][0]:.3f} -> {day1_stats['day1_PWE_H_old_new_diff'][1]:.3f} ({day1_stats['day1_PWE_H_old_new_diff'][2]:+.3f}), "
          f"D {day1_stats['day1_PWE_D_old_new_diff'][0]:.3f} -> {day1_stats['day1_PWE_D_old_new_diff'][1]:.3f} ({day1_stats['day1_PWE_D_old_new_diff'][2]:+.3f})", flush=True)

    print("[3/4] 基于唯一标准 44 站 + 修复后 1月1日 全精度扫描 365 天暴露、Fig. S4 月均 RF-IDW 与四套 HIA...", flush=True)
    iy_obs = np.clip(np.rint((dobs["lat"].values - 27.0) * 100).astype(np.int64), 0, NY - 1)
    ix_obs = np.clip(np.rint((dobs["lon"].values - 114.5) * 100).astype(np.int64), 0, NX - 1)
    dobs["pid"] = iy_obs * NX + ix_obs

    tr_by_d = {d: g for d, g in dobs[~dobs["site_code"].isin(canonical_44_set)].groupby("date_iso")}
    te_obs = dobs[dobs["site_code"].isin(canonical_44_set)].copy()
    te_by_d = {d: g for d, g in te_obs.groupby("date_iso")}
    tcoords = sinfo[sinfo["site_code"].isin(canonical_44_set)][["site_code", "lon", "lat"]].sort_values("site_code").reset_index(drop=True)
    assert len(tcoords) == 44

    grid_xy = np.column_stack([np.tile(LON_1D, NY), np.repeat(LAT_1D, NX)]).astype(f64)
    w_cache = {}

    m_sum_v2 = np.zeros((12, N_PIX), dtype=f64)
    m_cnt = np.zeros(12, dtype=np.int32)
    m_recs_v2 = {m: [] for m in range(1, 13)}
    m_recs_jan_oldday1 = []

    sh_v2 = np.zeros(N_PIX, dtype=f64); sd_v2 = np.zeros(N_PIX, dtype=f64)
    swh_v2 = np.zeros(N_PIX, dtype=f64); swd_v2 = np.zeros(N_PIX, dtype=f64); nw = 0
    e75h_v2 = np.zeros(N_PIX, dtype=np.uint16); e75d_v2 = np.zeros(N_PIX, dtype=np.uint16)
    e35h_v2 = np.zeros(N_PIX, dtype=np.uint16); e35d_v2 = np.zeros(N_PIX, dtype=np.uint16)

    sb = {
        "s3_mid": math.log(1.0041) / 10.0, "s3_low": math.log(1.0032) / 10.0, "s3_high": math.log(1.0050) / 10.0,
        "s4_mid": math.log(1.0022) / 10.0, "s4_low": math.log(1.0015) / 10.0, "s4_high": math.log(1.0028) / 10.0,
    }
    db_raw_pop = (pop_f * mr_f / 365.0)[pmk_all]
    st_keys = [(su, c0, lv) for su in ("s3", "s4") for c0 in (15.0, 75.0, 0.0) for lv in ("mid", "low", "high")]
    ann_raw_v2 = {k: np.zeros((2, n_prov), dtype=f64) for k in st_keys}
    win_raw_v2 = {k: np.zeros((2, n_prov), dtype=f64) for k in st_keys}
    m_s3_raw_v2 = np.zeros((12, 2, n_prov), dtype=f64)
    pix_sum_af_v2 = {
        f"{su}_{int(c0)}_{lv}_{pw}": np.zeros(N_PIX, dtype=f64)
        for (su, c0, lv) in [
            ("s3", 15.0, "mid"), ("s3", 15.0, "low"), ("s3", 15.0, "high"),
            ("s3", 75.0, "mid"), ("s3", 75.0, "low"), ("s3", 75.0, "high"),
            ("s3", 0.0, "mid"),
            ("s4", 15.0, "mid"), ("s4", 15.0, "low"), ("s4", 15.0, "high"),
            ("s4", 75.0, "mid"),
        ]
        for pw in ("h", "d")
    }

    prev_h = prev_d = None
    for idx, ds in enumerate(dlist):
        mn = int(ds[5:7]); mi = mn - 1; is_w = mn in (12, 1, 2)
        if idx == 0:
            vh, vd = vh1_new, vd1_new
        else:
            vh, vd = np.asarray(cube_h[idx], dtype=f64), np.asarray(cube_d[idx], dtype=f64)

        sh_v2 += vh; sd_v2 += vd
        if is_w:
            swh_v2 += vh; swd_v2 += vd; nw += 1
        e75h_v2 += (vh >= 75.0).astype(np.uint16); e75d_v2 += (vd >= 75.0).astype(np.uint16)
        e35h_v2 += (vh >= 35.0).astype(np.uint16); e35d_v2 += (vd >= 35.0).astype(np.uint16)

        gtr = tr_by_d.get(ds)
        if gtr is not None and len(gtr) > 5:
            gs = gtr.sort_values("site_code")
            sig = tuple(gs["site_code"].values)
            ku = min(15, len(gs))
            if sig in w_cache:
                nni, wn = w_cache[sig]
            else:
                tr = cKDTree(np.column_stack([gs["lon"].values, gs["lat"].values]))
                try:
                    dist, nni = tr.query(grid_xy, k=ku, workers=-1)
                except TypeError:
                    dist, nni = tr.query(grid_xy, k=ku)
                wr = 1.0 / (dist ** 2 + 1e-12)
                wn = (wr / np.sum(wr, axis=1, keepdims=True)).astype(f32)
                nni = nni.astype(np.int32)
                if len(w_cache) < 28:
                    w_cache[sig] = (nni, wn)
            res = gs["pm25_daily"].values - vh[gs["pid"].values]
            rday = np.clip(vh + np.sum(wn * res[nni], axis=1), 0.0, 300.0)
            if idx == 0:
                res_old0 = gs["pm25_daily"].values - vh1_old[gs["pid"].values]
                rday_old0 = np.clip(vh1_old + np.sum(wn * res_old0[nni], axis=1), 0.0, 300.0)
        else:
            rday = vh.copy()
            if idx == 0:
                rday_old0 = vh1_old.copy()

        m_sum_v2[mi] += rday; m_cnt[mi] += 1
        gte = te_by_d.get(ds)
        if gte is not None and not gte.empty:
            sub = gte[["site_code", "pm25_daily", "pid"]].copy()
            sub["pred_rfidw"] = rday[sub["pid"].values]
            m_recs_v2[mn].append(sub[["site_code", "pm25_daily", "pred_rfidw"]])
            if mn == 1:
                sub_o = gte[["site_code", "pm25_daily", "pid"]].copy()
                sub_o["pred_rfidw"] = (rday_old0 if idx == 0 else rday)[sub_o["pid"].values]
                m_recs_jan_oldday1.append(sub_o[["site_code", "pm25_daily", "pred_rfidw"]])

        ch = vh[pmk_all] if prev_h is None else 0.5 * (vh[pmk_all] + prev_h)
        cd = vd[pmk_all] if prev_d is None else 0.5 * (vd[pmk_all] + prev_d)
        prev_h, prev_d = vh[pmk_all].copy(), vd[pmk_all].copy()

        for c0 in (15.0, 75.0, 0.0):
            exh, exd = np.maximum(0.0, ch - c0), np.maximum(0.0, cd - c0)
            for su in ("s3", "s4"):
                for lv in ("mid", "low", "high"):
                    b = sb[f"{su}_{lv}"]
                    afh = 1.0 - np.exp(-b * exh)
                    afd = 1.0 - np.exp(-b * exd)
                    bh = np.bincount(pc_pop, weights=db_raw_pop * afh, minlength=n_prov)
                    bd = np.bincount(pc_pop, weights=db_raw_pop * afd, minlength=n_prov)
                    ann_raw_v2[(su, c0, lv)][0] += bh; ann_raw_v2[(su, c0, lv)][1] += bd
                    if is_w:
                        win_raw_v2[(su, c0, lv)][0] += bh; win_raw_v2[(su, c0, lv)][1] += bd
                    if su == "s3" and c0 == 15.0 and lv == "mid":
                        m_s3_raw_v2[mi, 0] += bh; m_s3_raw_v2[mi, 1] += bd
                    k_h = f"{su}_{int(c0)}_{lv}_h"
                    if k_h in pix_sum_af_v2:
                        pix_sum_af_v2[k_h][pmk_all] += afh
                        pix_sum_af_v2[f"{su}_{int(c0)}_{lv}_d"][pmk_all] += afd

        if (idx + 1) % 90 == 0 or idx + 1 == 365:
            print(f"  -> Day {idx+1:3d}/365 ({ds}) | {time.time()-t0:.1f}s", flush=True)

    mh_v2, md_v2 = sh_v2 / 365.0, sd_v2 / 365.0
    wh_v2, wd_v2 = swh_v2 / max(1, nw), swd_v2 / max(1, nw)

    # Full archive on /data/... (unlimited space) + lightweight ~11MB delta archive in V2_DIR for fast git push
    np.savez_compressed(
        os.path.join(CUBE_DIR, "EP_BaseFix_Pixel_Summary_UTC8_9Prov_V2_Jan1Fix.npz"),
        lon=lons_f.astype(f32), lat=lats_f.astype(f32),
        pop_conserved=pop_f.astype(f32), pop_density_km2=bnpz["pop_density_km2"],
        cell_area_km2=bnpz["cell_area_km2"], prov_code=bnpz["prov_code"],
        prov_order=bnpz["prov_order"], mort_rate=mr_f.astype(f32), is_land_9prov=land9_f,
        mean_h=mh_v2.astype(f32), mean_d=md_v2.astype(f32),
        win_h=wh_v2.astype(f32), win_d=wd_v2.astype(f32),
        exc75_h=e75h_v2, exc75_d=e75d_v2, exc35_h=e35h_v2, exc35_d=e35d_v2,
        monthly_deaths_raw_s3_15=m_s3_raw_v2.astype(f32),
        **{f"sum_af_{k}": v.astype(f32) for k, v in pix_sum_af_v2.items()},
    )
    np.savez_compressed(
        os.path.join(V2_DIR, "EP_V2_Updated_Grids_and_Day1.npz"),
        mean_h=mh_v2.astype(f32), mean_d=md_v2.astype(f32),
        win_h=wh_v2.astype(f32), win_d=wd_v2.astype(f32),
        exc75_h=e75h_v2, exc75_d=e75d_v2, exc35_h=e35h_v2, exc35_d=e35d_v2,
        vh1_old=cube_h[0], vd1_old=cube_d[0], vh1_new=vh1_new_f32, vd1_new=vd1_new_f32,
        monthly_deaths_raw_s3_15=m_s3_raw_v2.astype(f32),
        sum_af_s3_15_mid_h=pix_sum_af_v2["s3_15_mid_h"].astype(f32),
        sum_af_s3_15_mid_d=pix_sum_af_v2["s3_15_mid_d"].astype(f32),
        sum_af_s4_15_mid_h=pix_sum_af_v2["s4_15_mid_h"].astype(f32),
        sum_af_s4_15_mid_d=pix_sum_af_v2["s4_15_mid_d"].astype(f32),
    )

    m_maps_v2 = np.zeros((12, NY, NX), dtype=f32)
    figs4_v2_stats = []
    for mn in range(1, 13):
        mi = mn - 1
        m_maps_v2[mi] = np.round(np.clip(m_sum_v2[mi] / max(1, m_cnt[mi]), 0.0, 150.0).reshape(NY, NX), 2).astype(f32)
        sm = []
        if m_recs_v2[mn]:
            for _, grp in pd.concat(m_recs_v2[mn], ignore_index=True).groupby("site_code"):
                nmb, nme, r2, rv, rmse = calc_site_metrics(grp["pm25_daily"].values, grp["pred_rfidw"].values)
                if not np.isnan(r2) and r2 >= 0:
                    sm.append([nmb, nme, r2, rv, rmse])
        m_nmb, m_nme, m_r2, m_r, m_rmse = [float(x) for x in np.nanmean(np.asarray(sm), axis=0)] if sm else [float("nan")] * 5
        adf = te_obs[te_obs["month"] == mn].groupby(["site_code", "lon", "lat"], as_index=False)["pm25_daily"].mean().dropna(subset=["pm25_daily"])
        mdf = tcoords[~tcoords["site_code"].isin(set(adf["site_code"].tolist()))]
        figs4_v2_stats.append({
            "month": mn, "n_days": int(m_cnt[mi]),
            "n_active_test_sites": int(len(adf)), "n_missing_test_sites": int(len(mdf)),
            "n_valid_metric_sites": int(len(sm)),
            "R2": m_r2, "r": m_r, "RMSE": m_rmse, "NMB_pct": m_nmb, "NME_pct": m_nme,
            "active_sites": adf.rename(columns={"pm25_daily": "obs_mean"}).to_dict(orient="records"),
            "missing_sites": mdf.to_dict(orient="records"),
        })

    sm_j0 = []
    for _, grp in pd.concat(m_recs_jan_oldday1, ignore_index=True).groupby("site_code"):
        nmb, nme, r2, rv, rmse = calc_site_metrics(grp["pm25_daily"].values, grp["pred_rfidw"].values)
        if not np.isnan(r2) and r2 >= 0:
            sm_j0.append([nmb, nme, r2, rv, rmse])
    jan_can44_before_day1 = dict(zip(["NMB_pct", "NME_pct", "R2", "r", "RMSE"], [float(x) for x in np.nanmean(np.asarray(sm_j0), axis=0)]))

    np.savez_compressed(
        os.path.join(V2_DIR, "EP_FigS4_V2_Canonical44_Jan1Fix.npz"),
        lon_1d=LON_1D.astype(f32), lat_1d=LAT_1D.astype(f32), monthly_rfidw_12x851x851=m_maps_v2,
    )

    def eval_sub_on(mh_a, md_a, wh_a, wd_a, eh_a, ed_a, m):
        w = pop_f[m]; ws = float(w.sum())
        return {
            "n_cells": int(m.sum()), "pop_millions": ws / 1e6,
            "unw_annual_H_D_diff_pct": [float(mh_a[m].mean()), float(md_a[m].mean()), float((mh_a[m]-md_a[m]).mean()), float((mh_a[m].mean()-md_a[m].mean())/md_a[m].mean()*100)],
            "PWE_annual_H_D_diff_pct": [float((w*mh_a[m]).sum()/ws), float((w*md_a[m]).sum()/ws), float((w*(mh_a[m]-md_a[m])).sum()/ws), float((w*(mh_a[m]-md_a[m])).sum()/(w*md_a[m]).sum()*100)],
            "PWE_winter_H_D_diff_pct": [float((w*wh_a[m]).sum()/ws), float((w*wd_a[m]).sum()/ws), float((w*(wh_a[m]-wd_a[m])).sum()/ws), float((w*(wh_a[m]-wd_a[m])).sum()/(w*wd_a[m]).sum()*100)],
            "pop_exc75_days_H_D_diff_pct": [float((w*eh_a[m]).sum()/ws), float((w*ed_a[m]).sum()/ws), float((w*(eh_a[m].astype(f64)-ed_a[m].astype(f64))).sum()/ws), float((w*(eh_a[m].astype(f64)-ed_a[m].astype(f64))).sum()/max(1e-9,(w*ed_a[m]).sum())*100)],
        }

    sinfo["pid"] = np.clip(np.rint((sinfo["lat"].values - 27.0) * 100).astype(int), 0, NY - 1) * NX + np.clip(np.rint((sinfo["lon"].values - 114.5) * 100).astype(int), 0, NX - 1)
    mk_te44 = np.zeros(N_PIX, dtype=bool); mk_te44[np.unique(sinfo[sinfo["site_code"].isin(canonical_44_set)]["pid"].values)] = True
    mk_tr254 = np.zeros(N_PIX, dtype=bool); mk_tr254[np.unique(sinfo[~sinfo["site_code"].isin(canonical_44_set)]["pid"].values)] = True
    mk_all298 = np.zeros(N_PIX, dtype=bool); mk_all298[np.unique(sinfo["pid"].values)] = True

    mh_o, md_o = bnpz["mean_h"].astype(f64), bnpz["mean_d"].astype(f64)
    wh_o, wd_o = bnpz["win_h"].astype(f64), bnpz["win_d"].astype(f64)
    eh_o, ed_o = bnpz["exc75_h"].astype(f64), bnpz["exc75_d"].astype(f64)

    sg_v2 = {
        "All_Populated_Cells": eval_sub_on(mh_v2, md_v2, wh_v2, wd_v2, e75h_v2, e75d_v2, pmk_all),
        "Test_44_Station_Cells_Canonical": eval_sub_on(mh_v2, md_v2, wh_v2, wd_v2, e75h_v2, e75d_v2, mk_te44 & pmk_all),
        "Train_254_Station_Cells_Canonical": eval_sub_on(mh_v2, md_v2, wh_v2, wd_v2, e75h_v2, e75d_v2, mk_tr254 & pmk_all),
        "All_298_Station_Cells": eval_sub_on(mh_v2, md_v2, wh_v2, wd_v2, e75h_v2, e75d_v2, mk_all298 & pmk_all),
        "Non_Station_Populated_Cells": eval_sub_on(mh_v2, md_v2, wh_v2, wd_v2, e75h_v2, e75d_v2, pmk_all & (~mk_all298)),
        "Test_44_Canonical_BeforeJan1Fix": eval_sub_on(mh_o, md_o, wh_o, wd_o, eh_o, ed_o, mk_te44 & pmk_all),
        "Train_254_Canonical_BeforeJan1Fix": eval_sub_on(mh_o, md_o, wh_o, wd_o, eh_o, ed_o, mk_tr254 & pmk_all),
    }

    tr_298 = cKDTree(np.column_stack([sinfo["lon"].values * 111.32 * np.cos(np.radians(31.25)), sinfo["lat"].values * 111.32]))
    dk, _ = tr_298.query(np.column_stack([lons_f[pmk_all] * 111.32 * np.cos(np.radians(31.25)), lats_f[pmk_all] * 111.32]), k=1)
    pidx = np.where(pmk_all)[0]
    sg_v2["Distance_Bands_PopulatedCells"] = {}
    for lo, hi, lb in [(0, 5, "0-5km"), (5, 15, "5-15km"), (15, 30, "15-30km"), (30, 50, "30-50km"), (50, 9999, ">50km")]:
        bm = np.zeros(N_PIX, dtype=bool); bm[pidx[(dk >= lo) & (dk < hi)]] = True
        if np.any(bm):
            sg_v2["Distance_Bands_PopulatedCells"][lb] = eval_sub_on(mh_v2, md_v2, wh_v2, wd_v2, e75h_v2, e75d_v2, bm)

    pv_pos = pop_f[pmk_all]; qe = np.quantile(pv_pos, np.linspace(0, 1, 11))
    sg_v2["POP_Deciles_PopulatedCells"] = {}
    for qi in range(10):
        sel = (pv_pos >= qe[qi]) & (pv_pos < qe[qi + 1] if qi < 9 else pv_pos <= qe[qi + 1])
        bm = np.zeros(N_PIX, dtype=bool); bm[pidx[sel]] = True
        if np.any(bm):
            sg_v2["POP_Deciles_PopulatedCells"][f"D{qi + 1}"] = eval_sub_on(mh_v2, md_v2, wh_v2, wd_v2, e75h_v2, e75d_v2, bm)

    ab_raw_all = pop_f * mr_f
    ab_raw_pop = ab_raw_all[pmk_all]
    lt_b = {
        "s1_mid": math.log(1.11) / 10.0, "s1_low": math.log(1.08) / 10.0, "s1_high": math.log(1.14) / 10.0,
        "s2_mid": math.log(1.08) / 10.0, "s2_low": math.log(1.06) / 10.0, "s2_high": math.log(1.09) / 10.0,
    }
    lt_scaled_v2 = {}
    for su in ("s1", "s2"):
        for c0 in (5.0, 0.0):
            tg = f"{su}_c0_{int(c0)}"; lt_scaled_v2[tg] = {}
            exh, exd = np.maximum(0.0, mh_v2[pmk_all] - c0), np.maximum(0.0, md_v2[pmk_all] - c0)
            for lv in ("mid", "low", "high"):
                b = lt_b[f"{su}_{lv}"]
                bh = np.bincount(pc_pop, weights=ab_raw_pop * Q_NE_25PLUS * (1.0 - np.exp(-b * exh)), minlength=n_prov)
                bd = np.bincount(pc_pop, weights=ab_raw_pop * Q_NE_25PLUS * (1.0 - np.exp(-b * exd)), minlength=n_prov)
                sh_s, sd_s = float(bh.sum()), float(bd.sum())
                lt_scaled_v2[tg][lv] = {
                    "domain_H": sh_s, "domain_D": sd_s, "domain_H_minus_D": sh_s - sd_s,
                    "rel_diff_pct": (sh_s - sd_s) / sd_s * 100.0 if sd_s > 0 else 0.0,
                    "by_province_H": {porder[i]: float(bh[i]) for i in range(n_prov)},
                    "by_province_D": {porder[i]: float(bd[i]) for i in range(n_prov)},
                }

    def pack_st(src, q):
        out = {}
        for su in ("s3", "s4"):
            for c0 in (15.0, 75.0, 0.0):
                tg = f"{su}_c0_{int(c0)}"; out[tg] = {}
                for lv in ("mid", "low", "high"):
                    a = src[(su, c0, lv)] * q; sh_s, sd_s = float(a[0].sum()), float(a[1].sum())
                    out[tg][lv] = {
                        "domain_H": sh_s, "domain_D": sd_s, "domain_H_minus_D": sh_s - sd_s,
                        "rel_diff_pct": (sh_s - sd_s) / sd_s * 100.0 if sd_s > 0 else 0.0,
                        "by_province_H": {porder[i]: float(a[0, i]) for i in range(n_prov)},
                        "by_province_D": {porder[i]: float(a[1, i]) for i in range(n_prov)},
                    }
        return out

    st_ann_scaled_v2 = pack_st(ann_raw_v2, Q_NE_ALL)
    st_win_scaled_v2 = pack_st(win_raw_v2, Q_NE_ALL)

    af_lt_fn = lambda c, rr10, c0=5.0: 1.0 - np.exp(-(math.log(rr10) / 10.0) * np.maximum(0.0, c - c0))
    pix_s1_h = ab_raw_all * Q_NE_25PLUS * af_lt_fn(mh_v2, 1.11, 5.0)
    pix_s1_d = ab_raw_all * Q_NE_25PLUS * af_lt_fn(md_v2, 1.11, 5.0)
    pix_s2_h = ab_raw_all * Q_NE_25PLUS * af_lt_fn(mh_v2, 1.08, 5.0)
    pix_s2_d = ab_raw_all * Q_NE_25PLUS * af_lt_fn(md_v2, 1.08, 5.0)
    db_all = pop_f * mr_f / 365.0
    pix_s3_15_h = db_all * Q_NE_ALL * pix_sum_af_v2["s3_15_mid_h"]
    pix_s3_15_d = db_all * Q_NE_ALL * pix_sum_af_v2["s3_15_mid_d"]
    pix_s3_75_h = db_all * Q_NE_ALL * pix_sum_af_v2["s3_75_mid_h"]
    pix_s3_75_d = db_all * Q_NE_ALL * pix_sum_af_v2["s3_75_mid_d"]
    pix_s4_15_h = db_all * Q_NE_ALL * pix_sum_af_v2["s4_15_mid_h"]
    pix_s4_15_d = db_all * Q_NE_ALL * pix_sum_af_v2["s4_15_mid_d"]

    gis = json.load(open(os.path.join(REPO_DIR, "EP_Round4_Outputs", "EP_Round4_Clipped_GIS.json"), "r", encoding="utf-8"))
    by_gb = {}
    for it in gis["中国_县.shp"]:
        by_gb.setdefault((it["a"].get("gb", ""), it["a"].get("name", "")), []).append(wkb.loads(bytes.fromhex(it["w"])))
    crecs = [{"gb": str(gb), "name": str(nm), "geom": unary_union(gs)} for (gb, nm), gs in by_gb.items() if not unary_union(gs).is_empty]
    assert len(crecs) == 508

    cidx = np.full(N_PIX, -1, dtype=np.int32)
    vpos = np.where(pmk_all)[0]; vx, vy = lons_f[vpos], lats_f[vpos]; mt = np.zeros(len(vpos), dtype=bool)
    for cid, rec in enumerate(crecs):
        g = rec["geom"]; x0, y0, x1, y1 = g.bounds
        cd_i = np.where((~mt) & (vx >= x0) & (vx <= x1) & (vy >= y0) & (vy <= y1))[0]
        if len(cd_i) == 0: continue
        ins = shp_vec.contains(g, vx[cd_i], vy[cd_i]) if HAS_SV else np.array([prep(g).contains(Point(x, y)) for x, y in zip(vx[cd_i], vy[cd_i])], dtype=bool)
        ht = cd_i[ins]
        if len(ht) > 0: cidx[vpos[ht]] = cid; mt[ht] = True
    unm = np.where(~mt)[0]
    if len(unm) > 0:
        bbs = np.array([r["geom"].bounds for r in crecs])
        for u in unm:
            px, py = float(vx[u]), float(vy[u]); pt = Point(px, py)
            dx = np.maximum(0.0, np.maximum(bbs[:, 0] - px, px - bbs[:, 2]))
            dy = np.maximum(0.0, np.maximum(bbs[:, 1] - py, py - bbs[:, 3]))
            topk = np.argsort(dx * dx + dy * dy)[:15]
            cidx[vpos[u]] = int(min(topk, key=lambda c: crecs[int(c)]["geom"].distance(pt)))

    county_rows = []
    for cid, rec in enumerate(crecs):
        m = (cidx == cid) & pmk_all
        n_px = int(m.sum()); cp = float(pop_f[m].sum()); b_all = float(ab_raw_all[m].sum())
        s1h, s1d = float(pix_s1_h[m].sum()), float(pix_s1_d[m].sum())
        s2h, s2d = float(pix_s2_h[m].sum()), float(pix_s2_d[m].sum())
        s3h, s3d = float(pix_s3_15_h[m].sum()), float(pix_s3_15_d[m].sum())
        s4h, s4d = float(pix_s4_15_h[m].sum()), float(pix_s4_15_d[m].sum())
        if n_px > 0:
            vc, cc = np.unique(pcode[m], return_counts=True)
            pzh = porder[int(vc[np.argmax(cc)])]
        else:
            pzh = ""
        county_rows.append({
            "cid": cid, "gb": rec["gb"], "name": rec["name"], "prov_zh": pzh, "prov_en": PROV_EN.get(pzh, pzh),
            "n_pix": n_px, "pop": cp, "base_deaths_allcause": b_all,
            "base_deaths_ne_25plus": b_all * Q_NE_25PLUS, "base_deaths_ne_all": b_all * Q_NE_ALL,
            "pwe_h": float((pop_f[m] * mh_v2[m]).sum() / cp) if cp > 0 else np.nan,
            "pwe_d": float((pop_f[m] * md_v2[m]).sum() / cp) if cp > 0 else np.nan,
            "lt_s1_h": s1h, "lt_s1_d": s1d, "lt_s1_diff": s1h - s1d,
            "lt_s1_rate_h_100k": (s1h / cp * 1e5) if cp > 0 else np.nan,
            "lt_s1_rate_d_100k": (s1d / cp * 1e5) if cp > 0 else np.nan,
            "lt_s1_rate_diff_100k": ((s1h - s1d) / cp * 1e5) if cp > 0 else np.nan,
            "lt_s2_h": s2h, "lt_s2_d": s2d, "lt_s2_diff": s2h - s2d,
            "st_s3_h": s3h, "st_s3_d": s3d, "st_s3_diff": s3h - s3d,
            "st_s3_rate_h_100k": (s3h / cp * 1e5) if cp > 0 else np.nan,
            "st_s3_rate_d_100k": (s3d / cp * 1e5) if cp > 0 else np.nan,
            "st_s3_rate_diff_100k": ((s3h - s3d) / cp * 1e5) if cp > 0 else np.nan,
            "st_s4_h": s4h, "st_s4_d": s4d, "st_s4_diff": s4h - s4d,
        })
    cdf_v2 = pd.DataFrame(county_rows)

    prov_rows = []
    for pi, pzh in enumerate(porder):
        m = (pcode == pi) & pmk_all
        if not np.any(m): continue
        cp = float(pop_f[m].sum())
        prov_rows.append({
            "prov_zh": pzh, "prov_en": PROV_EN[pzh], "n_pop_cells": int(m.sum()),
            "pop_millions": cp / 1e6, "crude_mort_permille": float(mr_f[m][0] * 1000.0),
            "base_deaths_allcause": float(ab_raw_all[m].sum()),
            "base_deaths_ne_25plus": float(ab_raw_all[m].sum() * Q_NE_25PLUS),
            "base_deaths_ne_all": float(ab_raw_all[m].sum() * Q_NE_ALL),
            "pwe_ann_h": float((pop_f[m] * mh_v2[m]).sum() / cp),
            "pwe_ann_d": float((pop_f[m] * md_v2[m]).sum() / cp),
            "pwe_ann_diff": float((pop_f[m] * (mh_v2[m] - md_v2[m])).sum() / cp),
            "pwe_ann_rel_pct": float((pop_f[m] * (mh_v2[m] - md_v2[m])).sum() / (pop_f[m] * md_v2[m]).sum() * 100.0),
            "exc75_h": float((pop_f[m] * e75h_v2[m]).sum() / cp),
            "exc75_d": float((pop_f[m] * e75d_v2[m]).sum() / cp),
            "exc75_rel_pct": float((pop_f[m] * (e75h_v2[m].astype(f64) - e75d_v2[m].astype(f64))).sum() / (pop_f[m] * e75d_v2[m]).sum() * 100.0),
            "lt_s1_h": float(pix_s1_h[m].sum()),
            "lt_s1_h_low": lt_scaled_v2["s1_c0_5"]["low"]["by_province_H"][pzh],
            "lt_s1_h_high": lt_scaled_v2["s1_c0_5"]["high"]["by_province_H"][pzh],
            "lt_s1_d": float(pix_s1_d[m].sum()),
            "lt_s1_d_low": lt_scaled_v2["s1_c0_5"]["low"]["by_province_D"][pzh],
            "lt_s1_d_high": lt_scaled_v2["s1_c0_5"]["high"]["by_province_D"][pzh],
            "lt_s1_diff": float((pix_s1_h[m] - pix_s1_d[m]).sum()),
            "lt_s1_diff_low": lt_scaled_v2["s1_c0_5"]["low"]["by_province_H"][pzh] - lt_scaled_v2["s1_c0_5"]["low"]["by_province_D"][pzh],
            "lt_s1_diff_high": lt_scaled_v2["s1_c0_5"]["high"]["by_province_H"][pzh] - lt_scaled_v2["s1_c0_5"]["high"]["by_province_D"][pzh],
            "lt_s1_rel_pct": float((pix_s1_h[m] - pix_s1_d[m]).sum() / pix_s1_d[m].sum() * 100.0),
            "lt_s2_h": float(pix_s2_h[m].sum()),
            "lt_s2_h_low": lt_scaled_v2["s2_c0_5"]["low"]["by_province_H"][pzh],
            "lt_s2_h_high": lt_scaled_v2["s2_c0_5"]["high"]["by_province_H"][pzh],
            "lt_s2_d": float(pix_s2_d[m].sum()),
            "lt_s2_d_low": lt_scaled_v2["s2_c0_5"]["low"]["by_province_D"][pzh],
            "lt_s2_d_high": lt_scaled_v2["s2_c0_5"]["high"]["by_province_D"][pzh],
            "lt_s2_diff": float((pix_s2_h[m] - pix_s2_d[m]).sum()),
            "lt_s2_rel_pct": float((pix_s2_h[m] - pix_s2_d[m]).sum() / pix_s2_d[m].sum() * 100.0),
            "st_s3_15_h": float(pix_s3_15_h[m].sum()),
            "st_s3_15_h_low": st_ann_scaled_v2["s3_c0_15"]["low"]["by_province_H"][pzh],
            "st_s3_15_h_high": st_ann_scaled_v2["s3_c0_15"]["high"]["by_province_H"][pzh],
            "st_s3_15_d": float(pix_s3_15_d[m].sum()),
            "st_s3_15_d_low": st_ann_scaled_v2["s3_c0_15"]["low"]["by_province_D"][pzh],
            "st_s3_15_d_high": st_ann_scaled_v2["s3_c0_15"]["high"]["by_province_D"][pzh],
            "st_s3_15_diff": float((pix_s3_15_h[m] - pix_s3_15_d[m]).sum()),
            "st_s3_15_diff_low": st_ann_scaled_v2["s3_c0_15"]["low"]["by_province_H"][pzh] - st_ann_scaled_v2["s3_c0_15"]["low"]["by_province_D"][pzh],
            "st_s3_15_diff_high": st_ann_scaled_v2["s3_c0_15"]["high"]["by_province_H"][pzh] - st_ann_scaled_v2["s3_c0_15"]["high"]["by_province_D"][pzh],
            "st_s3_15_rel_pct": float((pix_s3_15_h[m] - pix_s3_15_d[m]).sum() / pix_s3_15_d[m].sum() * 100.0),
            "st_s3_75_h": float(pix_s3_75_h[m].sum()),
            "st_s3_75_d": float(pix_s3_75_d[m].sum()),
            "st_s3_75_diff": float((pix_s3_75_h[m] - pix_s3_75_d[m]).sum()),
            "st_s4_15_h": float(pix_s4_15_h[m].sum()),
            "st_s4_15_h_low": st_ann_scaled_v2["s4_c0_15"]["low"]["by_province_H"][pzh],
            "st_s4_15_h_high": st_ann_scaled_v2["s4_c0_15"]["high"]["by_province_H"][pzh],
            "st_s4_15_d": float(pix_s4_15_d[m].sum()),
            "st_s4_15_d_low": st_ann_scaled_v2["s4_c0_15"]["low"]["by_province_D"][pzh],
            "st_s4_15_d_high": st_ann_scaled_v2["s4_c0_15"]["high"]["by_province_D"][pzh],
            "st_s4_15_diff": float((pix_s4_15_h[m] - pix_s4_15_d[m]).sum()),
            "st_s4_15_rel_pct": float((pix_s4_15_h[m] - pix_s4_15_d[m]).sum() / pix_s4_15_d[m].sum() * 100.0),
        })
    pdf_prov_v2 = pd.DataFrame(prov_rows)

    for lbl, pa, cc, pc in [
        ("LT_S1_H", pix_s1_h, "lt_s1_h", "lt_s1_h"),
        ("LT_S1_D", pix_s1_d, "lt_s1_d", "lt_s1_d"),
        ("ST_S3_H", pix_s3_15_h, "st_s3_h", "st_s3_15_h"),
        ("ST_S3_D", pix_s3_15_d, "st_s3_d", "st_s3_15_d"),
    ]:
        vp = float(pa[pmk_all].sum())
        assert abs(vp - float(cdf_v2[cc].sum())) < 1e-3 and abs(vp - float(pdf_prov_v2[pc].sum())) < 1e-3, f"Closure fail {lbl}"

    monthly_s3_v2 = []
    for mi in range(12):
        mh_m = float(m_s3_raw_v2[mi, 0].sum() * Q_NE_ALL)
        md_m = float(m_s3_raw_v2[mi, 1].sum() * Q_NE_ALL)
        monthly_s3_v2.append({
            "month": mi + 1, "H": mh_m, "D": md_m, "H_minus_D": mh_m - md_m,
            "rel_pct": (mh_m - md_m) / md_m * 100.0 if md_m > 0 else 0.0,
        })

    print("[4/4] 生成统一原始精度求差版 Fig5_V2_RawDiff_Jan1Fix（不覆盖已生成原图）...", flush=True)
    rep47_old = json.load(open(os.path.join(ORIG_OUT, "EP_BaseFix_Verification_Report.json"), "r", encoding="utf-8"))
    ap_old = rep47_old["3_Station_vs_Grid_After_UTC8_Fix"]["All_Populated_Cells"]
    ap_new = sg_v2["All_Populated_Cells"]

    def fmt_signed(v, decimals=2, suffix=""):
        return f"{'+' if v >= 0 else chr(0x2212)}{abs(v):.{decimals}f}{suffix}"

    def fig5_display_strings(ap_blk):
        pa, pw, ex = ap_blk["PWE_annual_H_D_diff_pct"], ap_blk["PWE_winter_H_D_diff_pct"], ap_blk["pop_exc75_days_H_D_diff_pct"]
        return {
            "ann_H": f"{pa[0]:.2f}", "ann_D": f"{pa[1]:.2f}", "ann_diff": f"{fmt_signed(pa[2], 2)} ({fmt_signed(pa[3], 1, '%')})",
            "win_H": f"{pw[0]:.2f}", "win_D": f"{pw[1]:.2f}", "win_diff": f"{fmt_signed(pw[2], 2)} ({fmt_signed(pw[3], 1, '%')})",
            "exc_H": f"{ex[0]:.2f}", "exc_D": f"{ex[1]:.2f}", "exc_diff": f"{fmt_signed(ex[2], 2)} ({fmt_signed(ex[3], 1, '%')})",
        }

    disp_old = fig5_display_strings(ap_old)
    disp_new = fig5_display_strings(ap_new)
    fig5_changed_keys = [k for k in disp_old if disp_old[k] != disp_new[k]]

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral", "Nimbus Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
        "axes.linewidth": 1.05, "xtick.direction": "out", "ytick.direction": "out", "xtick.top": False, "ytick.right": False,
        "xtick.major.width": 0.95, "ytick.major.width": 0.95, "xtick.major.size": 4.0, "ytick.major.size": 4.0,
    })

    def render_fig5_strict_rawdiff(ap_blk, out_png_p, out_pdf_p):
        rmse_h, rmse_d, rmse_raw_diff = [], [], []
        me_h, me_d, me_raw_diff = [], [], []
        for lo, hi in [(-1.0, 35.0), (35.0, 75.0), (75.0, 9999.0)]:
            sub = df_sc44[(df_sc44["obs_daily"] >= lo) & (df_sc44["obs_daily"] < hi)]
            oh, ph, pd_ = sub["obs_daily"].values, sub["pred_hourly_agg"].values, sub["pred_direct_daily"].values
            rh = float(np.sqrt(np.mean((ph - oh) ** 2))); rd = float(np.sqrt(np.mean((pd_ - oh) ** 2)))
            mh_s = float(np.mean(ph - oh)); md_s = float(np.mean(pd_ - oh))
            rmse_h.append(rh); rmse_d.append(rd); rmse_raw_diff.append(rh - rd)
            me_h.append(mh_s); me_d.append(md_s); me_raw_diff.append(mh_s - md_s)

        o75 = df_sc44["obs_daily"].values >= 75.0
        def calc_cls(pa):
            p75 = pa >= 75.0
            tp = float(np.sum(o75 & p75)); fn = float(np.sum(o75 & (~p75))); fp = float(np.sum((~o75) & p75))
            return [tp / (tp + fn) * 100.0, tp / (tp + fn + fp) * 100.0, 2.0 * tp / (2.0 * tp + fp + fn) * 100.0, fp / (tp + fp) * 100.0]
        val_ch = calc_cls(df_sc44["pred_hourly_agg"].values)
        val_cd = calc_cls(df_sc44["pred_direct_daily"].values)
        raw_diff_c = [hv - dv for hv, dv in zip(val_ch, val_cd)]

        pa, pw, ex = ap_blk["PWE_annual_H_D_diff_pct"], ap_blk["PWE_winter_H_D_diff_pct"], ap_blk["pop_exc75_days_H_D_diff_pct"]
        C_HOURLY, E_HOURLY, C_DIRECT, E_DIRECT, DIFF_COL = "#B9DCF2", "#4A86B8", "#F4C2CE", "#C76D82", "#1F4E79"

        def s_ax(ax):
            ax.set_facecolor("white"); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#222222"); ax.spines["bottom"].set_color("#222222")
            ax.spines["left"].set_linewidth(1.05); ax.spines["bottom"].set_linewidth(1.05)
            ax.tick_params(axis="both", top=False, right=False, labelsize=11.4, colors="#111111", width=0.95, length=4.0)

        fig = plt.figure(figsize=(11.0, 7.35), dpi=600); fig.patch.set_facecolor("white")
        outer = gridspec.GridSpec(2, 1, height_ratios=[1.08, 1.0], hspace=0.49, left=0.088, right=0.960, top=0.952, bottom=0.145)
        gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], width_ratios=[1.0, 1.0, 1.24], wspace=0.37)
        ax_a, ax_b, ax_c = fig.add_subplot(gs_top[0, 0]), fig.add_subplot(gs_top[0, 1]), fig.add_subplot(gs_top[0, 2])
        w = 0.36; cats_a = ["Low\n(<35)", "Moderate\n(35\u201375)", "High\n(\u226575)"]

        s_ax(ax_a); x_a = np.arange(3)
        b1 = ax_a.bar(x_a - w/2, rmse_h, width=w, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
        b2 = ax_a.bar(x_a + w/2, rmse_d, width=w, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)
        for i in range(3):
            ax_a.text(x_a[i] - w/2 - 0.04, rmse_h[i] + 0.45, f"{rmse_h[i]:.2f}", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#111111")
            ax_a.text(x_a[i] + w/2 + 0.04, rmse_d[i] + 0.45, f"{rmse_d[i]:.2f}", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#111111")
            ax_a.text(x_a[i], max(rmse_h[i], rmse_d[i]) + 2.55, fmt_signed(rmse_raw_diff[i], 2), ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=DIFF_COL)
        ax_a.set_xticks(x_a); ax_a.set_xticklabels(cats_a, fontsize=11.0); ax_a.set_ylim(0, 30.5); ax_a.set_yticks([0, 7, 14, 21, 28])
        ax_a.set_ylabel("RMSE (\u03bcg/m\u00b3)", fontsize=12.5, labelpad=5)
        ax_a.text(0.50, -0.26, "(a)", transform=ax_a.transAxes, fontsize=13.2, fontweight="bold", ha="center", va="top")

        s_ax(ax_b); x_b = np.arange(3)
        ax_b.bar(x_b - w/2, me_h, width=w, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
        ax_b.bar(x_b + w/2, me_d, width=w, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)
        ax_b.axhline(0.0, color="#666666", lw=0.90, ls="--", zorder=2)
        for i in range(3):
            if me_h[i] >= 0:
                ax_b.text(x_b[i] - w/2 - 0.06, me_h[i] + 0.45, fmt_signed(me_h[i], 2), ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#111111")
                ax_b.text(x_b[i] + w/2 + 0.06, me_d[i] + 0.45, fmt_signed(me_d[i], 2), ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#111111")
                ax_b.text(x_b[i], max(me_h[i], me_d[i]) + 2.45, fmt_signed(me_raw_diff[i], 2), ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=DIFF_COL)
            else:
                off_l = 0.09 if i == 2 else 0.06; off_r = 0.07 if i == 2 else 0.06
                ax_b.text(x_b[i] - w/2 - off_l, me_h[i] - 0.65, fmt_signed(me_h[i], 2), ha="center", va="top", fontsize=9.3, fontweight="bold", color="#111111")
                ax_b.text(x_b[i] + w/2 + off_r, me_d[i] - 0.65, fmt_signed(me_d[i], 2), ha="center", va="top", fontsize=9.3, fontweight="bold", color="#111111")
                ax_b.text(x_b[i], 0.85, fmt_signed(me_raw_diff[i], 2), ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=DIFF_COL)
        ax_b.set_xticks(x_b); ax_b.set_xticklabels(cats_a, fontsize=11.0); ax_b.set_ylim(-23.2, 8.8); ax_b.set_yticks([-20, -10, 0, 5])
        ax_b.set_ylabel("Mean error (\u03bcg/m\u00b3)", fontsize=12.5, labelpad=4)
        ax_b.text(0.50, -0.26, "(b)", transform=ax_b.transAxes, fontsize=13.2, fontweight="bold", ha="center", va="top")

        s_ax(ax_c); cats_c = ["POD", "CSI", "F1-score", "FAR"]; x_c = np.arange(4); wc = 0.36
        ax_c.bar(x_c - wc/2, val_ch, width=wc, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
        ax_c.bar(x_c + wc/2, val_cd, width=wc, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)
        for i in range(4):
            ax_c.text(x_c[i] - wc/2 - 0.04, val_ch[i] + 1.2, f"{val_ch[i]:.1f}", ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#111111")
            ax_c.text(x_c[i] + wc/2 + 0.04, val_cd[i] + 1.2, f"{val_cd[i]:.1f}", ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#111111")
            ax_c.text(x_c[i], max(val_ch[i], val_cd[i]) + 7.2, fmt_signed(raw_diff_c[i], 1, " pp"), ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=DIFF_COL)
        ax_c.set_xticks(x_c); ax_c.set_xticklabels(cats_c, fontsize=11.0); ax_c.set_ylim(0, 89); ax_c.set_yticks([0, 20, 40, 60, 80])
        ax_c.set_ylabel("Exceedance metrics (%)", fontsize=12.5, labelpad=5)
        ax_c.text(0.50, -0.26, "(c)", transform=ax_c.transAxes, fontsize=13.2, fontweight="bold", ha="center", va="top")

        gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.45, 1.0], wspace=0.34)
        ax_d, ax_e = fig.add_subplot(gs_bot[0, 0]), fig.add_subplot(gs_bot[0, 1])

        s_ax(ax_d); cats_d = ["Annual PWE", "Winter PWE"]; val_dh = [pa[0], pw[0]]; val_dd = [pa[1], pw[1]]
        diff_dt = [f"{fmt_signed(pa[2], 2)} ({fmt_signed(pa[3], 1, '%')})", f"{fmt_signed(pw[2], 2)} ({fmt_signed(pw[3], 1, '%')})"]
        x_d = np.arange(2); w_d = 0.29
        ax_d.bar(x_d - w_d/2, val_dh, width=w_d, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
        ax_d.bar(x_d + w_d/2, val_dd, width=w_d, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)
        for i in range(2):
            ax_d.text(x_d[i] - w_d/2, val_dh[i] + 1.0, f"{val_dh[i]:.2f}", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color="#111111")
            ax_d.text(x_d[i] + w_d/2, val_dd[i] + 1.0, f"{val_dd[i]:.2f}", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color="#111111")
            ax_d.text(x_d[i], max(val_dh[i], val_dd[i]) + 5.3, diff_dt[i], ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=DIFF_COL)
        ax_d.set_xticks(x_d); ax_d.set_xticklabels(cats_d, fontsize=11.8); ax_d.set_xlim(-0.55, 1.55); ax_d.set_ylim(0, 65.5); ax_d.set_yticks([0, 20, 40, 60])
        ax_d.set_ylabel("PWE (\u03bcg/m\u00b3)", fontsize=12.5, labelpad=5)
        ax_d.text(0.50, -0.17, "(d)", transform=ax_d.transAxes, fontsize=13.2, fontweight="bold", ha="center", va="top")

        s_ax(ax_e); w_e = 0.29
        ax_e.bar([-w_e/2], [ex[0]], width=w_e, color=C_HOURLY, edgecolor=E_HOURLY, lw=0.90, zorder=3)
        ax_e.bar([w_e/2], [ex[1]], width=w_e, color=C_DIRECT, edgecolor=E_DIRECT, lw=0.90, zorder=3)
        ax_e.text(-w_e/2, ex[0] + 0.40, f"{ex[0]:.2f}", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color="#111111")
        ax_e.text(w_e/2, ex[1] + 0.40, f"{ex[1]:.2f}", ha="center", va="bottom", fontsize=10.6, fontweight="bold", color="#111111")
        ax_e.text(0.0, ex[0] + 2.05, f"{fmt_signed(ex[2], 2)} ({fmt_signed(ex[3], 1, '%')})", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=DIFF_COL)
        ax_e.set_xticks([0.0]); ax_e.set_xticklabels([r"Single-day $\mathrm{PM_{2.5}}$" + " \u2265 75 \u03bcg/m\u00b3"], fontsize=11.4)
        ax_e.set_xlim(-0.55, 0.55); ax_e.set_ylim(0, 22.8); ax_e.set_yticks([0, 5, 10, 15, 20])
        ax_e.set_ylabel("Annual exceedance (days/person)", fontsize=12.5, labelpad=5)
        ax_e.text(0.50, -0.17, "(e)", transform=ax_e.transAxes, fontsize=13.2, fontweight="bold", ha="center", va="top")

        fig.patches.extend([
            FancyBboxPatch((0.015, 0.504), 0.970, 0.474, boxstyle="round,pad=0.008,rounding_size=0.022", transform=fig.transFigure, facecolor="none", edgecolor="#FFFFFF", linewidth=1.05, zorder=0),
            FancyBboxPatch((0.015, 0.072), 0.970, 0.408, boxstyle="round,pad=0.008,rounding_size=0.022", transform=fig.transFigure, facecolor="none", edgecolor="#FFFFFF", linewidth=1.05, zorder=0),
        ])
        leg = fig.legend(
            handles=[b1, b2, Patch(facecolor="none", edgecolor="none")],
            labels=["Hourly-to-daily (H)", "Direct daily (D)", "Pathway difference (H \u2212 D)"],
            loc="lower center", bbox_to_anchor=(0.50, 0.004), ncol=3, frameon=False,
            fontsize=12.4, handlelength=2.1, handletextpad=0.55, columnspacing=2.4,
        )
        leg.get_texts()[2].set_color(DIFF_COL); leg.get_texts()[2].set_fontweight("bold")
        fig.savefig(out_png_p, dpi=600, bbox_inches="tight", pad_inches=0.08, facecolor="white")
        fig.savefig(out_pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.08, facecolor="white")
        plt.close(fig)

    pass  # 已通过审核的图件不重复出图，仅做纯数值核验对比

    rep48_old = json.load(open(os.path.join(ORIG_OUT, "EP_FigS4_and_ExactCIs_Report.json"), "r", encoding="utf-8"))
    rep49_old = json.load(open(os.path.join(ORIG_OUT, "EP_GBD2023_4Suite_Final_Report.json"), "r", encoding="utf-8"))

    pop_cnts = cdf_v2[cdf_v2["pop"] > 0]
    audit_rep = {
        "Generated_At": time.strftime("%Y-%m-%d %H:%M:%S"),
        "Elapsed_Seconds": round(time.time() - t0, 2),
        "1_Canonical_44_Station_Audit": {
            "canonical_44_site_codes": canonical_44_list,
            "n_overlap_with_ninit10": len(overlap_n10),
            "overlap_33_site_codes": overlap_n10,
            "11_sites_only_in_canonical44": only_in_canonical,
            "11_sites_wrongly_in_ninit10": only_in_n10,
            "Old_ninit10_Test44_GridStats": rep47_old["3_Station_vs_Grid_After_UTC8_Fix"]["Test_44_Station_Cells"],
            "Old_ninit10_Train254_GridStats": rep47_old["3_Station_vs_Grid_After_UTC8_Fix"]["Train_254_Station_Cells"],
            "Canonical44_BeforeJan1Fix_Test44_GridStats": sg_v2["Test_44_Canonical_BeforeJan1Fix"],
            "Canonical44_BeforeJan1Fix_Train254_GridStats": sg_v2["Train_254_Canonical_BeforeJan1Fix"],
            "Canonical44_AfterJan1Fix_Test44_GridStats": sg_v2["Test_44_Station_Cells_Canonical"],
            "Canonical44_AfterJan1Fix_Train254_GridStats": sg_v2["Train_254_Station_Cells_Canonical"],
        },
        "2_Jan1_20241231_TrueUTC_Audit": {
            "era5_probe_info": era5_info,
            "day1_20250101_impact": day1_stats,
            "FullDomain_Exposure_Before_Jan1Fix": ap_old,
            "FullDomain_Exposure_After_Jan1Fix": ap_new,
            "Fig5_Display_Strings_Before": disp_old,
            "Fig5_Display_Strings_After": disp_new,
            "Fig5_Changed_Display_Keys": fig5_changed_keys,
        },
        "3_FigS4_Monthly_RFIDW_Before_vs_After": {
            "Old_ninit10_12Months": [
                {k: m[k] for k in ["month", "n_days", "n_active_test_sites", "R2", "r", "RMSE", "NMB_pct", "NME_pct"]}
                for m in rep48_old["FigS4_Monthly_RFIDW_Stats"]
            ],
            "Jan_Canonical44_BeforeJan1Fix": jan_can44_before_day1,
            "New_Canonical44_Jan1Fix_12Months": figs4_v2_stats,
        },
        "4_FourSuite_GBD2023_HIA_V2": {
            "Q_NE_25PLUS_LongTerm": Q_NE_25PLUS,
            "Q_NE_ALL_ShortTerm": Q_NE_ALL,
            "Populated_Counties": int(len(pop_cnts)),
            "Counties_H_gt_D_LT_Suite1": int((pop_cnts["lt_s1_diff"] > 0).sum()),
            "Counties_H_gt_D_ST_Suite3": int((pop_cnts["st_s3_diff"] > 0).sum()),
            "Before_Jan1Fix_LT": rep49_old["LongTerm_Annual_Scaled_qNE25plus"],
            "After_Jan1Fix_LT": lt_scaled_v2,
            "Before_Jan1Fix_ST_Annual": rep49_old["ShortTerm_Annual_Scaled_qNEall"],
            "After_Jan1Fix_ST_Annual": st_ann_scaled_v2,
            "Before_Jan1Fix_ST_Winter": rep49_old["ShortTerm_Winter_Scaled_qNEall"],
            "After_Jan1Fix_ST_Winter": st_win_scaled_v2,
            "Monthly_ShortTerm_Suite3_C0_15_V2": monthly_s3_v2,
            "Station_44_GroundTruth_Benchmarks": rep49_old["Station_44_GroundTruth_Benchmarks"],
        },
        "5_Station_vs_Grid_Full_V2": sg_v2,
    }

    out_rep = os.path.join(V2_DIR, "EP_Audit52_Complete_Comparison_Report.json")
    out_prv = os.path.join(V2_DIR, "EP_GBD2023_Provincial_4Suite_Summary_V2.csv")
    out_cnt = os.path.join(V2_DIR, "EP_GBD2023_508Counties_4Suite_Summary_V2.csv")
    json.dump(audit_rep, open(out_rep, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    pdf_prov_v2.to_csv(out_prv, index=False, encoding="utf-8-sig")
    cdf_v2.to_csv(out_cnt, index=False, encoding="utf-8-sig")

    s1_o = rep49_old["LongTerm_Annual_Scaled_qNE25plus"]["s1_c0_5"]["mid"]
    s1_n = lt_scaled_v2["s1_c0_5"]["mid"]
    s3_o = rep49_old["ShortTerm_Annual_Scaled_qNEall"]["s3_c0_15"]["mid"]
    s3_n = st_ann_scaled_v2["s3_c0_15"]["mid"]
    print("=" * 84)
    print(f"✅ 52_AUDIT_AND_FIX_DONE ({time.time()-t0:.1f}s) | 原始文件 100% 保留未覆盖")
    print(f"   Fig.5 显示数字变更项: {fig5_changed_keys if fig5_changed_keys else 'NONE (0 项变化)'}")
    print(f"   LT Suite1 (H/D/H-D): {s1_o['domain_H']:,.1f}/{s1_o['domain_D']:,.1f}/{s1_o['domain_H_minus_D']:+,.1f} -> {s1_n['domain_H']:,.1f}/{s1_n['domain_D']:,.1f}/{s1_n['domain_H_minus_D']:+,.1f}")
    print(f"   ST Suite3 (H/D/H-D): {s3_o['domain_H']:,.1f}/{s3_o['domain_D']:,.1f}/{s3_o['domain_H_minus_D']:+,.1f} -> {s3_n['domain_H']:,.1f}/{s3_n['domain_D']:,.1f}/{s3_n['domain_H_minus_D']:+,.1f}")
    print("=" * 84, flush=True)


if __name__ == "__main__":
    main()
