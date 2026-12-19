#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import gc, glob, json, math, os, shutil, time, warnings, zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
import joblib, numpy as np, pandas as pd, rasterio, xarray as xr
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds as win_from_bounds
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
import cartopy.io.shapereader as shpreader
from shapely.geometry import Point
from shapely.prepared import prep
try:
    from shapely import vectorized as shp_vec; HAS_SV = True
except ImportError:
    HAS_SV = False
try:
    import chinese_calendar as conc
except ImportError:
    conc = None

warnings.filterwarnings("ignore"); np.seterr(divide="ignore", invalid="ignore")
f32, f64 = np.float32, np.float64

BASE = os.path.expanduser("~/bisheshuju")
REPO = "/home/wangzonghan/1" if os.path.exists("/home/wangzonghan/1") else os.path.dirname(os.path.abspath(__file__))
DATA_FILE = f"{BASE}/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet"
TERR_NC, TERR_PQ = f"{BASE}/GEBCO/GEBCO_2025_YRD_1km_with_slope.nc", f"{BASE}/Grid_Features/Grid_Terrain_Features.parquet"
EAST_LC_NC, COMP_LC_NC = f"{BASE}/LandCover/YRD_LandCover_Fractions_1km_Final.nc", f"{BASE}/LandCover/YRD_LandCover_Fractions_1km_9Prov_Complete.nc"
CENT_DIR, CENT_ZIPS = "/data/Environment/1米国土资源/7710674中", ["Central_Henan.zip", "Central_Hubei.zip"]
POP_TIF = "/home/wangzonghan/Population_Raw/chn_pop_2025_CN_1km_R2025A_UA_v1.tif"
POP_OLD_NC, POP_NEW_NC = f"{BASE}/Population/YRD_Population_1km_2025.nc", f"{BASE}/Population/YRD_Population_0p01deg_2025_Conserved.nc"
HM_P, HF_P = f"{BASE}/Results/Models_随机森林/best_rf_model_terrain.pkl", f"{BASE}/Results/Models_随机森林/best_features_list_terrain.pkl"
DM_P, DF_P = f"{BASE}/Results/Models_对照组_日均RF/best_rf_daily_model.pkl", f"{BASE}/Results/Models_对照组_日均RF/best_features_list_daily.pkl"
INF_DIR = "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/Inference_Features"
CUBE_DIR = "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/EP_UTC8_9Prov_Daily_Cube"
PROV_SHP = "/home/yanchengzhu/Map/GIS/中国_省.shp"
OUT_DIR = os.path.join(REPO, "EP_BaseFix_Outputs")

NY = NX = 851; N_PIX = NY * NX
LAT_1D, LON_1D = np.round(np.linspace(27.0, 35.5, NY), 3), np.round(np.linspace(114.5, 123.0, NX), 3)
LC_MAP = {1:"traffic", 2:"forest", 3:"shrubland", 4:"grassland", 5:"cropland", 6:"building", 7:"barren", 9:"water", 10:"wetland"}
LC_IDS = list(LC_MAP.keys()); LC_NAMES = [LC_MAP[k] for k in LC_IDS]
PMORT = {"上海":6.61, "江苏":7.80, "浙江":6.54, "安徽":8.67, "江西":7.51, "河南":8.39, "山东":8.21, "福建":6.89, "湖北":8.86}
PORDER = ["上海", "江苏", "浙江", "安徽", "江西", "山东", "福建", "河南", "湖北", "其他/海岸边缘"]
PEN = {"上海":"Shanghai","江苏":"Jiangsu","浙江":"Zhejiang","安徽":"Anhui","江西":"Jiangxi","山东":"Shandong","福建":"Fujian","河南":"Henan","湖北":"Hubei","其他/海岸边缘":"Other/Coastal"}
MET_COLS = ["ERA5_BLH", "ERA5_D2M", "ERA5_T2M", "ERA5_TP", "ERA5_WIND"]

def _align_da_2d(da):
    if "longitude" in da.dims: da = da.rename({"longitude": "lon", "latitude": "lat"})
    return da.sel(lat=LAT_1D, lon=LON_1D, method="nearest").values

def _proc_lc_tif(args):
    tp, t_tr, t_sh = args
    if not os.path.exists(tp): return None
    try:
        tl, tb, tr, tt = rasterio.transform.array_bounds(*t_sh, t_tr)
        with rasterio.open(tp) as src:
            if src.crs is None: return None
            sl, sb, sr_, st = src.bounds if str(src.crs).upper() == "EPSG:4326" else transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
            if sr_ < tl or sl > tr or sb > tt or st < tb: return None
            sw, sh_ = src.width, src.height; ds_r = 0.1
            dw, dh = max(1, int(np.ceil(sw * ds_r))), max(1, int(np.ceil(sh_ * ds_r)))
            ds_arr = np.zeros((dh, dw), dtype=np.uint8)
            ds_tr = src.transform * rasterio.Affine.scale(1.0 / ds_r, 1.0 / ds_r)
            bs = 8192
            for yb in range(max(1, int(np.ceil(sh_ / bs)))):
                for xb in range(max(1, int(np.ceil(sw / bs)))):
                    xo, yo = xb * bs, yb * bs; ww, wh = min(bs, sw - xo), min(bs, sh_ - yo)
                    blk = src.read(1, window=Window(xo, yo, ww, wh), out_shape=(max(1, int(wh * ds_r)), max(1, int(ww * ds_r))), resampling=Resampling.nearest)
                    dy, dx = int(yo * ds_r), int(xo * ds_r); eh, ew = min(dh, dy + blk.shape[0]), min(dw, dx + blk.shape[1])
                    ds_arr[dy:eh, dx:ew] = blk[:eh - dy, :ew - dx]
            scrs = src.crs
        out = np.zeros((len(LC_IDS), t_sh[0], t_sh[1]), dtype=f32)
        for i, cid in enumerate(LC_IDS):
            bm = (ds_arr == cid).astype(f32)
            if not np.any(bm): continue
            reproject(source=bm, destination=out[i], src_transform=ds_tr, src_crs=scrs, dst_transform=t_tr, dst_crs="EPSG:4326", resampling=Resampling.average, num_threads=6)
        return out
    except Exception:
        return None

def step1_landcover():
    print("\n[1/3] 增量补齐河南、湖北 SinoLC-1 土地覆盖...", flush=True)
    with xr.open_dataset(EAST_LC_NC) as dse:
        east = np.stack([_align_da_2d(dse[f"{c}_frac"]).astype(f32) for c in LC_NAMES], axis=0)
    ev = ~np.isnan(east[0])
    if os.path.exists(COMP_LC_NC):
        print(f"  -> 读取已缓存的 9 省土地覆盖: {COMP_LC_NC}", flush=True)
        with xr.open_dataset(COMP_LC_NC) as dsc:
            comp = np.stack([_align_da_2d(dsc[f"{c}_frac"]).astype(f32) for c in LC_NAMES], axis=0)
    else:
        t0 = time.time(); t_sh = (NY, NX)
        t_tr = from_bounds(float(LON_1D.min()), float(LAT_1D.min()), float(LON_1D.max()), float(LAT_1D.max()), NX, NY)
        shm_ok = os.path.exists("/dev/shm") and shutil.disk_usage("/dev/shm").free >= 28 * (1024 ** 3)
        tmp_r = "/dev/shm/sinolc_p47" if shm_ok else "/data/Machine_Learning/wangzonghan/tmp_sinolc_p47"
        os.makedirs(tmp_r, exist_ok=True); craw = np.zeros((len(LC_IDS), NY, NX), dtype=f32); hits = 0
        try:
            for zn in CENT_ZIPS:
                zp = os.path.join(CENT_DIR, zn); pd_ = os.path.join(tmp_r, zn[:-4])
                shutil.rmtree(pd_, ignore_errors=True); os.makedirs(pd_, exist_ok=True)
                print(f"  -> 解压并扫描 {zn} ...", flush=True)
                with zipfile.ZipFile(zp, "r") as zf:
                    for m in zf.namelist():
                        if m.lower().endswith((".tif", ".tiff")): zf.extract(m, pd_)
                tifs = [os.path.join(r, fn) for r, _, fs in os.walk(pd_) for fn in sorted(fs) if fn.lower().endswith((".tif", ".tiff"))]
                with ProcessPoolExecutor(max_workers=4) as ex:
                    for fut in as_completed([ex.submit(_proc_lc_tif, (tp, t_tr, t_sh)) for tp in tifs]):
                        a = fut.result()
                        if a is not None and np.sum(a) > 0: craw += a; hits += 1
                shutil.rmtree(pd_, ignore_errors=True)
                print(f"     {zn} 完成 (累计命中相交瓦片 {hits} 块)", flush=True)
        finally:
            shutil.rmtree(tmp_r, ignore_errors=True)
        craw = craw[:, ::-1, :]
        csum = np.sum(craw, axis=0); cv = csum > 0.001
        xg, _ = np.meshgrid(LON_1D, LAT_1D)
        assert float(xg[cv].mean()) < 117.5, "豫鄂土地覆盖经度方位异常！"
        comp = east.copy(); only_c = (~ev) & cv
        comp[:, only_c] = np.clip(craw[:, only_c] / csum[None, only_c], 0.0, 1.0)
        both = ev & cv
        if np.any(both):
            wc = np.clip(csum[both], 0.0, 0.95)
            bl = (1.0 - wc)[None, :] * east[:, both] + craw[:, both]
            comp[:, both] = np.clip(bl / np.maximum(np.sum(bl, axis=0, keepdims=True), 1e-6), 0.0, 1.0)
        dso = xr.Dataset({f"{c}_frac": xr.DataArray(comp[i].astype(f32), dims=["lat", "lon"], coords={"lat": LAT_1D, "lon": LON_1D}) for i, c in enumerate(LC_NAMES)})
        dso.to_netcdf(COMP_LC_NC, encoding={v: {"zlib": True, "complevel": 5, "dtype": "float32", "_FillValue": np.nan} for v in dso.data_vars})
        print(f"  -> 9 省土地覆盖保存完成 ({time.time()-t0:.1f}s), 新增覆盖 {int(only_c.sum()):,} 格点", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez_compressed(f"{OUT_DIR}/EP_LandCover_9Prov_851x851.npz", s2_lon=LON_1D.astype(f32), s2_lat=LAT_1D.astype(f32), **{f"{c}_frac": comp[i].astype(f32) for i, c in enumerate(LC_NAMES)})
    return ev, ~np.isnan(comp[0]), comp

def step2_worldpop():
    print("\n[2/3] 面积严格守恒重采样 WorldPop 2025 + 球面真实人口密度...", flush=True)
    with xr.open_dataset(POP_OLD_NC) as dpo:
        pv = [v for v in dpo.data_vars if dpo[v].size == N_PIX][0]
        old_p = np.maximum(np.nan_to_num(_align_da_2d(dpo[pv]).astype(f64), nan=0.0), 0.0)
    dw, ds_, de, dn = 114.495, 26.995, 123.005, 35.505
    d_tr = from_bounds(dw, ds_, de, dn, NX, NY)
    with rasterio.open(POP_TIF) as src:
        dx, dy = abs(float(src.transform.a)), abs(float(src.transform.e))
        wb = win_from_bounds(dw - 0.05, ds_ - 0.05, de + 0.05, dn + 0.05, src.transform).round_offsets().round_lengths()
        rw = src.read(1, window=wb).astype(f64); wt = src.window_transform(wb); nd = src.nodata
        x0 = wt.c + np.arange(rw.shape[1]) * wt.a; x1 = x0 + wt.a
        y0 = wt.f + np.arange(rw.shape[0]) * wt.e; y1 = y0 + wt.e
        ox = np.maximum(0.0, np.minimum(np.maximum(x0, x1), de) - np.maximum(np.minimum(x0, x1), dw)) / dx
        oy = np.maximum(0.0, np.minimum(np.maximum(y0, y1), dn) - np.maximum(np.minimum(y0, y1), ds_)) / dy
        val = np.isfinite(rw) & (rw > 0.0) & (True if nd is None else (rw != float(nd)))
        cln = np.where(val, rw, 0.0); raw_sum = float(np.sum(cln * np.outer(oy, ox)))
        dens_dst = np.zeros((NY, NX), dtype=f64)
        reproject(source=cln / (dx * dy), destination=dens_dst, src_transform=wt, src_crs=src.crs, dst_transform=d_tr, dst_crs="EPSG:4326", resampling=Resampling.average, src_nodata=None, dst_nodata=None)
    pop_new = np.maximum(dens_dst[::-1, :] * 1e-4, 0.0)
    lat2d = np.repeat(LAT_1D[:, None], NX, axis=1)
    area2d = (6371.0072 ** 2) * np.radians(0.01) * (np.sin(np.radians(lat2d + 0.005)) - np.sin(np.radians(lat2d - 0.005)))
    dens_km2 = pop_new / area2d
    dso = xr.Dataset({
        "pop_count": xr.DataArray(pop_new.astype(f32), dims=["lat", "lon"], coords={"lat": LAT_1D, "lon": LON_1D}),
        "pop_density_km2": xr.DataArray(dens_km2.astype(f32), dims=["lat", "lon"], coords={"lat": LAT_1D, "lon": LON_1D}),
        "cell_area_km2": xr.DataArray(area2d.astype(f32), dims=["lat", "lon"], coords={"lat": LAT_1D, "lon": LON_1D}),
    })
    dso.to_netcdf(POP_NEW_NC, encoding={v: {"zlib": True, "complevel": 5, "dtype": "float32"} for v in dso.data_vars})
    ns = float(pop_new.sum())
    print(f"  -> 原始框内积分: {raw_sum/1e6:.4f}M | 守恒重采样: {ns/1e6:.4f}M (守恒率 {ns/raw_sum*100:.4f}%) | 旧版: {old_p.sum()/1e6:.4f}M", flush=True)
    return old_p, pop_new, dens_km2, area2d, {
        "raw_tif_src_res_deg": [dx, dy], "exact_raw_box_sum_millions": raw_sum / 1e6,
        "conserved_0p01_sum_millions": ns / 1e6, "mass_conservation_pct": ns / raw_sum * 100.0,
        "old_buggy_nc_sum_millions": float(old_p.sum()) / 1e6, "populated_cells_gt0": int((pop_new > 0).sum()),
        "mean_cell_area_km2": float(area2d.mean()),
    }

def bp(model, X, bs=250000):
    Xc = np.ascontiguousarray(X, dtype=f32); out = []
    for i in range(0, len(Xc), bs):
        p = model.predict(Xc[i:i + bs])
        p = p.get() if hasattr(p, "get") else (p.to_numpy() if hasattr(p, "to_numpy") else p)
        out.append(np.asarray(p, dtype=f64))
    return np.concatenate(out)

def _load_dem_slope_safe(gfs0):
    try:
        g0 = pd.read_parquet(gfs0, columns=["lon", "lat", "hour", "DEM", "Slope"])
        g0 = g0[np.rint(g0["hour"].values).astype(int) == 0]
        if len(g0) > 0:
            dem_f, slp_f = np.zeros(N_PIX, dtype=f32), np.zeros(N_PIX, dtype=f32)
            iy = np.clip(np.rint((g0["lat"].values - 27.0) * 100).astype(np.int64), 0, NY - 1)
            ix = np.clip(np.rint((g0["lon"].values - 114.5) * 100).astype(np.int64), 0, NX - 1)
            pid = iy * NX + ix
            dem_f[pid] = np.nan_to_num(g0["DEM"].values, nan=0.0).astype(f32)
            slp_f[pid] = np.nan_to_num(g0["Slope"].values, nan=0.0).astype(f32)
            return dem_f, slp_f, "Inference_Parquet_Day0"
    except Exception:
        pass
    if os.path.exists(TERR_PQ):
        tdf = pd.read_parquet(TERR_PQ, columns=["lon", "lat", "DEM", "Slope"])
        dem_f, slp_f = np.zeros(N_PIX, dtype=f32), np.zeros(N_PIX, dtype=f32)
        iy = np.clip(np.rint((tdf["lat"].values - 27.0) * 100).astype(np.int64), 0, NY - 1)
        ix = np.clip(np.rint((tdf["lon"].values - 114.5) * 100).astype(np.int64), 0, NX - 1)
        pid = iy * NX + ix
        dem_f[pid] = np.nan_to_num(tdf["DEM"].values, nan=0.0).astype(f32)
        slp_f[pid] = np.nan_to_num(tdf["Slope"].values, nan=0.0).astype(f32)
        return dem_f, slp_f, "Grid_Terrain_Features.parquet"
    with xr.open_dataset(TERR_NC) as dst:
        v2d = [v for v in dst.data_vars if dst[v].size == N_PIX]
        dv = next((v for v in v2d if v.lower() in ("dem", "z_high", "elevation")), v2d[0])
        sv = next((v for v in v2d if "slope" in v.lower()), v2d[-1])
        dem_f = np.nan_to_num(_align_da_2d(dst[dv]).reshape(N_PIX), nan=0.0).astype(f32)
        slp_f = np.nan_to_num(_align_da_2d(dst[sv]).reshape(N_PIX), nan=0.0).astype(f32)
        return dem_f, slp_f, f"TERR_NC({dv},{sv})"

def step3_inference_and_summary(old_p, pop_new, dens_km2, area2d, ev2d, cv2d, comp_lc):
    print("\n[3/3] UTC+8 北京时间对齐 + 9 省土地覆盖 365 天 1-km 双路径重推...", flush=True)
    hm, hf = joblib.load(HM_P), list(joblib.load(HF_P))
    dm, df = joblib.load(DM_P), list(joblib.load(DF_P))
    gfs = sorted(glob.glob(f"{INF_DIR}/YRD_Grid_Hourly_Features_Terrain_2025*.parquet"))
    assert len(gfs) == 365, f"Parquet 数量不是 365: {len(gfs)}"

    dem_f, slp_f, terr_src = _load_dem_slope_safe(gfs[0])
    st_cols = {"DEM": dem_f, "Slope": slp_f, "POPULATION": np.nan_to_num(old_p.reshape(N_PIX), nan=0.0).astype(f32)}
    sea_m = np.isnan(comp_lc[0].reshape(N_PIX))
    for i, c in enumerate(LC_NAMES):
        a = comp_lc[i].reshape(N_PIX).copy(); a[sea_m] = 1.0 if c == "water" else 0.0
        st_cols[f"LC_{c}_frac"] = np.nan_to_num(a, nan=0.0).astype(f32)

    known_feats = set(st_cols.keys()) | set(MET_COLS) | {"AOD", "NDVI", "hour", "month", "season", "day_of_week", "is_weekend", "is_holiday"}
    unmapped = [f for f in set(hf + df) if f not in known_feats]
    print(f"  -> 地形源: {terr_src} | DEM[{dem_f.min():.1f}..{dem_f.max():.1f}m], Slope[{slp_f.min():.2f}..{slp_f.max():.2f}°] | 未映射特征: {unmapped}", flush=True)
    assert len(unmapped) == 0, f"存在未映射特征: {unmapped}"

    os.makedirs(CUBE_DIR, exist_ok=True)
    ch_p, cd_p, dj_p = f"{CUBE_DIR}/PM25_Daily_H_2025_365x724201_float32.npy", f"{CUBE_DIR}/PM25_Daily_D_2025_365x724201_float32.npy", f"{CUBE_DIR}/dates_2025_UTC8_9Prov.json"
    if os.path.exists(ch_p) and os.path.exists(cd_p) and os.path.exists(dj_p):
        print(f"  -> 直接映射已完成的全年立方体: {CUBE_DIR}", flush=True)
        cube_h, cube_d, dlist = np.load(ch_p, mmap_mode="r"), np.load(cd_p, mmap_mode="r"), json.load(open(dj_p))["dates"]
    else:
        t0 = time.time()
        hm_mm = np.lib.format.open_memmap(ch_p + ".tmp.npy", mode="w+", dtype=f32, shape=(365, N_PIX))
        dm_mm = np.lib.format.open_memmap(cd_p + ".tmp.npy", mode="w+", dtype=f32, shape=(365, N_PIX))
        p_exp, h_exp = np.repeat(np.arange(N_PIX, dtype=np.int64), 24), np.tile(np.arange(24, dtype=np.int64), N_PIX)
        X_dy = np.empty((N_PIX, len(df)), dtype=f32)
        for j, fn in enumerate(df):
            if fn in st_cols: X_dy[:, j] = st_cols[fn]
        prev16 = None; dlist = []; CK = 65000
        for idx, fp in enumerate(gfs):
            dr = os.path.basename(fp).split("_")[-1].split(".")[0]
            dt = pd.Timestamp(f"{dr[:4]}-{dr[4:6]}-{dr[6:8]}"); ds = dt.strftime("%Y-%m-%d"); dlist.append(ds)
            pdf = pd.read_parquet(fp, columns=["lon", "lat", "hour", "AOD", "NDVI"] + MET_COLS)
            iy = np.clip(np.rint((pdf["lat"].values - 27.0) * 100).astype(np.int64), 0, NY - 1)
            ix = np.clip(np.rint((pdf["lon"].values - 114.5) * 100).astype(np.int64), 0, NX - 1)
            pid = iy * NX + ix
            hr = np.clip(np.rint(pdf["hour"].values).astype(np.int64), 0, 23)
            if len(pdf) == N_PIX * 24 and np.array_equal(pid, p_exp) and np.array_equal(hr, h_exp):
                aod = pdf["AOD"].values.reshape(N_PIX, 24)[:, 0].astype(f32).copy()
                ndv = pdf["NDVI"].values.reshape(N_PIX, 24)[:, 0].astype(f32).copy()
                e_utc = {v: pdf[v].values.reshape(N_PIX, 24).astype(f32).copy() for v in MET_COLS}
            else:
                a2, n2 = np.zeros((N_PIX, 24), dtype=f32), np.zeros((N_PIX, 24), dtype=f32)
                a2[pid, hr], n2[pid, hr] = pdf["AOD"].values, pdf["NDVI"].values
                aod, ndv = a2[:, 0].copy(), n2[:, 0].copy(); e_utc = {}
                for v in MET_COLS:
                    b = np.zeros((N_PIX, 24), dtype=f32); b[pid, hr] = pdf[v].values; e_utc[v] = b
            del pdf
            e_bjt = {}
            for v in MET_COLS:
                ba = np.empty((N_PIX, 24), dtype=f32)
                ba[:, 0:8] = e_utc[v][:, 0:1] if prev16 is None else prev16[v]
                ba[:, 8:24] = e_utc[v][:, 0:16]; e_bjt[v] = ba
            prev16 = {v: e_utc[v][:, 16:24].copy() for v in MET_COLS}; del e_utc
            is_hol = 0.0
            if conc is not None:
                try: is_hol = 1.0 if conc.is_holiday(dt.date()) else 0.0
                except Exception: is_hol = 0.0
            cal = {"month": f32(dt.month), "season": f32(dt.month % 12 // 3 + 1), "day_of_week": f32(dt.weekday()),
                   "is_weekend": f32(1.0 if dt.weekday() in (5, 6) else 0.0), "is_holiday": f32(is_hol)}
            vh = np.empty(N_PIX, dtype=f32)
            for p0 in range(0, N_PIX, CK):
                p1 = min(N_PIX, p0 + CK); cl = p1 - p0; Xc = np.empty((cl * 24, len(hf)), dtype=f32)
                for j, fn in enumerate(hf):
                    if fn == "hour": Xc[:, j] = np.tile(np.arange(24, dtype=f32), cl)
                    elif fn == "AOD": Xc[:, j] = np.repeat(aod[p0:p1], 24)
                    elif fn == "NDVI": Xc[:, j] = np.repeat(ndv[p0:p1], 24)
                    elif fn in e_bjt: Xc[:, j] = e_bjt[fn][p0:p1, :].reshape(cl * 24)
                    elif fn in cal: Xc[:, j] = cal[fn]
                    elif fn in st_cols: Xc[:, j] = np.repeat(st_cols[fn][p0:p1], 24)
                    else: Xc[:, j] = 0.0
                vh[p0:p1] = np.clip(bp(hm, Xc), 0.0, 300.0).reshape(cl, 24).mean(axis=1).astype(f32)
            for j, fn in enumerate(df):
                if fn == "AOD": X_dy[:, j] = aod
                elif fn == "NDVI": X_dy[:, j] = ndv
                elif fn in e_bjt: X_dy[:, j] = e_bjt[fn].mean(axis=1, dtype=f64).astype(f32)
                elif fn in cal: X_dy[:, j] = cal[fn]
                elif fn not in st_cols: X_dy[:, j] = 0.0
            vd = np.clip(bp(dm, X_dy), 0.0, 300.0).astype(f32)
            hm_mm[idx, :], dm_mm[idx, :] = vh, vd
            if idx == 0 or (idx + 1) % 25 == 0 or idx + 1 == 365:
                hm_mm.flush(); dm_mm.flush(); el = time.time() - t0
                eta = el / (idx + 1) * (365 - idx - 1)
                print(f"  -> Day {idx+1:3d}/365 ({ds}) | H={float(vh.mean()):5.2f}, D={float(vd.mean()):5.2f} | 已用 {el/60:.1f}m, 预计剩余 {eta/60:.1f}m", flush=True)
            del e_bjt, aod, ndv
            if (idx + 1) % 50 == 0: gc.collect()
        hm_mm.flush(); dm_mm.flush(); del hm_mm, dm_mm
        os.replace(ch_p + ".tmp.npy", ch_p); os.replace(cd_p + ".tmp.npy", cd_p)
        json.dump({"dates": dlist, "timezone": "UTC+8"}, open(dj_p, "w"), indent=2)
        cube_h, cube_d = np.load(ch_p, mmap_mode="r"), np.load(cd_p, mmap_mode="r")

    lons_f, lats_f = np.tile(LON_1D, NY).astype(f64), np.repeat(LAT_1D, NX).astype(f64)
    pop_f, land9_f, east7_f = pop_new.reshape(N_PIX).astype(f64), cv2d.reshape(N_PIX), ev2d.reshape(N_PIX)
    act = (pop_f > 0) | land9_f
    pzh, mr = np.full(N_PIX, "其他/海岸边缘", dtype=object), np.full(N_PIX, 8.04e-3, dtype=f64)
    vi = np.where(act)[0]; vx, vy = lons_f[vi], lats_f[vi]; mt = np.zeros(len(vi), dtype=bool)
    for rec in shpreader.Reader(PROV_SHP).records():
        pk = next((k for v in rec.attributes.values() if v is not None for k in PMORT if k in str(v)), None)
        if not pk: continue
        x0, y0, x1, y1 = rec.geometry.bounds; cd = np.where((~mt) & (vx >= x0) & (vx <= x1) & (vy >= y0) & (vy <= y1))[0]
        if len(cd):
            ins = shp_vec.contains(rec.geometry, vx[cd], vy[cd]) if HAS_SV else np.array([prep(rec.geometry).contains(Point(x, y)) for x, y in zip(vx[cd], vy[cd])], dtype=bool)
            ht = cd[ins]; pzh[vi[ht]] = pk; mr[vi[ht]] = PMORT[pk] / 1000.0; mt[ht] = True
    p2c = {n: i for i, n in enumerate(PORDER)}
    pcode = np.array([p2c.get(p, 9) for p in pzh], dtype=np.int8); pcode[~act] = -1

    sb = {k: math.log(1.0 + v / 100.0) / 10.0 for k, v in [("s3_mid",0.41),("s3_low",0.32),("s3_high",0.50),("s4_mid",0.22),("s4_low",0.15),("s4_high",0.28),("leg068",0.68)]}
    af_fn = lambda c, b, c0: 1.0 - np.exp(-b * np.maximum(0.0, c - c0))
    sh = np.zeros(N_PIX); sd = np.zeros(N_PIX); swh = np.zeros(N_PIX); swd = np.zeros(N_PIX); nw = 0
    e75h = np.zeros(N_PIX, dtype=np.uint16); e75d = np.zeros(N_PIX, dtype=np.uint16)
    e35h = np.zeros(N_PIX, dtype=np.uint16); e35d = np.zeros(N_PIX, dtype=np.uint16)
    afs = {k: np.zeros(N_PIX) for k in ["s3_15_mid_h","s3_15_mid_d","s3_15_low_h","s3_15_low_d","s3_15_high_h","s3_15_high_d","s3_75_mid_h","s3_75_mid_d","s3_75_low_h","s3_75_low_d","s3_75_high_h","s3_75_high_d","s3_0_mid_h","s3_0_mid_d","s4_15_mid_h","s4_15_mid_d","s4_15_low_h","s4_15_low_d","s4_15_high_h","s4_15_high_d","s4_75_mid_h","s4_75_mid_d","legacy068_15_h","legacy068_15_d"]}
    m_s3 = np.zeros((12, 2, len(PORDER))); ph = pd_ = None; db = pop_f * mr / 365.0
    pm_masks = [(pcode == i) & (pop_f > 0) for i in range(len(PORDER))]
    for idx, ds in enumerate(dlist):
        vh, vd = np.asarray(cube_h[idx], dtype=f64), np.asarray(cube_d[idx], dtype=f64); mi = int(ds[5:7]) - 1
        sh += vh; sd += vd
        if (mi + 1) in (12, 1, 2): swh += vh; swd += vd; nw += 1
        e75h += (vh >= 75.0).astype(np.uint16); e75d += (vd >= 75.0).astype(np.uint16)
        e35h += (vh >= 35.0).astype(np.uint16); e35d += (vd >= 35.0).astype(np.uint16)
        ch = vh if ph is None else 0.5 * (vh + ph); cd = vd if pd_ is None else 0.5 * (vd + pd_); ph, pd_ = vh, vd
        for c0, tg in [(15.0, "15"), (75.0, "75")]:
            for lv in ["mid", "low", "high"]:
                ah, ad = af_fn(ch, sb[f"s3_{lv}"], c0), af_fn(cd, sb[f"s3_{lv}"], c0)
                afs[f"s3_{tg}_{lv}_h"] += ah; afs[f"s3_{tg}_{lv}_d"] += ad
                if c0 == 15.0 and lv == "mid":
                    for pi, pmk in enumerate(pm_masks):
                        if np.any(pmk):
                            m_s3[mi, 0, pi] += float(np.sum(db[pmk] * ah[pmk])); m_s3[mi, 1, pi] += float(np.sum(db[pmk] * ad[pmk]))
        afs["s3_0_mid_h"] += af_fn(ch, sb["s3_mid"], 0.0); afs["s3_0_mid_d"] += af_fn(cd, sb["s3_mid"], 0.0)
        for lv in ["mid", "low", "high"]:
            afs[f"s4_15_{lv}_h"] += af_fn(ch, sb[f"s4_{lv}"], 15.0); afs[f"s4_15_{lv}_d"] += af_fn(cd, sb[f"s4_{lv}"], 15.0)
        afs["s4_75_mid_h"] += af_fn(ch, sb["s4_mid"], 75.0); afs["s4_75_mid_d"] += af_fn(cd, sb["s4_mid"], 75.0)
        afs["legacy068_15_h"] += af_fn(ch, sb["leg068"], 15.0); afs["legacy068_15_d"] += af_fn(cd, sb["leg068"], 15.0)

    mh, md, wh, wd = sh / 365.0, sd / 365.0, swh / max(1, nw), swd / max(1, nw); pmk_all = pop_f > 0
    def _sub(m):
        w = pop_f[m]; ws = float(w.sum())
        return {
            "n_cells": int(m.sum()), "pop_millions": ws / 1e6,
            "unw_annual_H_D_diff_pct": [float(mh[m].mean()), float(md[m].mean()), float((mh[m]-md[m]).mean()), float((mh[m].mean()-md[m].mean())/md[m].mean()*100)],
            "PWE_annual_H_D_diff_pct": [float((w*mh[m]).sum()/ws), float((w*md[m]).sum()/ws), float((w*(mh[m]-md[m])).sum()/ws), float((w*(mh[m]-md[m])).sum()/(w*md[m]).sum()*100)],
            "PWE_winter_H_D_diff_pct": [float((w*wh[m]).sum()/ws), float((w*wd[m]).sum()/ws), float((w*(wh[m]-wd[m])).sum()/ws), float((w*(wh[m]-wd[m])).sum()/(w*wd[m]).sum()*100)],
            "pop_exc75_days_H_D_diff_pct": [float((w*e75h[m]).sum()/ws), float((w*e75d[m]).sum()/ws), float((w*(e75h[m].astype(f64)-e75d[m].astype(f64))).sum()/ws), float((w*(e75h[m].astype(f64)-e75d[m].astype(f64))).sum()/max(1e-9,(w*e75d[m]).sum())*100)],
        }
    p_brk = {}
    for pi, pn in enumerate(PORDER):
        m = pm_masks[pi]
        if not np.any(m): continue
        s = _sub(m); s.update({"province_en": PEN[pn], "crude_mort_permille": float(mr[m][0]*1000), "lc_valid_before_pct": float(east7_f[m].mean()*100), "lc_valid_after_pct": float(land9_f[m].mean()*100)})
        p_brk[pn] = s

    sg_chk = {"All_Populated_Cells": _sub(pmk_all)}
    if os.path.exists(DATA_FILE):
        dfs = pd.read_parquet(DATA_FILE, columns=["site_code", "lon", "lat"]).drop_duplicates().reset_index(drop=True)
        dfs["cl"] = KMeans(n_clusters=int(len(dfs)*0.15), random_state=42, n_init=10).fit_predict(dfs[["lon", "lat"]])
        t44 = set(dfs.groupby("cl").apply(lambda x: x.sample(n=1, random_state=42)).reset_index(drop=True)["site_code"])
        dfs["pid"] = np.clip(np.rint((dfs["lat"].values-27.0)*100).astype(int),0,NY-1)*NX + np.clip(np.rint((dfs["lon"].values-114.5)*100).astype(int),0,NX-1)
        for nm, pids in [("Test_44_Station_Cells", dfs[dfs["site_code"].isin(t44)]["pid"]), ("Train_254_Station_Cells", dfs[~dfs["site_code"].isin(t44)]["pid"]), ("All_298_Station_Cells", dfs["pid"])]:
            mk = np.zeros(N_PIX, dtype=bool); mk[np.unique(pids.values)] = True; sg_chk[nm] = _sub(mk)
        mk_all = np.zeros(N_PIX, dtype=bool); mk_all[np.unique(dfs["pid"].values)] = True; sg_chk["Non_Station_Populated_Cells"] = _sub(pmk_all & (~mk_all))
        tr = cKDTree(np.column_stack([dfs["lon"].values*111.32*np.cos(np.radians(31.25)), dfs["lat"].values*111.32]))
        dk, _ = tr.query(np.column_stack([lons_f[pmk_all]*111.32*np.cos(np.radians(31.25)), lats_f[pmk_all]*111.32]), k=1)
        pidx = np.where(pmk_all)[0]; sg_chk["Distance_Bands_PopulatedCells"] = {}
        for lo, hi, lb in [(0,5,"0-5km"),(5,15,"5-15km"),(15,30,"15-30km"),(30,50,"30-50km"),(50,9999,">50km")]:
            bm = np.zeros(N_PIX, dtype=bool); bm[pidx[(dk>=lo)&(dk<hi)]] = True
            if np.any(bm): sg_chk["Distance_Bands_PopulatedCells"][lb] = _sub(bm)
        pv_pos = pop_f[pmk_all]; qe = np.quantile(pv_pos, np.linspace(0, 1, 11)); sg_chk["POP_Deciles_PopulatedCells"] = {}
        for qi in range(10):
            sel = (pv_pos >= qe[qi]) & (pv_pos < qe[qi+1] if qi < 9 else pv_pos <= qe[qi+1])
            bm = np.zeros(N_PIX, dtype=bool); bm[pidx[sel]] = True
            if np.any(bm): sg_chk["POP_Deciles_PopulatedCells"][f"D{qi+1}"] = _sub(bm)

    ab = pop_f * mr
    b1, b2 = math.log(1.11)/10.0, math.log(1.08)/10.0
    def _hp(vh_d, vd_d): return {"H": float(vh_d), "D": float(vd_d), "H_minus_D": float(vh_d-vd_d), "rel_diff_pct": float((vh_d-vd_d)/vd_d*100)}
    hia_prev = {
        "Suite1_LT_ChinaPAR_HR111_C0_5": _hp((ab[pmk_all]*af_fn(mh[pmk_all],b1,5.0)).sum(), (ab[pmk_all]*af_fn(md[pmk_all],b1,5.0)).sum()),
        "Suite2_LT_WHO_RR108_C0_5": _hp((ab[pmk_all]*af_fn(mh[pmk_all],b2,5.0)).sum(), (ab[pmk_all]*af_fn(md[pmk_all],b2,5.0)).sum()),
        "Suite3_ST_Liu2019_ER041_C0_15": _hp((db[pmk_all]*afs["s3_15_mid_h"][pmk_all]).sum(), (db[pmk_all]*afs["s3_15_mid_d"][pmk_all]).sum()),
        "Suite3_ST_Liu2019_ER041_C0_75": _hp((db[pmk_all]*afs["s3_75_mid_h"][pmk_all]).sum(), (db[pmk_all]*afs["s3_75_mid_d"][pmk_all]).sum()),
        "Suite4_ST_Chen2017_ER022_C0_15": _hp((db[pmk_all]*afs["s4_15_mid_h"][pmk_all]).sum(), (db[pmk_all]*afs["s4_15_mid_d"][pmk_all]).sum()),
        "Legacy_ST_Liu2019_ER068_C0_15": _hp((db[pmk_all]*afs["legacy068_15_h"][pmk_all]).sum(), (db[pmk_all]*afs["legacy068_15_d"][pmk_all]).sum()),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez_compressed(
        f"{OUT_DIR}/EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz",
        lon=lons_f.astype(f32), lat=lats_f.astype(f32), pop_conserved=pop_f.astype(f32),
        pop_density_km2=dens_km2.reshape(N_PIX).astype(f32), cell_area_km2=area2d.reshape(N_PIX).astype(f32),
        prov_code=pcode, prov_order=np.array(PORDER, dtype=str), mort_rate=mr.astype(f32), is_land_9prov=land9_f,
        mean_h=mh.astype(f32), mean_d=md.astype(f32), win_h=wh.astype(f32), win_d=wd.astype(f32),
        exc75_h=e75h, exc75_d=e75d, exc35_h=e35h, exc35_d=e35d, monthly_deaths_raw_s3_15=m_s3.astype(f32),
        **{f"sum_af_{k}": v.astype(f32) for k, v in afs.items()},
    )
    return p_brk, sg_chk, hia_prev

def main():
    t0 = time.time(); os.makedirs(OUT_DIR, exist_ok=True)
    ev, cv, clc = step1_landcover()
    old_p, pop_new, dens_km2, area2d, pinfo = step2_worldpop()
    p_brk, sg_chk, hia_prev = step3_inference_and_summary(old_p, pop_new, dens_km2, area2d, ev, cv, clc)
    rep = {
        "Generated_At": time.strftime("%Y-%m-%d %H:%M:%S"), "Elapsed_Seconds": round(time.time() - t0, 1),
        "1_WorldPop_AreaConservation_Fix": pinfo, "2_Provincial_Population_LC_and_PWE": p_brk,
        "3_Station_vs_Grid_After_UTC8_Fix": sg_chk, "4_FourSuite_HIA_RawCrude_Preview": hia_prev,
    }
    rp = f"{OUT_DIR}/EP_BaseFix_Verification_Report.json"
    json.dump(rep, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    ap = sg_chk["All_Populated_Cells"]
    print(f"\n✅ ALL_BASEFIX_DONE ({(time.time()-t0)/60:.1f} min) | Pop={ap['pop_millions']:.2f}M | PWE H={ap['PWE_annual_H_D_diff_pct'][0]:.2f}, D={ap['PWE_annual_H_D_diff_pct'][1]:.2f} ({ap['PWE_annual_H_D_diff_pct'][3]:+.2f}%)", flush=True)

if __name__ == "__main__":
    main()
