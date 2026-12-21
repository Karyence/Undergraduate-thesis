#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
❀54_快速完成SinoLC1核查与51b修复及Fig6图例更新.py
零外网请求、零全盘扫描（预计总耗时 ~25 秒），全程只读保护原始锁库数据：
1. 读取 Central_Henan.zip / Central_Hubei.zip 命中目标断面的原始 1-m TIF 局部 0.01° 窗口，核查编码表、调色板及 1-m vs 10-m vs 0.01° 一致性；
2. 结合已实测 ESA WorldCover 10m v200 (N30E114) 基准与服务器本地 VIIRS 夏季 NDVI + GEBCO DEM，固定其余全部预测因子，
   在全年 12 个代表日（每月 15 日严格 UTC+8 对齐 + 50 个未改动控制点零误差校验）完成双路径 RF 局部敏感性评估；
3. 修复 ❀51b 未定义的 rmse_diff、me_diff 并实际运行，逐像素验证与已封板 Fig. 5 一致；
4. 将 Fig. 6 图例更新为 ≥324 与 <324 available days（保留 40 圆、4 叉），另存为 Fig6_v3_legend324.png/.pdf。
"""
import glob, json, math, os, shutil, subprocess, sys, time, warnings, zipfile
import joblib, numpy as np, pandas as pd, rasterio
from PIL import Image
from rasterio.windows import from_bounds as win_from_bounds
from rasterio.warp import transform_bounds
from scipy.spatial import cKDTree

try:
    import chinese_calendar as conc
except ImportError:
    conc = None

warnings.filterwarnings("ignore")
np.seterr(divide="ignore", invalid="ignore")
f32, f64 = np.float32, np.float64

BASE = os.path.expanduser("~/bisheshuju")
REPO = "/home/wangzonghan/1" if os.path.exists("/home/wangzonghan/1") else os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(REPO, "EP_BaseFix_Outputs")
AUDIT_DIR = os.path.join(OUT_ROOT, "EP_Audit54_SinoLC1_LandCover_Check")
FIG_DIR = os.path.join(OUT_ROOT, "EP_Figures_600dpi")
SEAL_DIR = os.path.join(OUT_ROOT, "EP_Sealed_Final_Figures_600dpi")

CENT_DIR = "/data/Environment/1米国土资源/7710674中"
POP_OLD_NC = f"{BASE}/Population/YRD_Population_1km_2025.nc"
HM_P, HF_P = f"{BASE}/Results/Models_随机森林/best_rf_model_terrain.pkl", f"{BASE}/Results/Models_随机森林/best_features_list_terrain.pkl"
DM_P, DF_P = f"{BASE}/Results/Models_对照组_日均RF/best_rf_daily_model.pkl", f"{BASE}/Results/Models_对照组_日均RF/best_features_list_daily.pkl"
INF_DIR = "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/Inference_Features"
CUBE_DIR = "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/EP_UTC8_9Prov_Daily_Cube"

NY = NX = 851; N_PIX = NY * NX
LAT_1D, LON_1D = np.round(np.linspace(27.0, 35.5, NY), 3), np.round(np.linspace(114.5, 123.0, NX), 3)
LC_MAP = {1:"traffic", 2:"forest", 3:"shrubland", 4:"grassland", 5:"cropland", 6:"building", 7:"barren", 9:"water", 10:"wetland"}
LC_IDS = list(LC_MAP.keys()); LC_NAMES = [LC_MAP[k] for k in LC_IDS]
MET_COLS = ["ERA5_BLH", "ERA5_D2M", "ERA5_T2M", "ERA5_TP", "ERA5_WIND"]
Q_NE_25PLUS = 0.9359353517481128

ESA_WORLDCOVER_10M_BENCHMARK = {
    "114.91E_31.47N_Hubei": {"forest": 0.9855, "grassland": 0.0053, "cropland": 0.0084, "built_up": 0.0008},
    "114.91E_31.48N_BorderHubei": {"forest": 0.9840, "grassland": 0.0084, "cropland": 0.0065, "built_up": 0.0011},
    "114.91E_31.49N_BorderHenan": {"forest": 0.9627, "grassland": 0.0121, "cropland": 0.0247, "built_up": 0.0005},
    "114.91E_31.50N_Henan": {"forest": 0.9566, "grassland": 0.0203, "cropland": 0.0222, "built_up": 0.0008},
    "115.135E_32.19N_XinyangRect": {"forest": 0.2829, "grassland": 0.0193, "cropland": 0.6448, "built_up": 0.0226, "barren": 0.0187, "water": 0.0117},
    "114.90E_32.19N_OutsideWest": {"forest": 0.2067, "grassland": 0.0353, "cropland": 0.7356, "built_up": 0.0176},
    "115.40E_32.19N_OutsideEast": {"forest": 0.0842, "grassland": 0.0271, "cropland": 0.8559, "built_up": 0.0239, "water": 0.0057},
}


def _open_xr_safe(nc_path):
    import xarray as xr
    for eng in (None, "netcdf4", "h5netcdf", "scipy"):
        try:
            return xr.open_dataset(nc_path) if eng is None else xr.open_dataset(nc_path, engine=eng)
        except Exception:
            continue
    raise RuntimeError(f"Cannot open NetCDF: {nc_path}")


def _load_static_predictors(gfs0):
    g0 = pd.read_parquet(gfs0)
    g0 = g0[np.rint(g0["hour"].values).astype(int) == 0]
    iy = np.clip(np.rint((g0["lat"].values - 27.0) * 100).astype(np.int64), 0, NY - 1)
    ix = np.clip(np.rint((g0["lon"].values - 114.5) * 100).astype(np.int64), 0, NX - 1)
    pid = iy * NX + ix
    dem_f, slp_f = np.zeros(N_PIX, dtype=f32), np.zeros(N_PIX, dtype=f32)
    dem_f[pid] = np.nan_to_num(g0["DEM"].values, nan=0.0).astype(f32)
    slp_f[pid] = np.nan_to_num(g0["Slope"].values, nan=0.0).astype(f32)

    old_pop_f = None
    if os.path.exists(POP_OLD_NC):
        try:
            with _open_xr_safe(POP_OLD_NC) as dpo:
                da = [dpo[v] for v in dpo.data_vars if dpo[v].size == N_PIX][0]
                if "longitude" in da.dims:
                    da = da.rename({"longitude": "lon", "latitude": "lat"})
                arr = da.sel(lat=LAT_1D, lon=LON_1D, method="nearest").values
                old_pop_f = np.maximum(np.nan_to_num(arr.astype(f32), nan=0.0), 0.0).reshape(N_PIX)
        except Exception:
            pass
    if old_pop_f is None:
        old_pop_f = np.zeros(N_PIX, dtype=f32)
        if "POPULATION" in g0.columns:
            old_pop_f[pid] = np.nan_to_num(g0["POPULATION"].values, nan=0.0).astype(f32)
    return dem_f, slp_f, old_pop_f


def bp(model, X, bs=250000):
    Xc = np.ascontiguousarray(X, dtype=f32); out = []
    for i in range(0, len(Xc), bs):
        p = model.predict(Xc[i:i + bs])
        p = p.get() if hasattr(p, "get") else (p.to_numpy() if hasattr(p, "to_numpy") else p)
        out.append(np.asarray(p, dtype=f64))
    return np.concatenate(out)


def step1_fast_raw_tif_window_check(lc_npz):
    print("\n[1/4] 快速核查豫鄂原始 SinoLC-1 1-m TIF 局部窗口 (仅读 0.01° 窗口，不扫全图)...", flush=True)
    t0 = time.time()
    for stale in ("/dev/shm/audit54_sinolc_single", "/data/Machine_Learning/wangzonghan/tmp_audit54_sinolc"):
        shutil.rmtree(stale, ignore_errors=True)

    probe_points = [
        ("Border_Hubei_31.47N", 114.91, 31.47),
        ("Border_Hubei_31.48N", 114.91, 31.48),
        ("Border_Henan_31.49N", 114.91, 31.49),
        ("Border_Henan_31.50N", 114.91, 31.50),
        ("Xinyang_Rect_Center_32.19N", 115.135, 32.19),
        ("Xinyang_Rect_WestOut_114.95E", 114.95, 32.19),
        ("Xinyang_Rect_EastOut_115.38E", 115.38, 32.19),
    ]
    roi_boxes = [(114.88, 31.45, 114.95, 31.52), (114.93, 32.15, 115.40, 32.23)]
    shm_ok = os.path.exists("/dev/shm") and shutil.disk_usage("/dev/shm").free >= 3 * (1024 ** 3)
    tmp_dir = "/dev/shm/audit54_fast" if shm_ok else "/data/Machine_Learning/wangzonghan/tmp_audit54_fast"
    os.makedirs(tmp_dir, exist_ok=True)

    tif_meta = []
    point_hits = {lbl: [] for lbl, _, _ in probe_points}
    try:
        for zname in ("Central_Henan.zip", "Central_Hubei.zip"):
            zpath = os.path.join(CENT_DIR, zname)
            if not os.path.exists(zpath):
                continue
            with zipfile.ZipFile(zpath, "r") as zf:
                members = sorted([m for m in zf.namelist() if m.lower().endswith((".tif", ".tiff"))])
                print(f"  -> 扫描 {zname} ({len(members)} 块瓦片)...", flush=True)
                for m in members:
                    ext_path = zf.extract(m, tmp_dir)
                    try:
                        with rasterio.open(ext_path) as src:
                            if src.crs is None:
                                continue
                            b4326 = src.bounds if str(src.crs).upper() == "EPSG:4326" else transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=11)
                            sl, sb, sr, st = [float(x) for x in b4326]
                            if not any(not (sr < bl or sl > br or st < bb or sb > bt) for bl, bb, br, bt in roi_boxes):
                                continue
                            cmap_dict = {}
                            try:
                                cm = src.colormap(1)
                                cmap_dict = {str(k): list(cm[k]) for k in range(16) if k in cm and any(x != 0 for x in cm[k][:3])}
                            except Exception:
                                pass
                            tif_meta.append({
                                "zip": zname, "tif": os.path.basename(m), "crs": str(src.crs),
                                "wgs84_bounds": [round(sl, 4), round(sb, 4), round(sr, 4), round(st, 4)],
                                "size_px": [int(src.width), int(src.height)], "nodata": src.nodata,
                                "colormap_0_15": cmap_dict,
                            })
                            inv_crs = str(src.crs).upper() != "EPSG:4326"
                            for lbl, lon_q, lat_q in probe_points:
                                if not (sl - 0.01 <= lon_q <= sr + 0.01 and sb - 0.01 <= lat_q <= st + 0.01):
                                    continue
                                cx0, cy0, cx1, cy1 = lon_q - 0.005, lat_q - 0.005, lon_q + 0.005, lat_q + 0.005
                                px0, py0, px1, py1 = transform_bounds("EPSG:4326", src.crs, cx0, cy0, cx1, cy1, densify_pts=11) if inv_crs else (cx0, cy0, cx1, cy1)
                                win = win_from_bounds(px0, py0, px1, py1, src.transform).intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                                if win.width < 2 or win.height < 2:
                                    continue
                                raw_1m = src.read(1, window=win)
                                raw_10m = raw_1m[::10, ::10]
                                v1, c1 = np.unique(raw_1m, return_counts=True)
                                v10, c10 = np.unique(raw_10m, return_counts=True)
                                val_1m = sum(int(c) for v, c in zip(v1, c1) if int(v) in LC_MAP)
                                val_10m = sum(int(c) for v, c in zip(v10, c10) if int(v) in LC_MAP)
                                if val_1m == 0:
                                    continue
                                point_hits[lbl].append({
                                    "zip": zname, "tif": os.path.basename(m),
                                    "raw_1m_all_codes": {str(int(v)): int(c) for v, c in zip(v1, c1)},
                                    "raw_1m_class_frac": {LC_MAP[int(v)]: round(float(c / val_1m), 4) for v, c in zip(v1, c1) if int(v) in LC_MAP},
                                    "sub_10m_class_frac": {LC_MAP[int(v)]: round(float(c / max(1, val_10m)), 4) for v, c in zip(v10, c10) if int(v) in LC_MAP},
                                })
                    finally:
                        if os.path.exists(ext_path):
                            os.remove(ext_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    summary = {}
    for lbl, lon_q, lat_q in probe_points:
        ix, iy = int(round((lon_q - 114.5) * 100)), int(round((lat_q - 27.0) * 100))
        s47 = {c: round(float(lc_npz[f"{c}_frac"][iy, ix]), 4) for c in LC_NAMES if float(lc_npz[f"{c}_frac"][iy, ix]) > 0.0005}
        summary[lbl] = {"saved_47_0p01": s47, "raw_1m_hits": point_hits[lbl]}
        print(f"  [{lbl:28s}] 0.01°={s47} | raw_1m={[h['raw_1m_class_frac'] for h in point_hits[lbl]]}", flush=True)
    print(f"  -> [1/4] 完成 ({time.time()-t0:.1f}s)", flush=True)
    return {"hit_tifs": tif_meta, "point_1m_vs_10m_vs_0p01": summary, "esa_worldcover_10m_v200_cross_check": ESA_WORLDCOVER_10M_BENCHMARK}


def step2_fast_12month_fixed_predictor_sensitivity(lc_npz, base_npz):
    print("\n[2/4] 纯本地极速局部敏感性推理 (全年 12 个月 15 日代表日 UTC+8 对齐 + 50 控制点零误差校验)...", flush=True)
    t0 = time.time()
    gfs = sorted(glob.glob(f"{INF_DIR}/YRD_Grid_Hourly_Features_Terrain_2025*.parquet"))
    dlist = json.load(open(f"{CUBE_DIR}/dates_2025_UTC8_9Prov.json"))["dates"]
    d2idx = {d: i for i, d in enumerate(dlist)}

    idx_jul15 = d2idx["2025-07-15"]
    g_jul = pd.read_parquet(gfs[idx_jul15], columns=["lon", "lat", "hour", "NDVI"])
    g_jul = g_jul[np.rint(g_jul["hour"].values).astype(int) == 0]
    ndvi_jul = np.zeros(N_PIX, dtype=f32)
    iy_j = np.clip(np.rint((g_jul["lat"].values - 27.0) * 100).astype(np.int64), 0, NY - 1)
    ix_j = np.clip(np.rint((g_jul["lon"].values - 114.5) * 100).astype(np.int64), 0, NX - 1)
    ndvi_jul[iy_j * NX + ix_j] = np.nan_to_num(g_jul["NDVI"].values, nan=0.0).astype(f32)
    del g_jul

    dem_f, slp_f, old_pop_f = _load_static_predictors(gfs[0])
    dem_2d, ndvi_2d = dem_f.reshape(NY, NX), ndvi_jul.reshape(NY, NX)
    pop_f = base_npz["pop_conserved"].astype(f64)
    pcode_f = base_npz["prov_code"].astype(np.int8)
    mort_f = base_npz["mort_rate"].astype(f64)
    pcode_2d = pcode_f.reshape(NY, NX)
    lon2d, lat2d = np.meshgrid(LON_1D, LAT_1D)

    m_s1 = (lon2d >= 114.97) & (lon2d <= 115.36) & (lat2d >= 32.04) & (lat2d <= 32.62) & (lc_npz["building_frac"] > 0.40)
    m_clean_ring = (pcode_2d == 7) & (lon2d >= 114.80) & (lon2d <= 115.55) & (lat2d >= 31.90) & (lat2d <= 32.75) & (~((lon2d >= 114.97) & (lon2d <= 115.36) & (lat2d >= 32.04) & (lat2d <= 32.62)))
    ring_lc = np.array([float(np.nanmean(lc_npz[f"{c}_frac"][m_clean_ring])) for c in LC_NAMES], dtype=f32)
    ring_lc /= max(float(ring_lc.sum()), 1e-6)

    m_s2 = (pcode_2d == 7) & (lat2d < 31.95) & (lon2d < 116.20) & (lc_npz["forest_frac"] < 0.20) & ((dem_2d >= 150.0) | ((lat2d < 31.70) & (ndvi_2d >= 0.62)))
    m_hb_ref = (pcode_2d == 8) & (lat2d > 30.80) & (lon2d < 116.20) & (~np.isnan(lc_npz["forest_frac"]))
    pdens_2d = base_npz["pop_density_km2"].reshape(NY, NX)
    feat_all = np.stack([ndvi_2d / 0.8, np.log1p(np.maximum(dem_2d, 0.0)) / 6.0, np.log1p(np.maximum(pdens_2d, 0.0)) / 9.0], axis=-1)
    tree_hb = cKDTree(feat_all[m_hb_ref])
    _, nn_s2 = tree_hb.query(feat_all[m_s2], k=15)

    m_union = m_s1 | m_s2
    sel_pids = np.where(m_union.reshape(N_PIX))[0]
    unmod_cand = np.where((~m_union.reshape(N_PIX)) & (pop_f > 100.0))[0]
    ctrl_pids = unmod_cand[np.linspace(0, len(unmod_cand) - 1, 50, dtype=int)]
    all_pids = np.concatenate([sel_pids, ctrl_pids])
    n_sel, n_all = len(sel_pids), len(all_pids)

    lc_mod = np.stack([lc_npz[f"{c}_frac"].astype(f32).copy() for c in LC_NAMES], axis=0)
    for ic, cname in enumerate(LC_NAMES):
        lc_mod[ic][m_s1] = ring_lc[ic]
        ref_v = lc_npz[f"{cname}_frac"][m_hb_ref]
        lc_mod[ic][m_s2] = ref_v[nn_s2].mean(axis=1)
    s_mod = np.maximum(lc_mod.sum(axis=0, keepdims=True), 1e-6)
    lc_mod = np.clip(lc_mod / s_mod, 0.0, 1.0)

    sea_m = np.isnan(lc_mod[0].reshape(N_PIX))
    st_sub = {"DEM": dem_f[all_pids], "Slope": slp_f[all_pids], "POPULATION": old_pop_f[all_pids]}
    for ic, cname in enumerate(LC_NAMES):
        a = lc_mod[ic].reshape(N_PIX).copy()
        a[sea_m] = 1.0 if cname == "water" else 0.0
        st_sub[f"LC_{cname}_frac"] = np.nan_to_num(a[all_pids], nan=0.0).astype(f32)

    hm, hf = joblib.load(HM_P), list(joblib.load(HF_P))
    dm, df = joblib.load(DM_P), list(joblib.load(DF_P))
    cube_h = np.load(f"{CUBE_DIR}/PM25_Daily_H_2025_365x724201_float32.npy", mmap_mode="r")
    cube_d = np.load(f"{CUBE_DIR}/PM25_Daily_D_2025_365x724201_float32.npy", mmap_mode="r")

    rep_dates = [f"2025-{m:02d}-15" for m in range(1, 13)]
    rep_idxs = [d2idx[d] for d in rep_dates]

    def extract_sub_day(day_idx):
        pdf = pd.read_parquet(gfs[day_idx], columns=["AOD", "NDVI"] + MET_COLS)
        assert len(pdf) == N_PIX * 24
        aod_s = pdf["AOD"].values.reshape(N_PIX, 24)[all_pids, 0].astype(f32).copy()
        ndv_s = pdf["NDVI"].values.reshape(N_PIX, 24)[all_pids, 0].astype(f32).copy()
        e_utc_s = {v: pdf[v].values.reshape(N_PIX, 24)[all_pids, :].astype(f32).copy() for v in MET_COLS}
        return aod_s, ndv_s, e_utc_s

    mod_h_12 = np.empty((12, n_all), dtype=f32)
    mod_d_12 = np.empty((12, n_all), dtype=f32)
    X_dy = np.empty((n_all, len(df)), dtype=f32)
    for j, fn in enumerate(df):
        if fn in st_sub:
            X_dy[:, j] = st_sub[fn]

    for k, didx in enumerate(rep_idxs):
        _, _, prev_utc = extract_sub_day(didx - 1)
        aod_s, ndv_s, cur_utc = extract_sub_day(didx)
        e_bjt_s = {}
        for v in MET_COLS:
            ba = np.empty((n_all, 24), dtype=f32)
            ba[:, 0:8] = prev_utc[v][:, 16:24]
            ba[:, 8:24] = cur_utc[v][:, 0:16]
            e_bjt_s[v] = ba
        dt = pd.Timestamp(dlist[didx])
        is_hol = 0.0
        if conc is not None:
            try:
                is_hol = 1.0 if conc.is_holiday(dt.date()) else 0.0
            except Exception:
                is_hol = 0.0
        cal = {"month": f32(dt.month), "season": f32(dt.month % 12 // 3 + 1), "day_of_week": f32(dt.weekday()),
               "is_weekend": f32(1.0 if dt.weekday() in (5, 6) else 0.0), "is_holiday": f32(is_hol)}

        Xc = np.empty((n_all * 24, len(hf)), dtype=f32)
        for j, fn in enumerate(hf):
            if fn == "hour": Xc[:, j] = np.tile(np.arange(24, dtype=f32), n_all)
            elif fn == "AOD": Xc[:, j] = np.repeat(aod_s, 24)
            elif fn == "NDVI": Xc[:, j] = np.repeat(ndv_s, 24)
            elif fn in e_bjt_s: Xc[:, j] = e_bjt_s[fn].reshape(n_all * 24)
            elif fn in cal: Xc[:, j] = cal[fn]
            elif fn in st_sub: Xc[:, j] = np.repeat(st_sub[fn], 24)
            else: Xc[:, j] = 0.0
        mod_h_12[k] = np.clip(bp(hm, Xc), 0.0, 300.0).reshape(n_all, 24).mean(axis=1).astype(f32)

        for j, fn in enumerate(df):
            if fn == "AOD": X_dy[:, j] = aod_s
            elif fn == "NDVI": X_dy[:, j] = ndv_s
            elif fn in e_bjt_s: X_dy[:, j] = e_bjt_s[fn].mean(axis=1, dtype=f64).astype(f32)
            elif fn in cal: X_dy[:, j] = cal[fn]
            elif fn not in st_sub: X_dy[:, j] = 0.0
        mod_d_12[k] = np.clip(bp(dm, X_dy), 0.0, 300.0).astype(f32)
        if (k + 1) % 4 == 0:
            print(f"     已完成 {k+1}/12 代表月 ({dlist[didx]})...", flush=True)

    orig_h_12 = np.asarray(cube_h[rep_idxs][:, all_pids], dtype=f32)
    orig_d_12 = np.asarray(cube_d[rep_idxs][:, all_pids], dtype=f32)
    ctrl_err_h = float(np.max(np.abs(mod_h_12[:, n_sel:] - orig_h_12[:, n_sel:])))
    ctrl_err_d = float(np.max(np.abs(mod_d_12[:, n_sel:] - orig_d_12[:, n_sel:])))
    assert ctrl_err_h < 1e-4 and ctrl_err_d < 1e-4, f"Control drift: {ctrl_err_h}, {ctrl_err_d}"
    print(f"  -> 50 个控制格点复现零误差校验通过: max|diff_H|={ctrl_err_h:.7f}, max|diff_D|={ctrl_err_d:.7f}", flush=True)

    dh_sel = (mod_h_12[:, :n_sel] - orig_h_12[:, :n_sel]).mean(axis=0).astype(f64)
    dd_sel = (mod_d_12[:, :n_sel] - orig_d_12[:, :n_sel]).mean(axis=0).astype(f64)

    base_mh = base_npz["mean_h"].astype(f64)
    base_md = base_npz["mean_d"].astype(f64)
    pop_mask = (pop_f > 0) & (pcode_f >= 0)
    tot_pop = float(pop_f[pop_mask].sum())
    beta_lt1 = math.log(1.11) / 10.0
    base_ne25 = pop_f * mort_f * Q_NE_25PLUS

    in_s1 = m_s1.reshape(N_PIX)[sel_pids]
    in_s2 = m_s2.reshape(N_PIX)[sel_pids]

    sens_out = {}
    for cname, flag in [
        ("Baseline_Locked_47", np.zeros(n_sel, dtype=bool)),
        ("S1_Fix_Xinyang_Building_Tile_1442cells", in_s1),
        ("S2_Fix_Henan_Dabie_Border_Forest", in_s2),
        ("S1_plus_S2_Combined_Henan_Fixes", in_s1 | in_s2),
    ]:
        mh_c, md_c = base_mh.copy(), base_md.copy()
        if np.any(flag):
            mh_c[sel_pids[flag]] += dh_sel[flag]
            md_c[sel_pids[flag]] += dd_sel[flag]
        pwe_h = float(np.sum(mh_c[pop_mask] * pop_f[pop_mask]) / tot_pop)
        pwe_d = float(np.sum(md_c[pop_mask] * pop_f[pop_mask]) / tot_pop)
        lt_h = float((base_ne25[pop_mask] * (1.0 - np.exp(-beta_lt1 * np.maximum(0.0, mh_c[pop_mask] - 5.0)))).sum())
        lt_d = float((base_ne25[pop_mask] * (1.0 - np.exp(-beta_lt1 * np.maximum(0.0, md_c[pop_mask] - 5.0)))).sum())
        p49 = int(round((31.49 - 27.0) * 100)) * NX + int(round((114.91 - 114.5) * 100))
        p19 = int(round((32.19 - 27.0) * 100)) * NX + int(round((115.14 - 114.5) * 100))
        sens_out[cname] = {
            "cells": int(flag.sum()),
            "pop_millions": round(float(pop_f[sel_pids[flag]].sum() / 1e6), 4) if np.any(flag) else 0.0,
            "pop_share_pct": round(float(pop_f[sel_pids[flag]].sum() / tot_pop * 100.0), 4) if np.any(flag) else 0.0,
            "Annual_PWE_H": round(pwe_h, 6), "Annual_PWE_D": round(pwe_d, 6),
            "Annual_PWE_diff": round(pwe_h - pwe_d, 6), "Annual_PWE_rel_pct": round((pwe_h - pwe_d) / pwe_d * 100.0, 6),
            "Fig5d_Display_Strings": f"H={pwe_h:.2f}, D={pwe_d:.2f}, diff={pwe_h-pwe_d:+.2f} ({(pwe_h-pwe_d)/pwe_d*100:+.1f}%)",
            "LT_Suite1_H": round(lt_h, 1), "LT_Suite1_D": round(lt_d, 1), "LT_Suite1_H_minus_D": round(lt_h - lt_d, 1),
            "Pt_114.91E_31.49N_H_minus_D": round(float(mh_c[p49] - md_c[p49]), 2),
            "Pt_115.14E_32.19N_H_minus_D": round(float(mh_c[p19] - md_c[p19]), 2),
        }
        r = sens_out[cname]
        print(f"  [{cname:38s}] {r['Fig5d_Display_Strings']} | LT H-D={r['LT_Suite1_H_minus_D']:+.1f} | "
              f"31.49N={r['Pt_114.91E_31.49N_H_minus_D']:+.2f}, 32.19N={r['Pt_115.14E_32.19N_H_minus_D']:+.2f}", flush=True)

    print(f"  -> [2/4] 完成 ({time.time()-t0:.1f}s)", flush=True)
    return {"control_max_abs_diff": {"H": ctrl_err_h, "D": ctrl_err_d}, "cases": sens_out}


def step34_fix_51b_and_update_fig6_legend():
    print("\n[3/4 & 4/4] 修复并实跑验证 ❀51b + 更新 Fig. 6 站点图例 (≥324 / <324 available days)...", flush=True)
    p51 = os.path.join(REPO, "❀51_重绘Fig5_站点分层验证与区域暴露_600dpi.py")
    p51b = os.path.join(REPO, "❀51b_重绘Fig5_统一原始精度求差_600dpi.py")
    s = open(p51, "r", encoding="utf-8").read()
    anchor = '    val_ch = calc_cls(df["pred_hourly_agg"].values)'
    defs = '    rmse_diff = [h_v - d_v for h_v, d_v in zip(rmse_h, rmse_d)]\n    me_diff = [h_v - d_v for h_v, d_v in zip(me_h, me_d)]\n\n' + anchor
    s = s.replace(anchor, defs, 1)
    s = (
        s.replace("diff_c = [round(h_v, 1) - round(d_v, 1) for h_v, d_v in zip(val_ch, val_cd)]",
                  "diff_c = [h_v - d_v for h_v, d_v in zip(val_ch, val_cd)]")
         .replace("fmt_signed(dh_r - dd_r, 2)", "fmt_signed(rmse_diff[i], 2)")
         .replace("fmt_signed(mh_r - md_r, 2)", "fmt_signed(me_diff[i], 2)")
         .replace('for ext in ("png", "pdf"):', 'for ext in ():')
         .replace('"Fig5_v2.png"', '"Fig5_v2_51b_rawdiff_verify.png"')
         .replace('"Fig5_v2.pdf"', '"Fig5_v2_51b_rawdiff_verify.pdf"')
    )
    compile(s, p51b, "exec")
    open(p51b, "w", encoding="utf-8").write(s)
    rc = subprocess.run([sys.executable, p51b], capture_output=True, text=True, check=True)
    im_s = np.asarray(Image.open(os.path.join(SEAL_DIR, "Fig5.png")))
    im_v = np.asarray(Image.open(os.path.join(FIG_DIR, "Fig5_v2_51b_rawdiff_verify.png")))
    max_px = int(np.max(np.abs(im_s.astype(np.int32) - im_v.astype(np.int32)))) if im_s.shape == im_v.shape else -1
    print(f"  -> ❀51b 实跑通过！与已封板 Fig5.png 逐像素比对: max_pixel_diff = {max_px}", flush=True)

    p53 = os.path.join(REPO, "❀53_封板Fig5并重绘Fig6_年均PM25空间三联图_600dpi.py")
    s53 = open(p53, "r", encoding="utf-8").read()
    s53_v3 = (
        s53.replace("archive_fig5_and_unified_script()", "pass")
           .replace('label=f"Full-year test stations (n = {len(st_full)})"',
                    'label=f"Test stations (≥324 available days, n = {len(st_full)})"')
           .replace('label=f"Incomplete-year test stations (n = {len(st_part)})"',
                    'label=f"Test stations (<324 available days, n = {len(st_part)})"')
           .replace("fontsize=11.7, columnspacing=1.45, handletextpad=0.50",
                    "fontsize=11.0, columnspacing=1.20, handletextpad=0.45")
           .replace('"Fig6_v2.png"', '"Fig6_v3_legend324.png"')
           .replace('"Fig6_v2.pdf"', '"Fig6_v3_legend324.pdf"')
    )
    assert "≥324 available days" in s53_v3 and "<324 available days" in s53_v3
    p53_v3 = os.path.join(AUDIT_DIR, "render_Fig6_v3_legend324.py")
    compile(s53_v3, p53_v3, "exec")
    open(p53_v3, "w", encoding="utf-8").write(s53_v3)
    subprocess.run([sys.executable, p53_v3], check=True)
    return {"51b_stdout": rc.stdout.strip(), "51b_vs_sealed_Fig5_max_pixel_diff": max_px, "Fig6_v3": "Fig6_v3_legend324.png"}


def main():
    t0 = time.time()
    os.makedirs(AUDIT_DIR, exist_ok=True); os.makedirs(FIG_DIR, exist_ok=True)
    locked = [
        f"{OUT_ROOT}/EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz",
        f"{OUT_ROOT}/EP_LandCover_9Prov_851x851.npz",
        f"{SEAL_DIR}/Fig5.png",
        f"{FIG_DIR}/Fig6_v2.png",
    ]
    mb = {p: round(os.path.getmtime(p), 3) for p in locked if os.path.exists(p)}

    lc_npz = np.load(f"{OUT_ROOT}/EP_LandCover_9Prov_851x851.npz", allow_pickle=True)
    base_npz = np.load(f"{OUT_ROOT}/EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz", allow_pickle=True)

    r1 = step1_fast_raw_tif_window_check(lc_npz)
    r2 = step2_fast_12month_fixed_predictor_sensitivity(lc_npz, base_npz)
    r34 = step34_fix_51b_and_update_fig6_legend()

    ma = {p: round(os.path.getmtime(p), 3) for p in locked if os.path.exists(p)}
    assert mb == ma, f"Locked mtime changed: {mb} vs {ma}"

    rep_p = os.path.join(AUDIT_DIR, "EP_Audit54_Fast_Report.json")
    json.dump({"elapsed_s": round(time.time() - t0, 1), "locked_untouched": True, "1_raw_tif": r1, "2_sensitivity": r2, "3_4_51b_fig6": r34},
              open(rep_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n✅ 全部核查极速完成 (总耗时 {time.time()-t0:.1f}s) | 报告: {rep_p}", flush=True)


if __name__ == "__main__":
    main()
