# -*- coding: utf-8 -*-
import gc, glob, json, os, time, warnings
import joblib, numpy as np, pandas as pd, rasterio, xarray as xr
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window, from_bounds
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

try:
    import h5py
except ImportError:
    h5py = None

try:
    import chinese_calendar as conc
except ImportError:
    conc = None

warnings.filterwarnings("ignore")

BASE_DIR = "/home/wangzonghan/bisheshuju"
DATA_FILE = f"{BASE_DIR}/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet"
HOURLY_MODEL_PATH = f"{BASE_DIR}/Results/Models_随机森林/best_rf_model_terrain.pkl"
HOURLY_FEAT_PATH = f"{BASE_DIR}/Results/Models_随机森林/best_features_list_terrain.pkl"
DAILY_MODEL_PATH = f"{BASE_DIR}/Results/Models_对照组_日均RF/best_rf_daily_model.pkl"
DAILY_FEAT_PATH = f"{BASE_DIR}/Results/Models_对照组_日均RF/best_features_list_daily.pkl"
DAILY_PRED_CSV = f"{BASE_DIR}/Results/Models_对照组_日均RF/Daily_Model_Test_Results_14808.csv"
AOD_RAW_H5_DIR = "/data/Satellite/AOD_YRD"
TARGET_GRID_NC = f"{BASE_DIR}/GEBCO/GEBCO_2025_YRD_1km_with_slope.nc"
POP_RAW_TIF = "/home/wangzonghan/Population_Raw/chn_pop_2025_CN_1km_R2025A_UA_v1.tif"
POP_1KM_NC = f"{BASE_DIR}/Population/YRD_Population_1km_2025.nc"
LC_NC_PATH = f"{BASE_DIR}/LandCover/YRD_LandCover_Fractions_1km_Final.nc"
INFERENCE_DIR = "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/Inference_Features"

OUTPUT_DIR = f"{BASE_DIR}/Results/EP_Supplementary_Stats"
GRID_CACHE_NPZ = os.path.join(OUTPUT_DIR, "EP_Grid_365d_Pixel_Summary_Cache.npz")
OUT_JSON = os.path.join(OUTPUT_DIR, "EP_Stage1_Supplemental_Stats_1to4.json")
OUT_MD = os.path.join(OUTPUT_DIR, "EP_Stage1_Report_for_Advisor.md")
OUT_TABLE_S4_CSV = os.path.join(OUTPUT_DIR, "EP_TableS4_44Stations_Lag01_Validation.csv")


def safe_open_nc(path, fallback_paths=None):
    candidates = [path] + (fallback_paths or [])
    target = next((p for p in candidates if p and os.path.exists(p)), None)
    if target is None:
        raise FileNotFoundError(f"未找到 NetCDF 文件: {candidates}")
    last_err = None
    for eng in [None, "netcdf4", "h5netcdf", "scipy"]:
        try:
            return xr.open_dataset(target) if eng is None else xr.open_dataset(target, engine=eng)
        except Exception as e:
            last_err = e
    raise last_err


def align_pop_nearest_42py(lons, lats):
    dsp = safe_open_nc(POP_1KM_NC)
    pvar = [v for v in dsp.data_vars if v not in ["spatial_ref", "crs"]][0]
    da_pop = dsp[pvar]
    if "longitude" in da_pop.dims:
        da_pop = da_pop.rename({"longitude": "lon", "latitude": "lat"})
    lat_idx = xr.DataArray(np.asarray(lats, dtype=np.float64), dims="points")
    lon_idx = xr.DataArray(np.asarray(lons, dtype=np.float64), dims="points")
    pop_vals = da_pop.sel(lat=lat_idx, lon=lon_idx, method="nearest", tolerance=0.015).values
    dsp.close()
    pop_a = np.maximum(np.nan_to_num(pop_vals, nan=0.0), 0.0)
    print(f"  -> 对齐后全网格总人口: {float(np.sum(pop_a)) / 1e6:.6f} million (有效人口格点数: {int(np.sum(pop_a > 0)):,})", flush=True)
    return pop_a


def fast_nearest_idx(array, values):
    array = np.asarray(array, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    is_desc = array[0] > array[-1]
    if is_desc:
        array = array[::-1]
    idx = np.clip(np.searchsorted(array, values, side="left"), 1, len(array) - 1)
    idx -= (values - array[idx - 1]) < (array[idx] - values)
    return (len(array) - 1 - idx) if is_desc else idx


def batch_predict(model, X, batch_size=250000):
    preds = []
    for i in range(0, X.shape[0], batch_size):
        bp = model.predict(X[i : i + batch_size])
        if hasattr(bp, "get"):
            bp = bp.get()
        elif hasattr(bp, "to_numpy"):
            bp = bp.to_numpy()
        preds.append(np.asarray(bp, dtype=np.float64))
    return np.concatenate(preds)


def _build_tile_footprint(sample_fp, t_bounds, t_shape, flip_lat, st_lat_i, st_lon_i):
    th, tw = t_shape
    t_trans = rasterio.transform.from_bounds(*t_bounds, tw, th)
    with rasterio.open(sample_fp) as sb:
        ap = next(s for s in sb.subdatasets if s.endswith("Optical_Depth_055"))
    with rasterio.open(ap) as sa:
        sh, sw = sa.height, sa.width
        src_crs, src_trans = sa.crs, sa.transform
        nd = float(sa.nodata) if sa.nodata is not None else -28672.0

    h5_paths = {}
    if h5py is not None:
        try:
            with h5py.File(sample_fp, "r") as hf:
                def _visitor(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        if name.endswith("Optical_Depth_055"):
                            h5_paths["aod"] = name
                        elif name.endswith("AOD_QA"):
                            h5_paths["qa"] = name
                hf.visititems(_visitor)
        except Exception:
            h5_paths = {}

    flat_ids = np.arange(sh * sw, dtype=np.float64).reshape(sh, sw)
    st_to_rc = [[] for _ in range(len(st_lat_i))]
    for mr in range(8):
        for mc in range(8):
            probe = np.full((sh, sw), np.nan, dtype=np.float64)
            probe[mr::8, mc::8] = flat_ids[mr::8, mc::8]
            tmp = np.full((th, tw), np.nan, dtype=np.float64)
            reproject(
                source=probe, destination=tmp, src_transform=src_trans, src_crs=src_crs,
                dst_transform=t_trans, dst_crs="EPSG:4326", resampling=Resampling.average,
                src_nodata=np.nan, dst_nodata=np.nan,
            )
            if flip_lat:
                tmp = tmp[::-1, :]
            vals = tmp[st_lat_i, st_lon_i]
            for k in np.where(np.isfinite(vals))[0]:
                idx_int = int(round(vals[k]))
                r, c = divmod(idx_int, sw)
                if 0 <= r < sh and 0 <= c < sw and (r % 8 == mr) and (c % 8 == mc):
                    st_to_rc[k].append((r, c))

    uniq_rc = sorted({rc for lst in st_to_rc for rc in lst})
    if not uniq_rc:
        return {"empty": True}

    rc_to_pos = {rc: i for i, rc in enumerate(uniq_rc)}
    pix_r = np.array([rc[0] for rc in uniq_rc], dtype=np.int64)
    pix_c = np.array([rc[1] for rc in uniq_rc], dtype=np.int64)
    r0, r1 = int(pix_r.min()), int(pix_r.max())
    c0, c1 = int(pix_c.min()), int(pix_c.max())
    st_mappings = [(k, np.array([rc_to_pos[rc] for rc in lst], dtype=np.int64)) for k, lst in enumerate(st_to_rc) if lst]
    return {
        "empty": False,
        "aod_path": h5_paths.get("aod"),
        "qa_path": h5_paths.get("qa"),
        "nodata": nd,
        "r0": r0, "r1": r1, "c0": c0, "c1": c1,
        "rel_r": pix_r - r0,
        "rel_c": pix_c - c0,
        "st_mappings": st_mappings,
        "n_stations": len(st_mappings),
        "n_pixels": len(uniq_rc),
    }


def _read_tile_window_points(fp, finfo, use_h5py=True):
    r0, r1, c0, c1 = finfo["r0"], finfo["r1"], finfo["c0"], finfo["c1"]
    if use_h5py and h5py is not None and finfo["aod_path"] and finfo["qa_path"]:
        with h5py.File(fp, "r") as hf:
            aa_box = hf[finfo["aod_path"]][..., r0 : r1 + 1, c0 : c1 + 1]
            qa_box = hf[finfo["qa_path"]][..., r0 : r1 + 1, c0 : c1 + 1]
    else:
        win = Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1)
        with rasterio.open(fp) as sb:
            ap = next(s for s in sb.subdatasets if s.endswith("Optical_Depth_055"))
            qp = next(s for s in sb.subdatasets if s.endswith("AOD_QA"))
        with rasterio.open(ap) as sa, rasterio.open(qp) as sq:
            aa_box = sa.read(window=win)
            qa_box = sq.read(window=win)
    if aa_box.ndim == 2:
        aa_box = aa_box[None, :, :]
        qa_box = qa_box[None, :, :]
    aa_pts = aa_box[:, finfo["rel_r"], finfo["rel_c"]]
    qa_pts = qa_box[:, finfo["rel_r"], finfo["rel_c"]]
    return (((qa_pts & 0b111) == 1) & (((qa_pts >> 5) & 0b111) == 0) & (aa_pts != finfo["nodata"])).any(axis=0)


def _full_reproject_one_day_ref(fpaths, t_bounds, t_shape, flip_lat, st_lat_i, st_lon_i):
    th, tw = t_shape
    t_trans = rasterio.transform.from_bounds(*t_bounds, tw, th)
    dest = np.full((th, tw), np.nan, dtype=np.float32)
    for fp in fpaths:
        with rasterio.open(fp) as sb:
            ap = next(s for s in sb.subdatasets if s.endswith("Optical_Depth_055"))
            qp = next(s for s in sb.subdatasets if s.endswith("AOD_QA"))
        with rasterio.open(ap) as sa, rasterio.open(qp) as sq:
            aa, qa = sa.read().astype(np.float32), sq.read()
            nd = sa.nodata if sa.nodata else -28672.0
            bands = [
                np.where(((qa[b] & 0b111) == 1) & (((qa[b] >> 5) & 0b111) == 0) & (aa[b] != nd), aa[b] * 0.001, np.nan)
                for b in range(aa.shape[0])
            ]
            tile_2d = np.nanmean(np.array(bands), axis=0)
            if not sa.crs:
                continue
            tmp = np.full(t_shape, np.nan, dtype=np.float32)
            reproject(
                source=tile_2d, destination=tmp, src_transform=sa.transform, src_crs=sa.crs,
                dst_transform=t_trans, dst_crs="EPSG:4326", resampling=Resampling.average,
                src_nodata=np.nan, dst_nodata=np.nan,
            )
            dest = np.fmax(dest, tmp)
    if flip_lat:
        dest = dest[::-1, :]
    return np.isfinite(dest[st_lat_i, st_lon_i])


def compute_slot_1(df_hourly, df_dir):
    t0 = time.time()
    gebco_fallbacks = sorted(glob.glob(f"{BASE_DIR}/GEBCO/*.nc")) + [POP_1KM_NC]
    ds = safe_open_nc(TARGET_GRID_NC, fallback_paths=gebco_fallbacks)
    lon_name = "lon" if "lon" in ds.coords else "longitude"
    lat_name = "lat" if "lat" in ds.coords else "latitude"
    tlon, tlat = ds[lon_name].values, ds[lat_name].values
    ds.close()

    t_shape = (len(tlat), len(tlon))
    t_bounds = (float(np.min(tlon)), float(np.min(tlat)), float(np.max(tlon)), float(np.max(tlat)))
    flip_lat = bool(tlat[0] < tlat[-1])

    s298 = df_hourly[["site_code", "lon", "lat"]].drop_duplicates().sort_values("site_code").reset_index(drop=True)
    slat_i, slon_i = fast_nearest_idx(tlat, s298["lat"].values), fast_nearest_idx(tlon, s298["lon"].values)
    s2pos = {s: i for i, s in enumerate(s298["site_code"].values)}

    d_groups = {}
    tile_samples = {}
    for f in sorted(glob.glob(os.path.join(AOD_RAW_H5_DIR, "*.h5"))):
        parts = os.path.basename(f).split(".")
        ds_tok, tile_tok = parts[1], parts[2]
        if ds_tok.startswith("A2025"):
            d_groups.setdefault(ds_tok, []).append((tile_tok, f))
            tile_samples.setdefault(tile_tok, f)

    tile_footprints = {
        t_tok: _build_tile_footprint(s_fp, t_bounds, t_shape, flip_lat, slat_i, slon_i)
        for t_tok, s_fp in sorted(tile_samples.items())
    }

    d_list = pd.date_range("2025-01-01", "2025-12-31", freq="D").strftime("%Y-%m-%d").tolist()
    d2row = {d: i for i, d in enumerate(d_list)}
    valid_mat = np.zeros((len(d_list), len(s298)), dtype=bool)

    sorted_days = sorted(d_groups.items())
    checked_ref = False
    use_h5 = h5py is not None
    for idx_d, (date_str, tf_list) in enumerate(sorted_days):
        r_date = (pd.Timestamp(year=int(date_str[1:5]), month=1, day=1) + pd.Timedelta(days=int(date_str[5:8]) - 1)).strftime("%Y-%m-%d")
        if r_date not in d2row:
            continue
        day_valid = np.zeros(len(s298), dtype=bool)
        for t_tok, fp in tf_list:
            finfo = tile_footprints.get(t_tok)
            if not finfo or finfo["empty"]:
                continue
            try:
                v_pts = _read_tile_window_points(fp, finfo, use_h5py=use_h5)
                for st_k, pos_arr in finfo["st_mappings"]:
                    if v_pts[pos_arr].any():
                        day_valid[st_k] = True
            except Exception:
                try:
                    v_pts = _read_tile_window_points(fp, finfo, use_h5py=False)
                    use_h5 = False
                    for st_k, pos_arr in finfo["st_mappings"]:
                        if v_pts[pos_arr].any():
                            day_valid[st_k] = True
                except Exception:
                    pass

        if (not checked_ref) and day_valid.any():
            ref_vec = _full_reproject_one_day_ref([x[1] for x in tf_list], t_bounds, t_shape, flip_lat, slat_i, slon_i)
            if int(np.sum(ref_vec != day_valid)) > 0 and use_h5:
                use_h5 = False
                day_valid = ref_vec
            checked_ref = True

        valid_mat[d2row[r_date], :] = day_valid
        if (idx_d + 1) % 60 == 0 or (idx_d + 1) == len(sorted_days):
            print(f"  -> [待填#1] 原始 H5 扫描进度: {idx_d + 1}/{len(sorted_days)} 天 ({time.time() - t0:.1f}s)", flush=True)

    dh = df_hourly[["date", "hour", "site_code"]].copy()
    dh["dstr"] = pd.to_datetime(dh["date"]).dt.strftime("%Y-%m-%d")
    ri, ci = dh["dstr"].map(d2row).values, dh["site_code"].map(s2pos).values
    ih_cal = int(np.sum(~valid_mat[ri, ci]))

    sh_d = (pd.to_datetime(dh["date"]) + pd.to_timedelta((dh["hour"] >= 13).astype(int), unit="D")).clip(upper=pd.Timestamp("2025-12-31"))
    ih_20py = int(np.sum(~valid_mat[sh_d.dt.strftime("%Y-%m-%d").map(d2row).values, ci]))

    ds_all = dh[["dstr", "site_code"]].drop_duplicates()
    isd_all = int(np.sum(~valid_mat[ds_all["dstr"].map(d2row).values, ds_all["site_code"].map(s2pos).values]))

    dt = df_dir[["date", "site_code"]].copy()
    dt["dstr"] = pd.to_datetime(dt["date"]).dt.strftime("%Y-%m-%d")
    isd_test = int(np.sum(~valid_mat[dt["dstr"].map(d2row).values, dt["site_code"].map(s2pos).values]))

    pop_chk = {}
    try:
        if os.path.exists(POP_RAW_TIF) and os.path.exists(POP_1KM_NC):
            with rasterio.open(POP_RAW_TIF) as src:
                rc = src.read(1, window=from_bounds(114.5, 27.0, 123.0, 35.5, src.transform)).astype(np.float64)
                nd = src.nodata if src.nodata is not None else -9999.0
                rc[(rc == nd) | (rc < 0)] = np.nan
                rx, ry = abs(src.transform.a), abs(src.transform.e)
            dsp = safe_open_nc(POP_1KM_NC)
            pv = [v for v in dsp.data_vars if v not in ["spatial_ref", "crs"]][0]
            nc_s = float(np.nansum(np.maximum(dsp[pv].values.astype(np.float64), 0.0)))
            dsp.close()
            pop_chk = {
                "raw_tif_crs": str(src.crs),
                "raw_tif_res_deg": [float(rx), float(ry)],
                "raw_tif_bbox_sum_millions": float(np.nansum(rc)) / 1e6,
                "reprojected_1km_nc_sum_millions": nc_s / 1e6,
                "cell_deg2_ratio_001_vs_raw": float((0.01 * 0.01) / (rx * ry)),
            }
    except Exception as e:
        pop_chk = {"error": str(e)}

    return {
        "slot_1a_hourly_calendar_date": {"interp_hours": ih_cal, "total_hours": len(dh), "pct": ih_cal / len(dh) * 100.0},
        "slot_1a_hourly_20py_nearest_check": {"interp_hours": ih_20py, "total_hours": len(dh), "pct": ih_20py / len(dh) * 100.0},
        "slot_1a_298stations_days": {"interp_days": isd_all, "total_days": len(ds_all), "pct": isd_all / len(ds_all) * 100.0},
        "slot_1b_44test_station_days": {"interp_days": isd_test, "total_days": len(dt), "pct": isd_test / len(dt) * 100.0},
        "worldpop_check": pop_chk,
    }


def compute_slot_2(daily_agg):
    df = daily_agg.copy()
    df["date"] = pd.to_datetime(df["date"])
    ts = df.groupby("date").agg(
        n=("site_code", "count"), obs=("obs_daily", "mean"),
        h=("pred_hourly_agg", "mean"), d=("pred_direct_daily", "mean"),
    ).reset_index().sort_values("date")
    hts = ts[ts["obs"] >= 75.0]
    df_k = df[df["date"].isin(set(hts["date"]))]
    rk_h = float(np.sqrt(np.mean((df_k["pred_hourly_agg"] - df_k["obs_daily"]) ** 2)))
    rk_d = float(np.sqrt(np.mean((df_k["pred_direct_daily"] - df_k["obs_daily"]) ** 2)))
    mk_h = float(np.mean(df_k["pred_hourly_agg"] - df_k["obs_daily"]))
    mk_d = float(np.mean(df_k["pred_direct_daily"] - df_k["obs_daily"]))
    ep2 = df[(df["date"] >= "2025-12-16") & (df["date"] <= "2025-12-23")]
    re_h = float(np.sqrt(np.mean((ep2["pred_hourly_agg"] - ep2["obs_daily"]) ** 2)))
    re_d = float(np.sqrt(np.mean((ep2["pred_direct_daily"] - ep2["obs_daily"]) ** 2)))
    d17 = ts[ts["date"] == "2025-12-17"].iloc[0]
    return {
        "slot_2a_K_days": int(len(hts)),
        "slot_2a_dates": [r["date"].strftime("%Y-%m-%d") for _, r in hts.iterrows()],
        "slot_2a_n_station_days": int(len(df_k)),
        "slot_2b_RMSE_D_to_H": [rk_d, rk_h, (rk_h - rk_d) / rk_d * 100.0],
        "slot_2c_ME_D_to_H": [mk_d, mk_h],
        "slot_2d_Ep2_8d_RMSE_D_to_H": [re_d, re_h, (re_h - re_d) / re_d * 100.0],
        "slot_2e_Dec17_D_H_Obs": [float(d17["d"]), float(d17["h"]), float(d17["obs"])],
    }


def _grid_stats(mh, md, eh, ed, pp, m):
    ps = float(np.sum(pp[m]))
    uh, ud = float(np.mean(mh[m])), float(np.mean(md[m]))
    ueh, ued = float(np.mean(eh[m])), float(np.mean(ed[m]))
    ph = float(np.sum(pp[m] * mh[m]) / ps) if ps > 0 else np.nan
    pd_ = float(np.sum(pp[m] * md[m]) / ps) if ps > 0 else np.nan
    peh = float(np.sum(pp[m] * eh[m]) / ps) if ps > 0 else np.nan
    ped = float(np.sum(pp[m] * ed[m]) / ps) if ps > 0 else np.nan
    return {
        "n_cells": int(np.sum(m)),
        "pop_M": ps / 1e6,
        "mean_pop_per_cell": float(np.mean(pp[m])),
        "unw_conc_H_D_diff_pct": [uh, ud, uh - ud, (uh - ud) / max(ud, 1e-9) * 100.0],
        "PWE_H_D_diff_pct": [ph, pd_, ph - pd_, (ph - pd_) / max(pd_, 1e-9) * 100.0 if ps > 0 else np.nan],
        "unw_exc_H_D_diff_pct": [ueh, ued, ueh - ued, (ueh - ued) / max(ued, 1e-9) * 100.0],
        "pop_exc_H_D_diff_pct": [peh, ped, peh - ped, (peh - ped) / max(ped, 1e-9) * 100.0 if ps > 0 else np.nan],
    }


def compute_slot_3(s298_df, t44_df):
    print("\n[3/4] 正在核验 [待填#3] 365 天 1-km 网格站点所在格点 vs 非站点人口格点差值...", flush=True)
    t0 = time.time()
    try:
        import cudf
        has_cudf = True
    except ImportError:
        has_cudf = False

    if os.path.exists(GRID_CACHE_NPZ):
        print(f"  -> 读取已缓存的逐格点汇总 {GRID_CACHE_NPZ}...", flush=True)
        z = np.load(GRID_CACHE_NPZ)
        lons, lats, pop_a, mh, md, eh, ed = z["lon"], z["lat"], z["pop"], z["mean_h"], z["mean_d"], z["exc_h"], z["exc_d"]
        if float(np.sum(pop_a)) < 2.0e8:
            print("  -> 检测到旧缓存中 float32/float64 坐标合并导致人口未全量对齐，正在按 ❀42 号脚本最近邻规则秒级修复...", flush=True)
            pop_a = align_pop_nearest_42py(lons, lats)
            np.savez_compressed(GRID_CACHE_NPZ, lon=lons, lat=lats, pop=pop_a, mean_h=mh, mean_d=md, exc_h=eh, exc_d=ed)
    else:
        hr_m, hr_f = joblib.load(HOURLY_MODEL_PATH), list(joblib.load(HOURLY_FEAT_PATH))
        dy_m, dy_f = joblib.load(DAILY_MODEL_PATH), list(joblib.load(DAILY_FEAT_PATH))

        gfiles = sorted(glob.glob(f"{INFERENCE_DIR}/YRD_Grid_Hourly_Features_Terrain_2025*.parquet"))
        pcols = pd.read_parquet(gfiles[0]).columns.tolist()
        miss_c = [c for c in dy_f if c not in pcols]
        pres_c = [c for c in dy_f if c in pcols]

        lc_patch = None
        if miss_c and os.path.exists(LC_NC_PATH):
            dsl = safe_open_nc(LC_NC_PATH)
            ldf = dsl.to_dataframe().reset_index().rename(columns={"longitude": "lon", "latitude": "lat"})
            dsl.close()
            raw_c = [c for c in ldf.columns if c not in ["lon", "lat", "time", "date", "spatial_ref", "x", "y"]]
            ldf = ldf.rename(columns={c: f"LC_{c}" for c in raw_c})
            kc = [c for c in miss_c if c in ldf.columns]
            if kc:
                lc_patch = ldf[["lon", "lat"] + kc].copy()
                lc_patch["lon"], lc_patch["lat"] = lc_patch["lon"].round(3), lc_patch["lat"].round(3)
                for c in kc:
                    lc_patch[c] = lc_patch[c].fillna(0.0).astype("float32")
                lc_patch = lc_patch.drop_duplicates(subset=["lat", "lon"]).reset_index(drop=True)

        gcoords = pop_a = sh = sd = eh = ed = None
        miss_arr = {}
        for i, fp in enumerate(gfiles):
            gdf = pd.read_parquet(fp)
            gdf["lon"], gdf["lat"] = gdf["lon"].round(3), gdf["lat"].round(3)
            for fc in hr_f:
                if fc not in gdf.columns:
                    gdf[fc] = 0.0
            gdf["pred_h"] = np.clip(batch_predict(hr_m, gdf[hr_f].astype("float32").values), 0.0, 300.0)
            ac = ["pred_h"] + [c for c in pres_c if c != "pred_h"]
            if has_cudf:
                cg = cudf.from_pandas(gdf[["lat", "lon"] + ac])
                dm = cg.groupby(["lat", "lon"], sort=True)[ac].mean().reset_index().to_pandas()
                del cg
            else:
                dm = gdf.groupby(["lat", "lon"], sort=True)[ac].mean().reset_index()

            if gcoords is None:
                gcoords = dm[["lon", "lat"]].copy()
                pop_a = align_pop_nearest_42py(gcoords["lon"].values, gcoords["lat"].values)
                if lc_patch is not None:
                    mlc = pd.merge(gcoords, lc_patch, on=["lon", "lat"], how="left")
                    for mc in miss_c:
                        miss_arr[mc] = np.nan_to_num(mlc[mc].values, nan=0.0).astype("float32") if mc in mlc.columns else np.zeros(len(gcoords), dtype="float32")
                else:
                    for mc in miss_c:
                        miss_arr[mc] = np.zeros(len(gcoords), dtype="float32")
                sh, sd = np.zeros(len(gcoords), dtype=np.float64), np.zeros(len(gcoords), dtype=np.float64)
                eh, ed = np.zeros(len(gcoords), dtype=np.int32), np.zeros(len(gcoords), dtype=np.int32)

            for mc in miss_c:
                dm[mc] = miss_arr[mc]
            vd = np.clip(batch_predict(dy_m, dm[dy_f].astype("float32").values), 0.0, 300.0)
            vh = dm["pred_h"].values
            sh += vh
            sd += vd
            eh += (vh >= 75.0).astype(np.int32)
            ed += (vd >= 75.0).astype(np.int32)
            if (i + 1) % 20 == 0 or (i + 1) == len(gfiles):
                print(f"  -> [待填#3] 网格推理进度: {i + 1}/{len(gfiles)} 天 ({time.time() - t0:.1f}s)", flush=True)
            del gdf, dm
            gc.collect()

        del hr_m, dy_m
        gc.collect()
        lons, lats = gcoords["lon"].values, gcoords["lat"].values
        mh, md, eh, ed = sh / len(gfiles), sd / len(gfiles), eh.astype(np.float64), ed.astype(np.float64)
        np.savez_compressed(GRID_CACHE_NPZ, lon=lons, lat=lats, pop=pop_a, mean_h=mh, mean_d=md, exc_h=eh, exc_d=ed)

    assert float(np.sum(pop_a)) > 2.30e8, f"人口总量异常: {np.sum(pop_a)}"
    tree = cKDTree(np.column_stack([lons, lats]))
    _, i44 = tree.query(t44_df[["lon", "lat"]].values, k=1)
    _, i298 = tree.query(s298_df[["lon", "lat"]].values, k=1)
    m44 = np.zeros(len(lons), dtype=bool)
    m44[np.unique(i44)] = True
    m298 = np.zeros(len(lons), dtype=bool)
    m298[np.unique(i298)] = True
    mpop = pop_a > 0
    mnon298 = mpop & (~m298)
    mnon44 = mpop & (~m44)
    p80 = float(np.percentile(pop_a[mnon298], 80.0))
    print(f"  ✅ [待填#3] 完成 ({time.time() - t0:.1f}s)", flush=True)
    return {
        "full_populated_grid_check": _grid_stats(mh, md, eh, ed, pop_a, mpop),
        "slot_3a_44_test_station_cells": _grid_stats(mh, md, eh, ed, pop_a, m44),
        "slot_3a_298_all_station_cells": _grid_stats(mh, md, eh, ed, pop_a, m298),
        "slot_3b_non298_populated_cells": _grid_stats(mh, md, eh, ed, pop_a, mnon298),
        "slot_3b_non44_populated_cells": _grid_stats(mh, md, eh, ed, pop_a, mnon44),
        "slot_3b_non298_top20_high_pop": {"p80_thresh": p80, **_grid_stats(mh, md, eh, ed, pop_a, mnon298 & (pop_a >= p80))},
        "slot_3b_non298_bot80_low_pop": {"p80_thresh": p80, **_grid_stats(mh, md, eh, ed, pop_a, mnon298 & (pop_a < p80))},
    }


def compute_slot_4(daily_agg):
    df = daily_agg.copy()
    df["date"] = pd.to_datetime(df["date"])
    st_order = df.sort_values(["date", "site_code"])["site_code"].unique()
    dfs = df.sort_values(["site_code", "date"]).reset_index(drop=True)
    dfs["consec"] = (dfs["date"] - dfs.groupby("site_code")["date"].shift(1)) == pd.Timedelta(days=1)
    for col in ["obs_daily", "pred_hourly_agg", "pred_direct_daily"]:
        dfs[f"{col}_l01"] = np.where(dfs["consec"], 0.5 * (dfs[col] + dfs.groupby("site_code")[col].shift(1)), dfs[col])
    dfs["reg"] = pd.cut(dfs["obs_daily"], bins=[-np.inf, 35.0, 75.0, np.inf], labels=["Clean (<35)", "Moderate (35-75)", "High (>=75)"], right=False)
    for c0 in [0, 15, 75]:
        dfs[f"eo_{c0}"] = np.maximum(dfs["obs_daily_l01"] - c0, 0.0)
        dfs[f"eh_{c0}"] = np.maximum(dfs["pred_hourly_agg_l01"] - c0, 0.0)
        dfs[f"ed_{c0}"] = np.maximum(dfs["pred_direct_daily_l01"] - c0, 0.0)

    sg = {s: dfs[dfs["site_code"] == s] for s in st_order}
    rng = np.random.default_rng(42)
    b_rows = []
    for _ in range(1000):
        sp = rng.choice(st_order, size=len(st_order), replace=True)
        rec = {}
        for c0 in [0, 15, 75]:
            so_b = sum(sg[s][f"eo_{c0}"].sum() for s in sp)
            sh_b = sum(sg[s][f"eh_{c0}"].sum() for s in sp)
            sd_b = sum(sg[s][f"ed_{c0}"].sum() for s in sp)
            rec[f"d_{c0}"] = sh_b - sd_b
            rec[f"rh_{c0}"] = (sh_b - so_b) / max(so_b, 1e-9) * 100.0
            rec[f"rd_{c0}"] = (sd_b - so_b) / max(so_b, 1e-9) * 100.0
        b_rows.append(rec)
    bdf = pd.DataFrame(b_rows)

    out, t_rows = {}, []
    for c0 in [0, 15, 75]:
        so, sh, sd = float(dfs[f"eo_{c0}"].sum()), float(dfs[f"eh_{c0}"].sum()), float(dfs[f"ed_{c0}"].sum())
        hd = sh - sd
        ci = [float(x) for x in np.percentile(bdf[f"d_{c0}"], [2.5, 97.5])]
        ci_rh = [float(x) for x in np.percentile(bdf[f"rh_{c0}"], [2.5, 97.5])]
        ci_rd = [float(x) for x in np.percentile(bdf[f"rd_{c0}"], [2.5, 97.5])]
        regs = {}
        for r in ["Clean (<35)", "Moderate (35-75)", "High (>=75)"]:
            sub = dfs[dfs["reg"] == r]
            rso, rsh, rsd = float(sub[f"eo_{c0}"].sum()), float(sub[f"eh_{c0}"].sum()), float(sub[f"ed_{c0}"].sum())
            regs[r] = {"n": int(len(sub)), "Obs": rso, "H": rsh, "D": rsd, "H_D": rsh - rsd, "share_pct": (rsh - rsd) / hd * 100.0}
        if c0 == 75:
            sub75 = dfs[dfs["obs_daily"] < 75.0]
            rso, rsh, rsd = float(sub75["eo_75"].sum()), float(sub75["eh_75"].sum()), float(sub75["ed_75"].sum())
            regs["Clean_Mod (<75)"] = {"n": int(len(sub75)), "Obs": rso, "H": rsh, "D": rsd, "H_D": rsh - rsd, "share_pct": (rsh - rsd) / hd * 100.0}
        out[f"C0_{c0}"] = {
            "Obs": so, "H": sh, "D": sd,
            "H_vs_Obs_pct": (sh - so) / so * 100.0, "H_vs_Obs_CI95": ci_rh,
            "D_vs_Obs_pct": (sd - so) / so * 100.0, "D_vs_Obs_CI95": ci_rd,
            "H_D": hd, "H_D_CI95": ci, "regimes": regs,
        }
        if c0 in (15, 75):
            t_rows.append({
                "C0": c0, "Regime": "All", "n": len(dfs), "Obs": round(so, 1), "H": round(sh, 1),
                "H_vs_Obs_pct": round((sh - so) / so * 100, 2), "D": round(sd, 1),
                "D_vs_Obs_pct": round((sd - so) / so * 100, 2), "H_D": round(hd, 1),
                "CI_low": round(ci[0], 1), "CI_high": round(ci[1], 1), "Share_pct": 100.0,
            })
            for rk in (["Clean (<35)", "Moderate (35-75)", "High (>=75)"] if c0 == 15 else ["Clean_Mod (<75)", "High (>=75)"]):
                rv = regs[rk]
                t_rows.append({
                    "C0": c0, "Regime": rk, "n": rv["n"], "Obs": round(rv["Obs"], 1), "H": round(rv["H"], 1),
                    "H_vs_Obs_pct": np.nan, "D": round(rv["D"], 1), "D_vs_Obs_pct": np.nan,
                    "H_D": round(rv["H_D"], 1), "CI_low": np.nan, "CI_high": np.nan, "Share_pct": round(rv["share_pct"], 2),
                })
    pd.DataFrame(t_rows).to_csv(OUT_TABLE_S4_CSV, index=False, encoding="utf-8-sig")
    return out


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    prev = None
    if os.path.exists(OUT_JSON):
        try:
            with open(OUT_JSON, "r", encoding="utf-8") as f:
                prev = json.load(f)
        except Exception:
            prev = None

    df_s = pd.read_parquet(DATA_FILE, columns=["site_code", "lon", "lat"])
    sinfo = df_s.drop_duplicates().reset_index(drop=True)
    km = KMeans(n_clusters=int(len(sinfo) * 0.15), random_state=42)
    sinfo["cluster"] = km.fit_predict(sinfo[["lon", "lat"]])
    t44_codes = sinfo.groupby("cluster").apply(lambda x: x.sample(n=1, random_state=42)).reset_index(drop=True)["site_code"].tolist()
    t44 = sinfo[sinfo["site_code"].isin(t44_codes)].reset_index(drop=True)

    if prev and "Slot_1" in prev and "Slot_2" in prev and "Slot_4" in prev and os.path.exists(OUT_TABLE_S4_CSV):
        print("⚡ 复用已生成的 [待填#1]、[待填#2]、[待填#4] 结果，仅秒级刷新 [待填#3] 全量 234.57M 人口对齐...", flush=True)
        r1, r2, r4 = prev["Slot_1"], prev["Slot_2"], prev["Slot_4"]
    else:
        df_h = pd.read_parquet(DATA_FILE)
        df_dir = pd.read_csv(DAILY_PRED_CSV)
        r1 = compute_slot_1(df_h, df_dir)
        df_h["date"] = pd.to_datetime(df_h["date"])
        if "month" not in df_h.columns:
            df_h["month"] = df_h["date"].dt.month
            df_h["day_of_week"] = df_h["date"].dt.dayofweek
            df_h["is_weekend"] = df_h["day_of_week"].isin([5, 6]).astype(int)
            df_h["season"] = (df_h["month"] % 12 // 3 + 1).astype(int)
            df_h["is_holiday"] = df_h["date"].apply(lambda x: 1 if (conc and conc.is_holiday(x)) else 0)
        th = df_h[df_h["site_code"].isin(t44_codes)].copy()
        hm, hf = joblib.load(HOURLY_MODEL_PATH), list(joblib.load(HOURLY_FEAT_PATH))
        th["pred_h"] = batch_predict(hm, th[hf].astype("float32").values, batch_size=50000)
        del hm
        gc.collect()
        dagg = th.groupby(["date", "site_code", "lon", "lat"]).agg(
            obs_daily=("pm25_hourly", "mean"), pred_hourly_agg=("pred_h", "mean"), valid_hours=("pm25_hourly", "count")
        ).reset_index()
        df_dir["date"] = pd.to_datetime(df_dir["date"])
        dagg = pd.merge(
            dagg, df_dir[["date", "site_code", "predicted_pm25"]].rename(columns={"predicted_pm25": "pred_direct_daily"}),
            on=["date", "site_code"], how="inner",
        )
        r2 = compute_slot_2(dagg)
        r4 = compute_slot_4(dagg)

    r3 = compute_slot_3(sinfo, t44)

    res = {"script_path": os.path.abspath(__file__), "Slot_1": r1, "Slot_2": r2, "Slot_3": r3, "Slot_4": r4}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    s1a, s1b = r1["slot_1a_hourly_calendar_date"], r1["slot_1b_44test_station_days"]
    s3_44, s3_non = r3["slot_3a_44_test_station_cells"], r3["slot_3b_non298_populated_cells"]
    c15, c75 = r4["C0_15"], r4["C0_75"]
    md = [
        "# EP 阶段一免重训补充统计汇总（[待填#1]–[待填#4]）",
        f"- **脚本路径**：`{os.path.abspath(__file__)}`",
        f"- **[待填#1a]（298 站有效站时插值 AOD 占比）**：`{s1a['pct']:.1f}% ({s1a['interp_hours']:,} of {s1a['total_hours']:,})`",
        f"- **[待填#1b]（44 测试站有效站日插值 AOD 占比）**：`{s1b['pct']:.1f}% ({s1b['interp_days']:,} of {s1b['total_days']:,})`",
        f"- **[待填#2a–2c]（全年 44 站观测日均 ≥75 μg/m³）**：共 `{r2['slot_2a_K_days']}` 天（`n = {r2['slot_2a_n_station_days']}` 站日），RMSE `{r2['slot_2b_RMSE_D_to_H'][0]:.2f} -> {r2['slot_2b_RMSE_D_to_H'][1]:.2f}` (`{r2['slot_2b_RMSE_D_to_H'][2]:+.1f}%`)，ME `{r2['slot_2c_ME_D_to_H'][0]:+.2f} -> {r2['slot_2c_ME_D_to_H'][1]:+.2f}`",
        f"- **[待填#2d–2e]（Episode 2 完整 8 天及 12-17 首日）**：8 天 RMSE `{r2['slot_2d_Ep2_8d_RMSE_D_to_H'][0]:.2f} -> {r2['slot_2d_Ep2_8d_RMSE_D_to_H'][1]:.2f}` (`{r2['slot_2d_Ep2_8d_RMSE_D_to_H'][2]:+.1f}%`)；12-17 均值 D=`{r2['slot_2e_Dec17_D_H_Obs'][0]:.1f}`, H=`{r2['slot_2e_Dec17_D_H_Obs'][1]:.1f}`, Obs=`{r2['slot_2e_Dec17_D_H_Obs'][2]:.1f}`",
        f"- **[待填#3a]（44 测试站所在 1-km 网格）**：年均差 `{s3_44['unw_conc_H_D_diff_pct'][2]:+.2f} μg/m³ ({s3_44['unw_conc_H_D_diff_pct'][3]:+.1f}%)`，单日超标天差 `{s3_44['unw_exc_H_D_diff_pct'][3]:+.1f}%`（PWE 差 `{s3_44['PWE_H_D_diff_pct'][2]:+.2f} μg/m³, {s3_44['PWE_H_D_diff_pct'][3]:+.1f}%`）",
        f"- **[待填#3b]（非站点有人口陆地网格）**：年均差 `{s3_non['unw_conc_H_D_diff_pct'][2]:+.2f} μg/m³ ({s3_non['unw_conc_H_D_diff_pct'][3]:+.1f}%)`（PWE 差 `{s3_non['PWE_H_D_diff_pct'][2]:+.2f} μg/m³, {s3_non['PWE_H_D_diff_pct'][3]:+.1f}%`），单日超标天差 `{s3_non['unw_exc_H_D_diff_pct'][3]:+.1f}%`，人均超标天差 `{s3_non['pop_exc_H_D_diff_pct'][3]:+.1f}%`",
        f"- **[待填#4]（44 站 lag 0–1 超阈值暴露验证）**：C0=15 下 Obs=`{c15['Obs']:,.1f}`, H=`{c15['H']:,.1f} ({c15['H_vs_Obs_pct']:+.1f}%)`, D=`{c15['D']:,.1f} ({c15['D_vs_Obs_pct']:+.1f}%)`, H-D=`{c15['H_D']:+,.1f}` (95% CI: `{c15['H_D_CI95'][0]:+,.1f} to {c15['H_D_CI95'][1]:+,.1f}`)；三档占比 35–75: `{c15['regimes']['Moderate (35-75)']['share_pct']:.1f}%`, ≥75: `{c15['regimes']['High (>=75)']['share_pct']:.1f}%`, <35: `{c15['regimes']['Clean (<35)']['share_pct']:.1f}%`；C0=75 下低估由 `{c75['D_vs_Obs_pct']:+.1f}%` 收窄至 `{c75['H_vs_Obs_pct']:+.1f}%`, H-D=`{c75['H_D']:+,.1f}` (95% CI: `{c75['H_D_CI95'][0]:+,.1f} to {c75['H_D_CI95'][1]:+,.1f}`)",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("\n=== STAGE_1_DONE ===", flush=True)
    print(json.dumps(res["Slot_3"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
