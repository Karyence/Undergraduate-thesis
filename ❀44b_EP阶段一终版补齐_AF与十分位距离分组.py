# -*- coding: utf-8 -*-
import gc, json, os, shutil, time, warnings
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

try:
    import joblib
except ImportError:
    joblib = None

try:
    from sklearn.cluster import KMeans
except ImportError:
    KMeans = None

try:
    import chinese_calendar as conc
except ImportError:
    conc = None

warnings.filterwarnings("ignore")

BASE_DIR = "/home/wangzonghan/bisheshuju"
REPO_DIR = "/home/wangzonghan/1"
DATA_FILE = f"{BASE_DIR}/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet"
HOURLY_MODEL_PATH = f"{BASE_DIR}/Results/Models_随机森林/best_rf_model_terrain.pkl"
HOURLY_FEAT_PATH = f"{BASE_DIR}/Results/Models_随机森林/best_features_list_terrain.pkl"
DAILY_PRED_CSV = f"{BASE_DIR}/Results/Models_对照组_日均RF/Daily_Model_Test_Results_14808.csv"
POP_RAW_DIR = "/home/wangzonghan/Population_Raw"
POP_RAW_TIF = f"{POP_RAW_DIR}/chn_pop_2025_CN_1km_R2025A_UA_v1.tif"
POP_1KM_NC = f"{BASE_DIR}/Population/YRD_Population_1km_2025.nc"
AOD_RAW_H5_DIR = "/data/Satellite/AOD_YRD"
INFERENCE_DIR = "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/Inference_Features"

OUTPUT_DIR = f"{BASE_DIR}/Results/EP_Supplementary_Stats"
REPO_OUT_DIR = f"{REPO_DIR}/EP_Stage1_Stats"

GRID_CACHE_NPZ = os.path.join(OUTPUT_DIR, "EP_Grid_365d_Pixel_Summary_Cache.npz")
PREV_JSON = os.path.join(OUTPUT_DIR, "EP_Stage1_Supplemental_Stats_1to4.json")
DAILY_14808_CACHE = os.path.join(OUTPUT_DIR, "EP_44Stations_Daily_14808_Cache.csv")

OUT_FULL_JSON = os.path.join(OUTPUT_DIR, "EP_Stage1_Full_ABC_Stats_20261207.json")
OUT_TABLE_S4_FULL = os.path.join(OUTPUT_DIR, "EP_TableS4_Full_Excess_and_AF_20261207.csv")
OUT_GRID_B_CSV = os.path.join(OUTPUT_DIR, "EP_ModuleB_Grid_Station_POPDeciles_Dist_20261207.csv")
OUT_EXC_12D_CSV = os.path.join(OUTPUT_DIR, "EP_ModuleC_12ExceedanceDays_Detail_20261207.csv")


def batch_predict(model, X, batch_size=50000):
    preds = []
    for i in range(0, X.shape[0], batch_size):
        bp = model.predict(X[i : i + batch_size])
        if hasattr(bp, "get"):
            bp = bp.get()
        elif hasattr(bp, "to_numpy"):
            bp = bp.to_numpy()
        preds.append(np.asarray(bp, dtype=np.float64))
    return np.concatenate(preds)


def load_or_build_14808_and_sites():
    t0 = time.time()
    print("[1/4] 加载 298 站点坐标与 K-Means (44 测试站 / 254 训练站) 空间划分...", flush=True)
    df_s = pd.read_parquet(DATA_FILE, columns=["site_code", "lon", "lat"])
    sinfo = df_s.drop_duplicates().reset_index(drop=True)
    km = KMeans(n_clusters=int(len(sinfo) * 0.15), random_state=42)
    sinfo["cluster"] = km.fit_predict(sinfo[["lon", "lat"]])
    t44_codes = (
        sinfo.groupby("cluster")
        .apply(lambda x: x.sample(n=1, random_state=42))
        .reset_index(drop=True)["site_code"]
        .tolist()
    )
    t44_set = set(t44_codes)
    t44_df = sinfo[sinfo["site_code"].isin(t44_set)].reset_index(drop=True)
    tr254_df = sinfo[~sinfo["site_code"].isin(t44_set)].reset_index(drop=True)

    cand_csvs = [
        DAILY_14808_CACHE,
        os.path.join(REPO_DIR, "EP_Final_Figs/EP_44Stations_Daily_Scatter_14808.csv"),
        f"{BASE_DIR}/Results/EP_Final_Figs/EP_44Stations_Daily_Scatter_14808.csv",
    ]
    found = next((p for p in cand_csvs if os.path.exists(p)), None)
    if found:
        print(f"  -> 直接读取已缓存的 14,808 站日预测表: {found}", flush=True)
        dagg = pd.read_csv(found)
    else:
        print("  -> 正在从 44 测试站小时记录合成 14,808 站日表 (~3s)...", flush=True)
        df_h = pd.read_parquet(DATA_FILE)
        df_h["date"] = pd.to_datetime(df_h["date"])
        th = df_h[df_h["site_code"].isin(t44_set)].copy()
        del df_h
        gc.collect()
        if "month" not in th.columns:
            th["month"] = th["date"].dt.month
            th["day_of_week"] = th["date"].dt.dayofweek
            th["is_weekend"] = th["day_of_week"].isin([5, 6]).astype(int)
            th["season"] = (th["month"] % 12 // 3 + 1).astype(int)
            th["is_holiday"] = th["date"].apply(lambda x: 1 if (conc and conc.is_holiday(x)) else 0)
        hm, hf = joblib.load(HOURLY_MODEL_PATH), list(joblib.load(HOURLY_FEAT_PATH))
        th["pred_h"] = batch_predict(hm, th[hf].astype("float32").values)
        del hm
        gc.collect()
        dagg = th.groupby(["date", "site_code", "lon", "lat"]).agg(
            obs_daily=("pm25_hourly", "mean"),
            pred_hourly_agg=("pred_h", "mean"),
            valid_hours=("pm25_hourly", "count"),
        ).reset_index()
        df_dir = pd.read_csv(DAILY_PRED_CSV)
        df_dir["date"] = pd.to_datetime(df_dir["date"])
        dagg = pd.merge(
            dagg,
            df_dir[["date", "site_code", "predicted_pm25"]].rename(columns={"predicted_pm25": "pred_direct_daily"}),
            on=["date", "site_code"],
            how="inner",
        )
        dagg.to_csv(DAILY_14808_CACHE, index=False, encoding="utf-8-sig")
    print(f"  -> 完成 ({time.time() - t0:.1f}s): 298 总站 = 254 训练站 + 44 测试站, N = {len(dagg):,} 站日", flush=True)
    return sinfo, tr254_df, t44_df, dagg


def run_module_A(dagg):
    print("[2/4] 执行评估模块 A: 44 站 lag 0–1 双指标 [∑(C-C0)+ 与 ∑AF] + 三组 Bootstrap CI + 连续双日核验...", flush=True)
    df = dagg.copy()
    df["date"] = pd.to_datetime(df["date"])
    st_order = df.sort_values(["date", "site_code"])["site_code"].unique()
    dfs = df.sort_values(["site_code", "date"]).reset_index(drop=True)

    prev_dt = dfs.groupby("site_code")["date"].shift(1)
    dfs["is_jan1"] = (dfs["date"] == pd.Timestamp("2025-01-01"))
    dfs["is_consec"] = (dfs["date"] - prev_dt) == pd.Timedelta(days=1)

    for col in ["obs_daily", "pred_hourly_agg", "pred_direct_daily"]:
        p_val = dfs.groupby("site_code")[col].shift(1)
        dfs[f"{col}_l01"] = np.where(dfs["is_consec"], 0.5 * (dfs[col] + p_val), dfs[col])

    dfs["reg"] = pd.cut(
        dfs["obs_daily"],
        bins=[-np.inf, 35.0, 75.0, np.inf],
        labels=["Clean (<35)", "Moderate (35-75)", "High (>=75)"],
        right=False,
    )

    beta = float(np.log(1.0 + 0.68 / 100.0) / 10.0)
    for c0 in [0, 15, 75]:
        for tag, base_c in [("obs", "obs_daily_l01"), ("h", "pred_hourly_agg_l01"), ("d", "pred_direct_daily_l01")]:
            exc = np.maximum(dfs[base_c] - float(c0), 0.0)
            dfs[f"exc_{tag}_{c0}"] = exc
            rr = np.exp(beta * exc)
            dfs[f"af_{tag}_{c0}"] = (rr - 1.0) / rr

    sum_cols = [f"{m}_{t}_{c0}" for c0 in [0, 15, 75] for m in ["exc", "af"] for t in ["obs", "h", "d"]]
    st_sums = dfs.groupby("site_code")[sum_cols].sum().loc[st_order]
    st_mat = st_sums.values
    col_idx = {c: i for i, c in enumerate(sum_cols)}

    rng = np.random.default_rng(42)
    boot_idx = rng.integers(0, len(st_order), size=(1000, len(st_order)))
    boot_totals = st_mat[boot_idx].sum(axis=1)

    def _ci(arr):
        return [float(x) for x in np.percentile(arr, [2.5, 97.5])]

    mod_a = {
        "n_total_station_days": int(len(dfs)),
        "n_jan1_lag0_fallback": int(dfs["is_jan1"].sum()),
        "n_midyear_gap_lag0_fallback": int((~dfs["is_consec"] & ~dfs["is_jan1"]).sum()),
        "n_strictly_consecutive_2day": int(dfs["is_consec"].sum()),
        "ER_per_10ugm3_pct": 0.68,
        "beta_per_1ugm3": beta,
        "thresholds": {},
        "consecutive_only_sensitivity": {},
    }
    ts4_rows = []

    for c0 in [0, 15, 75]:
        th_res = {}
        for m_key, m_unit in [("exc", "ug/m3*station-days"), ("af", "AF-days")]:
            io, ih, id_ = col_idx[f"{m_key}_obs_{c0}"], col_idx[f"{m_key}_h_{c0}"], col_idx[f"{m_key}_d_{c0}"]
            so, sh, sd = float(dfs[f"{m_key}_obs_{c0}"].sum()), float(dfs[f"{m_key}_h_{c0}"].sum()), float(dfs[f"{m_key}_d_{c0}"].sum())
            bo, bh, bd = boot_totals[:, io], boot_totals[:, ih], boot_totals[:, id_]

            hd = sh - sd
            h_obs = sh - so
            d_obs = sd - so

            regs = {}
            for r in ["Clean (<35)", "Moderate (35-75)", "High (>=75)"]:
                sub = dfs[dfs["reg"] == r]
                rso, rsh, rsd = float(sub[f"{m_key}_obs_{c0}"].sum()), float(sub[f"{m_key}_h_{c0}"].sum()), float(sub[f"{m_key}_d_{c0}"].sum())
                regs[r] = {
                    "n": int(len(sub)), "Obs": rso, "H": rsh, "D": rsd,
                    "H_minus_Obs": rsh - rso, "D_minus_Obs": rsd - rso,
                    "H_minus_D": rsh - rsd, "share_pct": (rsh - rsd) / hd * 100.0 if abs(hd) > 1e-12 else 0.0,
                }
            if c0 == 75:
                sub75 = dfs[dfs["obs_daily"] < 75.0]
                rso, rsh, rsd = float(sub75[f"{m_key}_obs_75"].sum()), float(sub75[f"{m_key}_h_75"].sum()), float(sub75[f"{m_key}_d_75"].sum())
                regs["Clean_Mod (<75)"] = {
                    "n": int(len(sub75)), "Obs": rso, "H": rsh, "D": rsd,
                    "H_minus_Obs": rsh - rso, "D_minus_Obs": rsd - rso,
                    "H_minus_D": rsh - rsd, "share_pct": (rsh - rsd) / hd * 100.0 if abs(hd) > 1e-12 else 0.0,
                }

            th_res[m_key] = {
                "unit": m_unit,
                "Obs": so, "H": sh, "D": sd,
                "H_minus_Obs": h_obs,
                "H_minus_Obs_CI95": _ci(bh - bo),
                "H_vs_Obs_pct": h_obs / so * 100.0,
                "H_vs_Obs_pct_CI95": _ci((bh - bo) / np.maximum(bo, 1e-12) * 100.0),
                "D_minus_Obs": d_obs,
                "D_minus_Obs_CI95": _ci(bd - bo),
                "D_vs_Obs_pct": d_obs / so * 100.0,
                "D_vs_Obs_pct_CI95": _ci((bd - bo) / np.maximum(bo, 1e-12) * 100.0),
                "H_minus_D": hd,
                "H_minus_D_CI95": _ci(bh - bd),
                "H_minus_D_vs_D_pct": hd / sd * 100.0,
                "regimes": regs,
            }

            if c0 in (15, 75):
                d_cur = th_res[m_key]
                rd = 1 if m_key == "exc" else 3
                ts4_rows.append({
                    "C0": c0, "Indicator": "Cumulative_Excess_PM25" if m_key == "exc" else "Cumulative_AF_Eq4",
                    "Unit": m_unit, "Regime": "All station-days", "n": len(dfs),
                    "Obs": round(so, rd), "H": round(sh, rd),
                    "H_minus_Obs": round(h_obs, rd),
                    "H_minus_Obs_CI95": f"[{d_cur['H_minus_Obs_CI95'][0]:+.{rd}f}, {d_cur['H_minus_Obs_CI95'][1]:+.{rd}f}]",
                    "H_vs_Obs_pct": round(d_cur["H_vs_Obs_pct"], 2),
                    "H_vs_Obs_pct_CI95": f"[{d_cur['H_vs_Obs_pct_CI95'][0]:+.2f}%, {d_cur['H_vs_Obs_pct_CI95'][1]:+.2f}%]",
                    "D": round(sd, rd),
                    "D_minus_Obs": round(d_obs, rd),
                    "D_minus_Obs_CI95": f"[{d_cur['D_minus_Obs_CI95'][0]:+.{rd}f}, {d_cur['D_minus_Obs_CI95'][1]:+.{rd}f}]",
                    "D_vs_Obs_pct": round(d_cur["D_vs_Obs_pct"], 2),
                    "D_vs_Obs_pct_CI95": f"[{d_cur['D_vs_Obs_pct_CI95'][0]:+.2f}%, {d_cur['D_vs_Obs_pct_CI95'][1]:+.2f}%]",
                    "H_minus_D": round(hd, rd),
                    "H_minus_D_CI95": f"[{d_cur['H_minus_D_CI95'][0]:+.{rd}f}, {d_cur['H_minus_D_CI95'][1]:+.{rd}f}]",
                    "Share_of_H_minus_D_pct": 100.0,
                })
                r_list = ["Clean (<35)", "Moderate (35-75)", "High (>=75)"] if c0 == 15 else ["Clean_Mod (<75)", "High (>=75)"]
                for rk in r_list:
                    rv = regs[rk]
                    ts4_rows.append({
                        "C0": c0, "Indicator": "Cumulative_Excess_PM25" if m_key == "exc" else "Cumulative_AF_Eq4",
                        "Unit": m_unit, "Regime": rk, "n": rv["n"],
                        "Obs": round(rv["Obs"], rd), "H": round(rv["H"], rd),
                        "H_minus_Obs": round(rv["H_minus_Obs"], rd), "H_minus_Obs_CI95": "",
                        "H_vs_Obs_pct": np.nan, "H_vs_Obs_pct_CI95": "",
                        "D": round(rv["D"], rd),
                        "D_minus_Obs": round(rv["D_minus_Obs"], rd), "D_minus_Obs_CI95": "",
                        "D_vs_Obs_pct": np.nan, "D_vs_Obs_pct_CI95": "",
                        "H_minus_D": round(rv["H_minus_D"], rd), "H_minus_D_CI95": "",
                        "Share_of_H_minus_D_pct": round(rv["share_pct"], 2),
                    })

        mod_a["thresholds"][f"C0_{c0}"] = th_res

        dfc = dfs[dfs["is_consec"]]
        c_so, c_sh, c_sd = float(dfc[f"exc_obs_{c0}"].sum()), float(dfc[f"exc_h_{c0}"].sum()), float(dfc[f"exc_d_{c0}"].sum())
        mod_a["consecutive_only_sensitivity"][f"C0_{c0}"] = {
            "n": int(len(dfc)),
            "Obs": c_so, "H": c_sh, "D": c_sd,
            "H_vs_Obs_pct": (c_sh - c_so) / c_so * 100.0,
            "D_vs_Obs_pct": (c_sd - c_so) / c_so * 100.0,
            "H_minus_D": c_sh - c_sd,
        }

    pd.DataFrame(ts4_rows).to_csv(OUT_TABLE_S4_FULL, index=False, encoding="utf-8-sig")
    return mod_a


def _grid_stats(mh, md, eh, ed, pp, m):
    cnt = int(np.sum(m))
    if cnt == 0:
        return {"n_cells": 0}
    ps = float(np.sum(pp[m]))
    uh, ud = float(np.mean(mh[m])), float(np.mean(md[m]))
    ueh, ued = float(np.mean(eh[m])), float(np.mean(ed[m]))
    ph = float(np.sum(pp[m] * mh[m]) / ps) if ps > 0 else np.nan
    pd_ = float(np.sum(pp[m] * md[m]) / ps) if ps > 0 else np.nan
    peh = float(np.sum(pp[m] * eh[m]) / ps) if ps > 0 else np.nan
    ped = float(np.sum(pp[m] * ed[m]) / ps) if ps > 0 else np.nan
    return {
        "n_cells": cnt,
        "pop_M": ps / 1e6,
        "mean_pop_per_cell": float(np.mean(pp[m])),
        "unw_conc_H_D_diff_pct": [uh, ud, uh - ud, (uh - ud) / max(ud, 1e-9) * 100.0],
        "PWE_H_D_diff_pct": [ph, pd_, ph - pd_, (ph - pd_) / max(pd_, 1e-9) * 100.0 if ps > 0 else np.nan],
        "unw_exc_H_D_diff_pct": [ueh, ued, ueh - ued, (ueh - ued) / max(ued, 1e-9) * 100.0],
        "pop_exc_H_D_diff_pct": [peh, ped, peh - ped, (peh - ped) / max(ped, 1e-9) * 100.0 if ps > 0 else np.nan],
    }


def nearest_station_haversine_km(grid_lons, grid_lats, st_lons, st_lats):
    R = 6371.0088
    glat, glon = np.radians(grid_lats), np.radians(grid_lons)
    slat, slon = np.radians(st_lats), np.radians(st_lons)
    gx, gy, gz = np.cos(glat) * np.cos(glon), np.cos(glat) * np.sin(glon), np.sin(glat)
    sx, sy, sz = np.cos(slat) * np.cos(slon), np.cos(slat) * np.sin(slon), np.sin(slat)
    tree3d = cKDTree(np.column_stack([sx, sy, sz]))
    chord, _ = tree3d.query(np.column_stack([gx, gy, gz]), k=1)
    return 2.0 * R * np.arcsin(np.clip(chord * 0.5, 0.0, 1.0))


def run_module_B(s298_df, tr254_df, t44_df):
    print("[3/4] 执行评估模块 B: 44 测试站 vs 254 训练站网格 + POP 十分位 (Deciles 1–10) + 距最近站点距离四档分组...", flush=True)
    if not os.path.exists(GRID_CACHE_NPZ):
        raise FileNotFoundError(f"未找到阶段一已缓存的网格汇总文件: {GRID_CACHE_NPZ}")
    z = np.load(GRID_CACHE_NPZ)
    lons, lats, pop_a, mh, md, eh, ed = z["lon"], z["lat"], z["pop"], z["mean_h"], z["mean_d"], z["exc_h"], z["exc_d"]

    tree_deg = cKDTree(np.column_stack([lons, lats]))
    _, i44 = tree_deg.query(t44_df[["lon", "lat"]].values, k=1)
    _, i254 = tree_deg.query(tr254_df[["lon", "lat"]].values, k=1)
    _, i298 = tree_deg.query(s298_df[["lon", "lat"]].values, k=1)

    m44 = np.zeros(len(lons), dtype=bool)
    m44[np.unique(i44)] = True
    m254 = np.zeros(len(lons), dtype=bool)
    m254[np.unique(i254)] = True
    m254 = m254 & (~m44)
    m298 = np.zeros(len(lons), dtype=bool)
    m298[np.unique(i298)] = True

    mpop = pop_a > 0
    mall = np.ones(len(lons), dtype=bool)
    mnon298_pop = mpop & (~m298)

    dist_km = nearest_station_haversine_km(lons, lats, s298_df["lon"].values, s298_df["lat"].values)

    subsets = {
        "Test_44_Station_Cells": _grid_stats(mh, md, eh, ed, pop_a, m44),
        "Train_254_Station_Cells": _grid_stats(mh, md, eh, ed, pop_a, m254),
        "All_298_Station_Cells": _grid_stats(mh, md, eh, ed, pop_a, m298),
        "Non_Station_Populated_Cells": _grid_stats(mh, md, eh, ed, pop_a, mnon298_pop),
        "All_Populated_Land_Cells": _grid_stats(mh, md, eh, ed, pop_a, mpop),
        "All_Land_Cells_Including_ZeroPop": _grid_stats(mh, md, eh, ed, pop_a, mall),
    }

    q_edges = np.percentile(pop_a[mpop], np.linspace(0, 100, 11))
    pop_deciles = {}
    for d_i in range(10):
        lo, hi = q_edges[d_i], q_edges[d_i + 1]
        dm = mpop & (pop_a >= lo) & (pop_a < hi if d_i < 9 else pop_a <= hi + 1e-6)
        pop_deciles[f"D{d_i+1}"] = {
            "pop_range_persons_per_cell": [float(lo), float(hi)],
            **_grid_stats(mh, md, eh, ed, pop_a, dm),
        }

    dist_specs = [
        ("<5 km", mpop & (dist_km < 5.0)),
        ("5-15 km", mpop & (dist_km >= 5.0) & (dist_km < 15.0)),
        ("15-30 km", mpop & (dist_km >= 15.0) & (dist_km < 30.0)),
        (">30 km", mpop & (dist_km >= 30.0)),
    ]
    dist_bands = {}
    for d_lbl, dm in dist_specs:
        st = _grid_stats(mh, md, eh, ed, pop_a, dm)
        st["mean_dist_km"] = float(np.mean(dist_km[dm])) if np.any(dm) else np.nan
        dist_bands[d_lbl] = st

    b_rows = []
    for grp_type, grp_dict in [("Station_vs_Grid", subsets), ("POP_Decile", pop_deciles), ("Distance_to_Monitor", dist_bands)]:
        for name, st in grp_dict.items():
            uc = st["unw_conc_H_D_diff_pct"]
            pw = st["PWE_H_D_diff_pct"]
            ue = st["unw_exc_H_D_diff_pct"]
            pe = st["pop_exc_H_D_diff_pct"]
            b_rows.append({
                "Category": grp_type, "Subset": name,
                "n_cells": st["n_cells"], "Pop_Millions": round(st["pop_M"], 4),
                "Mean_Pop_per_Cell": round(st["mean_pop_per_cell"], 1),
                "Unw_Mean_H": round(uc[0], 2), "Unw_Mean_D": round(uc[1], 2),
                "Unw_Mean_H_minus_D": round(uc[2], 2), "Unw_Mean_Diff_pct": round(uc[3], 2),
                "PWE_H": round(pw[0], 2), "PWE_D": round(pw[1], 2),
                "PWE_H_minus_D": round(pw[2], 2), "PWE_Diff_pct": round(pw[3], 2),
                "Unw_ExcDays_H": round(ue[0], 2), "Unw_ExcDays_D": round(ue[1], 2),
                "Unw_ExcDays_H_minus_D": round(ue[2], 2), "Unw_ExcDays_Diff_pct": round(ue[3], 2),
                "PopExcDays_H": round(pe[0], 2), "PopExcDays_D": round(pe[1], 2),
                "PopExcDays_H_minus_D": round(pe[2], 2), "PopExcDays_Diff_pct": round(pe[3], 2),
            })
    pd.DataFrame(b_rows).to_csv(OUT_GRID_B_CSV, index=False, encoding="utf-8-sig")

    return {
        "Station_vs_Grid": subsets,
        "POP_Deciles_PopulatedCells": pop_deciles,
        "Distance_Bands_PopulatedCells": dist_bands,
    }


def run_module_C(dagg):
    print("[4/4] 执行评估模块 C: 全年 12 个区域超标日逐日明细误差表 + 插值 AOD 与 WorldPop 核查汇总...", flush=True)
    df = dagg.copy()
    df["date"] = pd.to_datetime(df["date"])

    ts = df.groupby("date").agg(
        n_stations=("site_code", "count"),
        obs_mean=("obs_daily", "mean"),
        h_mean=("pred_hourly_agg", "mean"),
        d_mean=("pred_direct_daily", "mean"),
    ).reset_index().sort_values("date")

    hts = ts[ts["obs_mean"] >= 75.0].copy()
    day_rows = []
    for _, r in hts.iterrows():
        sub = df[df["date"] == r["date"]]
        rmse_h = float(np.sqrt(np.mean((sub["pred_hourly_agg"] - sub["obs_daily"]) ** 2)))
        rmse_d = float(np.sqrt(np.mean((sub["pred_direct_daily"] - sub["obs_daily"]) ** 2)))
        me_h = float(np.mean(sub["pred_hourly_agg"] - sub["obs_daily"]))
        me_d = float(np.mean(sub["pred_direct_daily"] - sub["obs_daily"]))
        day_rows.append({
            "Date": r["date"].strftime("%Y-%m-%d"),
            "Valid_Test_Stations": int(r["n_stations"]),
            "Obs_Mean_ugm3": round(float(r["obs_mean"]), 2),
            "Hourly_Mean_ugm3": round(float(r["h_mean"]), 2),
            "Direct_Mean_ugm3": round(float(r["d_mean"]), 2),
            "H_minus_D_Mean_ugm3": round(float(r["h_mean"] - r["d_mean"]), 2),
            "ME_Hourly_ugm3": round(me_h, 2),
            "ME_Direct_ugm3": round(me_d, 2),
            "RMSE_Hourly_ugm3": round(rmse_h, 2),
            "RMSE_Direct_ugm3": round(rmse_d, 2),
            "RMSE_Change_pct": round((rmse_h - rmse_d) / rmse_d * 100.0, 2),
        })
    pd.DataFrame(day_rows).to_csv(OUT_EXC_12D_CSV, index=False, encoding="utf-8-sig")

    df_k = df[df["date"].isin(set(hts["date"]))]
    ep2 = df[(df["date"] >= "2025-12-16") & (df["date"] <= "2025-12-23")]
    d17 = ts[ts["date"] == "2025-12-17"].iloc[0]

    slot1_prev = {}
    if os.path.exists(PREV_JSON):
        with open(PREV_JSON, "r", encoding="utf-8") as f:
            slot1_prev = json.load(f).get("Slot_1", {})

    pop_raw_files = sorted(os.listdir(POP_RAW_DIR)) if os.path.exists(POP_RAW_DIR) else []

    return {
        "C1_Exceedance_12Days": {
            "K_days": int(len(hts)),
            "pooled_station_days": int(len(df_k)),
            "pooled_RMSE_direct": float(np.sqrt(np.mean((df_k["pred_direct_daily"] - df_k["obs_daily"]) ** 2))),
            "pooled_RMSE_hourly": float(np.sqrt(np.mean((df_k["pred_hourly_agg"] - df_k["obs_daily"]) ** 2))),
            "pooled_ME_direct": float(np.mean(df_k["pred_direct_daily"] - df_k["obs_daily"])),
            "pooled_ME_hourly": float(np.mean(df_k["pred_hourly_agg"] - df_k["obs_daily"])),
            "daily_table": day_rows,
            "Episode2_full_8d": {
                "n_station_days": int(len(ep2)),
                "RMSE_direct": float(np.sqrt(np.mean((ep2["pred_direct_daily"] - ep2["obs_daily"]) ** 2))),
                "RMSE_hourly": float(np.sqrt(np.mean((ep2["pred_hourly_agg"] - ep2["obs_daily"]) ** 2))),
                "ME_direct": float(np.mean(ep2["pred_direct_daily"] - ep2["obs_daily"])),
                "ME_hourly": float(np.mean(ep2["pred_hourly_agg"] - ep2["obs_daily"])),
                "Dec17_onset_Obs_H_D": [float(d17["obs_mean"]), float(d17["h_mean"]), float(d17["d_mean"])],
            },
        },
        "C2_C3_AOD_and_WorldPop": slot1_prev,
        "Population_Raw_Directory_Files": pop_raw_files,
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(REPO_OUT_DIR, exist_ok=True)

    s298_df, tr254_df, t44_df, dagg = load_or_build_14808_and_sites()
    mod_a = run_module_A(dagg)
    mod_b = run_module_B(s298_df, tr254_df, t44_df)
    mod_c = run_module_C(dagg)

    provenance = {
        "scripts": [
            "/home/wangzonghan/1/❀44_EP阶段一免重训补充统计_待填1至4.py",
            os.path.abspath(__file__),
        ],
        "input_files": [
            DATA_FILE,
            HOURLY_MODEL_PATH,
            HOURLY_FEAT_PATH,
            DAILY_PRED_CSV,
            AOD_RAW_H5_DIR,
            POP_RAW_TIF,
            POP_1KM_NC,
            INFERENCE_DIR,
            GRID_CACHE_NPZ,
        ],
        "output_files": [
            OUT_FULL_JSON,
            OUT_TABLE_S4_FULL,
            OUT_GRID_B_CSV,
            OUT_EXC_12D_CSV,
            PREV_JSON,
        ],
    }

    full_res = {
        "Provenance": provenance,
        "Module_A_Station_HIA": mod_a,
        "Module_B_Grid_Decomposition": mod_b,
        "Module_C_Verification_Stats": mod_c,
    }
    with open(OUT_FULL_JSON, "w", encoding="utf-8") as f:
        json.dump(full_res, f, ensure_ascii=False, indent=2)

    for fp in [OUT_FULL_JSON, OUT_TABLE_S4_FULL, OUT_GRID_B_CSV, OUT_EXC_12D_CSV]:
        shutil.copy2(fp, os.path.join(REPO_OUT_DIR, os.path.basename(fp)))

    print("\n✅ === STAGE1_20261207_ALL_DONE ===", flush=True)


if __name__ == "__main__":
    main()
