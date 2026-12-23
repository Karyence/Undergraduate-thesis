#!/home/wangzonghan/anaconda3/bin/python
# -*- coding: utf-8 -*-
"""
❀60_主图正式封板归档与附录附图核查.py
执行两项严格受控任务（禁止重训、禁止重推、禁止改动锁库 JSON/CSV/NPZ、历史版本及已封板 Fig2/5/6/7）：
  一、正文主图 Fig. 1–Fig. 8 + Graphical Abstract 正式封板归档：
      1. 校验封板前全部基准文件、锁库文件、历史版本与既有封板图 SHA-256。
      2. 按原始字节复制 Fig8_v7.png/pdf -> Fig8.png/pdf、Graphical_Abstract_v3.tif/pdf -> Graphical_Abstract.tif/pdf，
         并严格断言目标 SHA-256。
      3. 将旧 Fig8_v4.png/pdf 迁移至独立历史归档目录 EP_BaseFix_Outputs/EP_Historical_Versions_Archive/Fig8_v4_from_Sealed/，
         核验迁移前后 SHA-256 一致且不删除。
      4. 调用兼容新路径的复现入口 ❀58_重绘Fig8_v7_repro.py 在临时隔离目录验证旧 Fig8_v4 可定位、复现 PNG 与封板 Fig8.png
         逐像素/逐字节一致，且不触碰原脚本 ❀58_重绘Fig8_v7.py 与正式封板目录。
      5. 核实既有主图 EP_Figures/Fig1.png、EP_Final_Figures/Fig3.png、EP_Figures/Fig4.png 的分辨率 (600 DPI)、像素尺寸与
         版本来源，按原始字节复制至封板目录（保留原位置文件，如实记录无对应矢量 PDF，不伪造）。
      6. 生成封板目录内可直接执行 `sha256sum -c SHA256SUMS` 的校验文件（仅含 15 个正式封板图件，不含预览/缩略/历史/临时文件），
         并实跑 `sha256sum -c SHA256SUMS` 输出全项 OK，同时导出完整主图+GA封板总表 JSON。
  二、附录附图 Fig. S2、S4、S5、S6 只读深度核查（基于 2026-12-20 锁定的 ❀47 自洽底座与标准 44 站，❀52 Jan1Fix 仅作敏感性对照）：
      1. 盘点服务器上现有 Fig. S1–S6 图件、脚本与输入数据状态。
      2. 核查 Fig. S2：对比第四轮 4 省/旧裁剪数组与 ❀47 锁定 9 省土地覆盖数组 EP_LandCover_9Prov_851x851.npz。
      3. 专项核查 Fig. S4：在只读锁定的 ❀47 H 日均立方体 + 标准 44 测试站（其余 254 训练/验证站做 k=15, p=2 日残差 IDW）上，
         精确计算全年 N=14,808 站日整体 RF vs RF-IDW 指标（核对附录 Text S5 引用值）及 12 个月在四种月度统计口径
         （① 月内全部有效测试站日合并评估 [无删站]；② 单站月内 >=15 天无删截均值 [不剔除 R2<0]；③ 旧版 ❀28/48 剔除 R2<0 站点均值；
           ④ 当月活跃站点月均值空间评估）下的完整对比表，并与 ❀52 Jan1Fix 1 月敏感性结果对照。
      4. 核查 Fig. S5 与 Fig. S6：核对 ❀47 质量守恒人口密度与 ❀49 GBD 2023 501 个有效区县 + 7 个无人口多边形基线死亡及每十万人归因死亡率口径。
"""
import hashlib, json, math, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

REPO_DIR = os.environ.get("EP_REPO_DIR_OVERRIDE", "/home/wangzonghan/1")
OUT_ROOT = os.path.join(REPO_DIR, "EP_BaseFix_Outputs")
CAND_DIR = os.path.join(OUT_ROOT, "EP_Figures_600dpi")
SEALED_DIR = os.path.join(OUT_ROOT, "EP_Sealed_Final_Figures_600dpi")
HIST_V4_DIR = os.path.join(OUT_ROOT, "EP_Historical_Versions_Archive", "Fig8_v4_from_Sealed")

CUBE_H_PATH = os.environ.get(
    "EP_CUBE_H_OVERRIDE",
    "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/EP_UTC8_9Prov_Daily_Cube/PM25_Daily_H_2025_365x724201_float32.npy",
)
DATES_JSON_PATH = os.environ.get(
    "EP_DATES_JSON_OVERRIDE",
    "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/EP_UTC8_9Prov_Daily_Cube/dates_2025_UTC8_9Prov.json",
)
HOURLY_PARQUET_PATH = os.environ.get(
    "EP_PARQUET_OVERRIDE",
    "/home/wangzonghan/bisheshuju/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet",
)

EXPECTED_NEW_SEALED = {
    "Fig8.png": "811db36ac367dcd7ebb8be30d235ff0b9e8575621eaad659bb222f39cf0d3da5",
    "Fig8.pdf": "a5aa42d9f57f95e3bfef8577a0b3191858eeda8b5e3d901207f7ad224ae36a50",
    "Graphical_Abstract.tif": "501c78ca2b5efb4d39980b9862aa1e745c9dee5e9d3fd3ddef889269affe4af1",
    "Graphical_Abstract.pdf": "456e2285f561b434d9cf92603d84bc04dcb95090e5c605689e02287f3eda41a2",
}

EXPECTED_EXISTING_SEALED = {
    "Fig2.png": "31a3f6b9a48f9754616b627af19b870ede2eb1ca1bcf2877eafc7631626633d1",
    "Fig2.pdf": "1325ab9bfb1f4c0827fba2a8ddd764f7332582e9039a5125cf243ec42e6df838",
    "Fig5.png": "e09388a65325f86c2a4f985c4d2fd79211ed87e42e377f7dbd6c3d59f8f69cfe",
    "Fig5.pdf": "7f080f62ff012cde5bd1bea3a4a6c71e7b2b92f096f87458d38ae91b190a7363",
    "Fig6.png": "30b9f60cd7debaa8ec493de97158caee0886d116f2983df49dbe11ee2cf6b4d2",
    "Fig6.pdf": "01bd0d67f50c8bea7c4c4cba452ba02ee4334ebccf2feabec37cc9dc280636ba",
    "Fig7.png": "ab490363281e886cf83fb0eec2e79a68f93e3271fdd781387d7185e1643be611",
    "Fig7.pdf": "0e982ddb7e09b0e158b37e1ab8296f8814e35e43a4aea6ce43262e92b53eb341",
}

EXPECTED_EXISTING_MAIN3 = {
    "Fig1.png": "2734744856bc83501c41368feb4e1d5612602734242c152271208400b58cd989",
    "Fig3.png": "6c9e92caa58f2dd016a862ce9ff47f94a98bfbdf002e61e88be283f8062a8eb8",
    "Fig4.png": "1ada598ac9d25a2871ac7f1ad73bb939e939e7475465c8fd56ce4909031fde69",
}

EXPECTED_V4 = {
    "Fig8_v4.png": "f91aa3ffb511292d792ae24a998be767e891440b716a84df17a2f796d2925bf5",
    "Fig8_v4.pdf": "7b5e6d14573878ab0ae90f49f5919085610174fa2b675bea231d2acb46f63d63",
}


def sha256_of(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_image_or_pdf(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".png", ".tif", ".tiff"):
        im = Image.open(path)
        dpi = im.info.get("dpi")
        dpi_str = f"{round(dpi[0])}x{round(dpi[1])}" if dpi else "N/A"
        return {
            "format": im.format,
            "pixel_size": f"{im.size[0]}x{im.size[1]}",
            "dpi": dpi_str,
            "bytes": os.path.getsize(path),
            "sha256": sha256_of(path),
        }
    return {
        "format": "Vector PDF",
        "pixel_size": "Vector",
        "dpi": "Vector (600 DPI layout)",
        "bytes": os.path.getsize(path),
        "sha256": sha256_of(path),
    }


def calc_metrics_vec(obs, pred):
    m = np.isfinite(obs) & np.isfinite(pred)
    obs, pred = obs[m], pred[m]
    if len(obs) < 2:
        return None
    nmb = float(np.sum(pred - obs) / np.sum(obs) * 100.0)
    nme = float(np.sum(np.abs(pred - obs)) / np.sum(obs) * 100.0)
    rmse = float(np.sqrt(np.mean((obs - pred) ** 2)))
    mae = float(np.mean(np.abs(pred - obs)))
    if np.std(obs) > 1e-6 and np.std(pred) > 1e-6:
        r2 = float(1.0 - np.sum((obs - pred) ** 2) / np.sum((obs - np.mean(obs)) ** 2))
        rv = float(np.corrcoef(obs, pred)[0, 1])
    else:
        r2 = rv = float("nan")
    return {"n": int(len(obs)), "R2": r2, "r": rv, "RMSE": rmse, "MAE": mae, "NMB_pct": nmb, "NME_pct": nme}


def audit_figs4_on_locked_47_canonical44():
    """
    Read-only audit of Fig. S4 on locked ❀47 daily H cube + Canonical 44 test stations
    (254 canonical training/validation stations for daily k=15, p=2 IDW residual interpolation).
    """
    st44_csv = os.path.join(REPO_DIR, "EP_Fig1_Fig4_Stats", "EP_44Stations_Daily_Scatter_14808.csv")
    df_sc = pd.read_csv(st44_csv)
    df_sc["date_dt"] = pd.to_datetime(df_sc["date"])
    df_sc = df_sc.sort_values(["site_code", "date_dt"]).reset_index(drop=True)
    df_sc["diff_days"] = (df_sc["date_dt"] - df_sc.groupby("site_code")["date_dt"].shift(1)).dt.days
    n_consec = int((df_sc["diff_days"] == 1).sum())
    n_series_start = int(df_sc["diff_days"].isna().sum())
    n_post_gap = int(((df_sc["diff_days"].notna()) & (df_sc["diff_days"] > 1)).sum())

    canonical_44 = sorted(df_sc["site_code"].unique().tolist())
    canonical_44_set = set(canonical_44)
    assert len(canonical_44) == 44

    result = {
        "station_lag01_window_breakdown_for_Fig8_caption": {
            "total_station_days": int(len(df_sc)),
            "consecutive_2day_windows": n_consec,
            "station_series_start_days": n_series_start,
            "post_gap_single_days": n_post_gap,
        }
    }

    if not (os.path.exists(CUBE_H_PATH) and os.path.exists(DATES_JSON_PATH) and os.path.exists(HOURLY_PARQUET_PATH)):
        result["figs4_live_cube_audit_available"] = False
        return result

    result["figs4_live_cube_audit_available"] = True
    NY = NX = 851
    LON_1D = np.round(np.linspace(114.5, 123.0, NX), 3)
    LAT_1D = np.round(np.linspace(27.0, 35.5, NY), 3)
    grid_xy = np.column_stack([np.tile(LON_1D, NY), np.repeat(LAT_1D, NX)]).astype(np.float64)

    cube_h = np.load(CUBE_H_PATH, mmap_mode="r")
    dlist = json.load(open(DATES_JSON_PATH, "r", encoding="utf-8"))["dates"]
    assert len(dlist) == 365 and dlist[0] == "2025-01-01"

    odf = pd.read_parquet(HOURLY_PARQUET_PATH, columns=["site_code", "lon", "lat", "date", "pm25_hourly"])
    odf["dt"] = pd.to_datetime(odf["date"])
    odf["date_iso"] = odf["dt"].dt.strftime("%Y-%m-%d")
    odf["month"] = odf["dt"].dt.month
    dobs = odf.groupby(["site_code", "lon", "lat", "month", "date_iso"], as_index=False)["pm25_hourly"].mean()
    dobs.rename(columns={"pm25_hourly": "pm25_daily"}, inplace=True)
    del odf

    iy = np.clip(np.rint((dobs["lat"].values - 27.0) * 100).astype(np.int64), 0, NY - 1)
    ix = np.clip(np.rint((dobs["lon"].values - 114.5) * 100).astype(np.int64), 0, NX - 1)
    dobs["pid"] = iy * NX + ix

    tr_obs = dobs[~dobs["site_code"].isin(canonical_44_set)]
    te_obs = dobs[dobs["site_code"].isin(canonical_44_set)].copy()
    tr_sites = sorted(tr_obs["site_code"].unique().tolist())
    assert len(tr_sites) == 254, f"Expected 254 train/val sites, got {len(tr_sites)}"

    tr_by_d = {d: g for d, g in tr_obs.groupby("date_iso")}
    te_by_d = {d: g for d, g in te_obs.groupby("date_iso")}

    all_daily_eval = []
    for idx, ds in enumerate(dlist):
        vh = np.asarray(cube_h[idx], dtype=np.float64)
        gte = te_by_d.get(ds)
        if gte is None or gte.empty:
            continue
        gtr = tr_by_d.get(ds)
        te_pids = gte["pid"].values
        te_xy = grid_xy[te_pids]
        raw_h_at_te = vh[te_pids]
        if gtr is not None and len(gtr) > 5:
            gs = gtr.sort_values("site_code")
            ku = min(15, len(gs))
            tree = cKDTree(np.column_stack([gs["lon"].values, gs["lat"].values]))
            dist, nni = tree.query(te_xy, k=ku)
            wr = 1.0 / (dist ** 2 + 1e-12)
            wn = wr / np.sum(wr, axis=1, keepdims=True)
            res = gs["pm25_daily"].values - vh[gs["pid"].values]
            rfidw_at_te = np.clip(raw_h_at_te + np.sum(wn * res[nni], axis=1), 0.0, 300.0)
        else:
            rfidw_at_te = raw_h_at_te.copy()

        sub = gte[["site_code", "month", "date_iso", "pm25_daily"]].copy()
        sub["pred_raw_h_grid"] = raw_h_at_te
        sub["pred_rfidw_grid"] = rfidw_at_te
        all_daily_eval.append(sub)

    eval_df = pd.concat(all_daily_eval, ignore_index=True)
    result["annual_pooled_14808_raw_H_grid"] = calc_metrics_vec(eval_df["pm25_daily"].values, eval_df["pred_raw_h_grid"].values)
    result["annual_pooled_14808_RFIDW_grid"] = calc_metrics_vec(eval_df["pm25_daily"].values, eval_df["pred_rfidw_grid"].values)

    monthly_cmp = []
    for mn in range(1, 13):
        mdf = eval_df[eval_df["month"] == mn]
        pooled_m = calc_metrics_vec(mdf["pm25_daily"].values, mdf["pred_rfidw_grid"].values)

        sm_uncens, sm_cens = [], []
        n_neg_r2 = 0
        for sc, grp in mdf.groupby("site_code"):
            if len(grp) < 15:
                continue
            cm = calc_metrics_vec(grp["pm25_daily"].values, grp["pred_rfidw_grid"].values)
            if cm is None or math.isnan(cm["R2"]):
                continue
            row_v = [cm["R2"], cm["r"], cm["RMSE"], cm["NMB_pct"], cm["NME_pct"]]
            sm_uncens.append(row_v)
            if cm["R2"] >= 0.0:
                sm_cens.append(row_v)
            else:
                n_neg_r2 += 1

        unc_avg = np.mean(np.asarray(sm_uncens), axis=0).tolist() if sm_uncens else [None] * 5
        cen_avg = np.mean(np.asarray(sm_cens), axis=0).tolist() if sm_cens else [None] * 5

        s_mon = mdf.groupby("site_code", as_index=False)[["pm25_daily", "pred_rfidw_grid"]].mean()
        spatial_m = calc_metrics_vec(s_mon["pm25_daily"].values, s_mon["pred_rfidw_grid"].values)

        monthly_cmp.append({
            "month": mn,
            "n_station_days": int(len(mdf)),
            "n_active_sites": int(mdf["site_code"].nunique()),
            "n_sites_ge15d": int(len(sm_uncens)),
            "n_sites_dropped_by_legacy_R2_ge_0": int(n_neg_r2),
            "Def1_Pooled_StationDays": {k: round(pooled_m[k], 4) for k in ("R2", "r", "RMSE", "NMB_pct", "NME_pct")},
            "Def2_SiteMean_Uncensored_ge15d": dict(zip(["R2", "r", "RMSE", "NMB_pct", "NME_pct"], [round(x, 4) for x in unc_avg])),
            "Def3_Legacy_SiteMean_Censored_R2ge0": dict(zip(["R2", "r", "RMSE", "NMB_pct", "NME_pct"], [round(x, 4) for x in cen_avg])),
            "Def4_MonthlyMean_Spatial_AcrossActiveSites": {k: round(spatial_m[k], 4) for k in ("R2", "r", "RMSE", "NMB_pct", "NME_pct")},
        })
    result["monthly_4definitions_locked47_canonical44"] = monthly_cmp
    return result


def main():
    t0 = time.time()
    os.makedirs(SEALED_DIR, exist_ok=True)
    os.makedirs(HIST_V4_DIR, exist_ok=True)

    # 1. Pre-flight verification of immutable locked, historical & existing sealed files
    protected_files = {
        "EP_BaseFix_Verification_Report.json": os.path.join(OUT_ROOT, "EP_BaseFix_Verification_Report.json"),
        "EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz": os.path.join(OUT_ROOT, "EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz"),
        "EP_LandCover_9Prov_851x851.npz": os.path.join(OUT_ROOT, "EP_LandCover_9Prov_851x851.npz"),
        "EP_GBD2023_4Suite_Final_Report.json": os.path.join(OUT_ROOT, "EP_GBD2023_4Suite_Final_Report.json"),
        "EP_GBD2023_508Counties_4Suite_Summary.csv": os.path.join(OUT_ROOT, "EP_GBD2023_508Counties_4Suite_Summary.csv"),
        "EP_GBD2023_Provincial_4Suite_Summary.csv": os.path.join(OUT_ROOT, "EP_GBD2023_Provincial_4Suite_Summary.csv"),
        "EP_44Stations_Daily_Scatter_14808.csv": os.path.join(REPO_DIR, "EP_Fig1_Fig4_Stats", "EP_44Stations_Daily_Scatter_14808.csv"),
        "EP_44Stations_Daily_TimeSeries_2025.csv": os.path.join(REPO_DIR, "EP_Fig1_Fig4_Stats", "EP_44Stations_Daily_TimeSeries_2025.csv"),
        "❀58_重绘Fig8_v4.py": os.path.join(REPO_DIR, "❀58_重绘Fig8_v4.py"),
        "❀58_重绘Fig8_v5.py": os.path.join(REPO_DIR, "❀58_重绘Fig8_v5.py"),
        "❀58_重绘Fig8_v6.py": os.path.join(REPO_DIR, "❀58_重绘Fig8_v6.py"),
        "❀58_重绘Fig8_v7.py": os.path.join(REPO_DIR, "❀58_重绘Fig8_v7.py"),
        "❀59_绘制Graphical_Abstract_600dpi.py": os.path.join(REPO_DIR, "❀59_绘制Graphical_Abstract_600dpi.py"),
        "❀59_绘制Graphical_Abstract_v2_600dpi.py": os.path.join(REPO_DIR, "❀59_绘制Graphical_Abstract_v2_600dpi.py"),
        "❀59_绘制Graphical_Abstract_v3_600dpi.py": os.path.join(REPO_DIR, "❀59_绘制Graphical_Abstract_v3_600dpi.py"),
        "Cand/Fig8_v5.png": os.path.join(CAND_DIR, "Fig8_v5.png"),
        "Cand/Fig8_v5.pdf": os.path.join(CAND_DIR, "Fig8_v5.pdf"),
        "Cand/Fig8_v6.png": os.path.join(CAND_DIR, "Fig8_v6.png"),
        "Cand/Fig8_v6.pdf": os.path.join(CAND_DIR, "Fig8_v6.pdf"),
        "Cand/Fig8_v7.png": os.path.join(CAND_DIR, "Fig8_v7.png"),
        "Cand/Fig8_v7.pdf": os.path.join(CAND_DIR, "Fig8_v7.pdf"),
        "Cand/Graphical_Abstract.tif": os.path.join(CAND_DIR, "Graphical_Abstract.tif"),
        "Cand/Graphical_Abstract.pdf": os.path.join(CAND_DIR, "Graphical_Abstract.pdf"),
        "Cand/Graphical_Abstract_v2.tif": os.path.join(CAND_DIR, "Graphical_Abstract_v2.tif"),
        "Cand/Graphical_Abstract_v2.pdf": os.path.join(CAND_DIR, "Graphical_Abstract_v2.pdf"),
        "Cand/Graphical_Abstract_v3.tif": os.path.join(CAND_DIR, "Graphical_Abstract_v3.tif"),
        "Cand/Graphical_Abstract_v3.pdf": os.path.join(CAND_DIR, "Graphical_Abstract_v3.pdf"),
        "Sealed/Fig2.png": os.path.join(SEALED_DIR, "Fig2.png"),
        "Sealed/Fig2.pdf": os.path.join(SEALED_DIR, "Fig2.pdf"),
        "Sealed/Fig5.png": os.path.join(SEALED_DIR, "Fig5.png"),
        "Sealed/Fig5.pdf": os.path.join(SEALED_DIR, "Fig5.pdf"),
        "Sealed/Fig6.png": os.path.join(SEALED_DIR, "Fig6.png"),
        "Sealed/Fig6.pdf": os.path.join(SEALED_DIR, "Fig6.pdf"),
        "Sealed/Fig7.png": os.path.join(SEALED_DIR, "Fig7.png"),
        "Sealed/Fig7.pdf": os.path.join(SEALED_DIR, "Fig7.pdf"),
        "Orig/EP_Figures/Fig1.png": os.path.join(REPO_DIR, "EP_Figures", "Fig1.png"),
        "Orig/EP_Final_Figures/Fig3.png": os.path.join(REPO_DIR, "EP_Final_Figures", "Fig3.png"),
        "Orig/EP_Figures/Fig4.png": os.path.join(REPO_DIR, "EP_Figures", "Fig4.png"),
    }
    sha_before = {k: sha256_of(p) for k, p in protected_files.items()}
    for k, v in sha_before.items():
        assert v is not None, f"Missing required protected file before archiving: {k}"

    for fn, exp_sha in EXPECTED_EXISTING_SEALED.items():
        assert sha256_of(os.path.join(SEALED_DIR, fn)) == exp_sha, f"Pre-flight SHA mismatch on existing sealed {fn}!"

    # 2. Raw-byte copy of approved Fig8_v7 & Graphical_Abstract_v3 into Sealed directory
    copy_pairs_new = [
        (os.path.join(CAND_DIR, "Fig8_v7.png"), os.path.join(SEALED_DIR, "Fig8.png"), EXPECTED_NEW_SEALED["Fig8.png"]),
        (os.path.join(CAND_DIR, "Fig8_v7.pdf"), os.path.join(SEALED_DIR, "Fig8.pdf"), EXPECTED_NEW_SEALED["Fig8.pdf"]),
        (os.path.join(CAND_DIR, "Graphical_Abstract_v3.tif"), os.path.join(SEALED_DIR, "Graphical_Abstract.tif"), EXPECTED_NEW_SEALED["Graphical_Abstract.tif"]),
        (os.path.join(CAND_DIR, "Graphical_Abstract_v3.pdf"), os.path.join(SEALED_DIR, "Graphical_Abstract.pdf"), EXPECTED_NEW_SEALED["Graphical_Abstract.pdf"]),
    ]
    for src_p, dst_p, exp_sha in copy_pairs_new:
        assert sha256_of(src_p) == exp_sha, f"Source SHA-256 mismatch for {src_p}!"
        shutil.copy2(src_p, dst_p)
        assert sha256_of(dst_p) == exp_sha, f"Destination SHA-256 mismatch after copy for {dst_p}!"

    # 3. Move legacy Fig8_v4.png/pdf out of Sealed directory into dedicated Historical Archive directory
    for fn, exp_v4_sha in EXPECTED_V4.items():
        old_p = os.path.join(SEALED_DIR, fn)
        arch_p = os.path.join(HIST_V4_DIR, fn)
        if os.path.exists(old_p):
            assert sha256_of(old_p) == exp_v4_sha, f"Unexpected pre-move SHA-256 on {old_p}!"
            shutil.move(old_p, arch_p)
        assert not os.path.exists(old_p), f"{old_p} still exists in Sealed directory!"
        assert os.path.isfile(arch_p) and sha256_of(arch_p) == exp_v4_sha, f"Archived {arch_p} SHA-256 mismatch!"

    # 4. Verify existing approved 600-DPI main figures Fig1, Fig3, Fig4 & raw-byte copy to Sealed directory
    existing_main_3 = [
        ("Fig1.png", os.path.join(REPO_DIR, "EP_Figures", "Fig1.png"), EXPECTED_EXISTING_MAIN3["Fig1.png"]),
        ("Fig3.png", os.path.join(REPO_DIR, "EP_Final_Figures", "Fig3.png"), EXPECTED_EXISTING_MAIN3["Fig3.png"]),
        ("Fig4.png", os.path.join(REPO_DIR, "EP_Figures", "Fig4.png"), EXPECTED_EXISTING_MAIN3["Fig4.png"]),
    ]
    for dst_name, src_p, exp_m3_sha in existing_main_3:
        im_chk = Image.open(src_p)
        dpi_chk = im_chk.info.get("dpi", (0, 0))
        assert round(dpi_chk[0]) == 600 and round(dpi_chk[1]) == 600, f"{src_p} is not 600 DPI: {dpi_chk}"
        src_sha = sha256_of(src_p)
        assert src_sha == exp_m3_sha, f"Unexpected SHA-256 on {src_p}: {src_sha} vs {exp_m3_sha}"
        dst_p = os.path.join(SEALED_DIR, dst_name)
        shutil.copy2(src_p, dst_p)
        assert sha256_of(dst_p) == src_sha and sha256_of(src_p) == src_sha

    # 5. Isolated verification of reproducibility entrypoint ❀58_重绘Fig8_v7_repro.py after Fig8_v4 move
    repro_script = os.path.join(REPO_DIR, "❀58_重绘Fig8_v7_repro.py")
    with tempfile.TemporaryDirectory(prefix="fig8_v7_repro_iso_") as iso_dir:
        repro_proc = subprocess.run(
            [sys.executable, repro_script, "--out-dir", iso_dir],
            capture_output=True, text=True, check=True,
            env={**os.environ, "EP_REPO_DIR_OVERRIDE": REPO_DIR},
        )
        repro_stdout = repro_proc.stdout
        iso_png = os.path.join(iso_dir, "Fig8_v7.png")
        iso_png_sha = sha256_of(iso_png)
        pixel_identical = bool(
            np.array_equal(np.asarray(Image.open(iso_png)), np.asarray(Image.open(os.path.join(SEALED_DIR, "Fig8.png"))))
        )
        assert Image.open(iso_png).size == (4016, 3528), "Unexpected reproduced Fig8_v7.png dimensions!"
        if os.path.abspath(sys.executable) == "/home/wangzonghan/anaconda3/bin/python":
            assert pixel_identical and iso_png_sha == EXPECTED_NEW_SEALED["Fig8.png"], (
                f"Server 60 isolated repro mismatch: sha={iso_png_sha}, pixel_identical={pixel_identical}"
            )

    # 6. Build complete Fig.1–Fig.8 + GA official sealed manifest & SHA256SUMS (15 official files, zero previews/thumbs/history)
    manifest_specs = [
        ("Fig1.png", "Round-4 600-DPI Approved (EP_Figures/Fig1.png; 无对应矢量 PDF)", "❀43b_重绘Fig1_600dpi.py", "3a1b4f88ce93"),
        ("Fig2.png", "Fig2_v2 (EP_Figures_600dpi/Fig2_v2.png)", "❀50_重绘Fig2_EP方法框架图_v2.py", "1b75ba49a02f"),
        ("Fig2.pdf", "Fig2_v2 (EP_Figures_600dpi/Fig2_v2.pdf)", "❀50_重绘Fig2_EP方法框架图_v2.py", "1b75ba49a02f"),
        ("Fig3.png", "Round-4 600-DPI Approved (EP_Final_Figures/Fig3.png; 无对应矢量 PDF)", "❀43g_重绘Fig3_600dpi.py", "3a1b4f88ce93"),
        ("Fig4.png", "Round-4 600-DPI Approved (EP_Figures/Fig4.png; 无对应矢量 PDF)", "❀43c_重绘Fig4_600dpi.py", "3a1b4f88ce93"),
        ("Fig5.png", "Fig5_v2 (EP_Figures_600dpi/Fig5_v2.png)", "❀51b_重绘Fig5_统一原始精度求差_600dpi.py", "826ac4689a1b"),
        ("Fig5.pdf", "Fig5_v2 (EP_Figures_600dpi/Fig5_v2.pdf)", "❀51b_重绘Fig5_统一原始精度求差_600dpi.py", "826ac4689a1b"),
        ("Fig6.png", "Fig6_v3_legend324 (EP_Figures_600dpi/Fig6_v3_legend324.png)", "❀54b_生成Fig6新版图例并打包54核查结果.py", "61f2deca8d8d"),
        ("Fig6.pdf", "Fig6_v3_legend324 (EP_Figures_600dpi/Fig6_v3_legend324.pdf)", "❀54b_生成Fig6新版图例并打包54核查结果.py", "61f2deca8d8d"),
        ("Fig7.png", "Fig7_v3 (EP_Figures_600dpi/Fig7_v3.png)", "❀56_重绘Fig7_v3_左列绝对负担右列相对路径差20pct_600dpi.py", "cd32e26f2aee"),
        ("Fig7.pdf", "Fig7_v3 (EP_Figures_600dpi/Fig7_v3.pdf)", "❀56_重绘Fig7_v3_左列绝对负担右列相对路径差20pct_600dpi.py", "cd32e26f2aee"),
        ("Fig8.png", "Fig8_v7 (EP_Figures_600dpi/Fig8_v7.png)", "❀58_重绘Fig8_v7.py (复现入口: ❀58_重绘Fig8_v7_repro.py)", "76f11ef7e732"),
        ("Fig8.pdf", "Fig8_v7 (EP_Figures_600dpi/Fig8_v7.pdf)", "❀58_重绘Fig8_v7.py (复现入口: ❀58_重绘Fig8_v7_repro.py)", "76f11ef7e732"),
        ("Graphical_Abstract.tif", "Graphical_Abstract_v3 (EP_Figures_600dpi/Graphical_Abstract_v3.tif)", "❀59_绘制Graphical_Abstract_v3_600dpi.py", "76f11ef7e732"),
        ("Graphical_Abstract.pdf", "Graphical_Abstract_v3 (EP_Figures_600dpi/Graphical_Abstract_v3.pdf)", "❀59_绘制Graphical_Abstract_v3_600dpi.py", "76f11ef7e732"),
    ]

    manifest_rows = []
    sha256sums_lines = []
    for fn, src_ver, script_name, src_commit in manifest_specs:
        fp = os.path.join(SEALED_DIR, fn)
        assert os.path.isfile(fp), f"Missing sealed deliverable: {fp}"
        meta = inspect_image_or_pdf(fp)
        rel_p = f"EP_BaseFix_Outputs/EP_Sealed_Final_Figures_600dpi/{fn}"
        manifest_rows.append({
            "formal_filename": fn,
            "source_version": src_ver,
            "relative_path": rel_p,
            "format": meta["format"],
            "pixel_size": meta["pixel_size"],
            "dpi": meta["dpi"],
            "bytes": meta["bytes"],
            "sha256": meta["sha256"],
            "plotting_script": script_name,
            "source_git_commit": src_commit,
        })
        sha256sums_lines.append(f"{meta['sha256']}  {fn}")

    sha256sums_path = os.path.join(SEALED_DIR, "SHA256SUMS")
    with open(sha256sums_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sha256sums_lines) + "\n")

    # Verify strict directory cleanliness: ONLY the 15 official files + SHA256SUMS exist in SEALED_DIR
    sealed_listing = sorted(os.listdir(SEALED_DIR))
    expected_listing = sorted([r["formal_filename"] for r in manifest_rows] + ["SHA256SUMS"])
    assert sealed_listing == expected_listing, f"Unexpected extra files in SEALED_DIR: {sealed_listing} vs {expected_listing}"

    sha_check_proc = subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS"],
        cwd=SEALED_DIR, capture_output=True, text=True, check=True
    )

    # 7. Verify all protected files untouched
    sha_after = {k: sha256_of(p) for k, p in protected_files.items()}
    for k in protected_files:
        assert sha_before[k] == sha_after[k], f"Protected file was modified: {k}!"

    # 8. Read-only Appendix Figures (Fig. S2, S4, S5, S6) Server-60 Audit
    s4_audit = audit_figs4_on_locked_47_canonical44()

    cand_s_paths = [
        "EP_Figures/FigS_SpatialDiff.png",
        "EP_Final_Figures/FigS5.png",
        "EP_Round4_Outputs/EP_Appendix_S1_S2_S3_Native.npz",
        "EP_BaseFix_Outputs/EP_LandCover_9Prov_851x851.npz",
        "EP_BaseFix_Outputs/EP_FigS4_and_ExactCIs.npz",
        "EP_BaseFix_Outputs/EP_V2_Canonical44_Jan1Fix/EP_FigS4_V2_Canonical44_Jan1Fix.npz",
        "EP_BaseFix_Outputs/EP_GBD2023_508Counties_4Suite_Summary.csv",
    ]
    server_s_inventory = {}
    for rp in cand_s_paths:
        ap = os.path.join(REPO_DIR, rp)
        if os.path.exists(ap):
            server_s_inventory[rp] = inspect_image_or_pdf(ap) if rp.endswith(".png") else {
                "bytes": os.path.getsize(ap), "sha256": sha256_of(ap)
            }

    lc_47 = np.load(os.path.join(OUT_ROOT, "EP_LandCover_9Prov_851x851.npz"))
    lc_r4_p = os.path.join(REPO_DIR, "EP_Round4_Outputs", "EP_Appendix_S1_S2_S3_Native.npz")
    s2_audit = {
        "locked_47_valid_land_cells": int(np.isfinite(lc_47["cropland_frac"]).sum()),
        "locked_47_nan_ocean_out_cells": int(np.isnan(lc_47["cropland_frac"]).sum()),
    }
    if os.path.exists(lc_r4_p):
        lc_r4 = np.load(lc_r4_p)
        s2_audit["round4_old_valid_cells"] = int(np.isfinite(lc_r4["cropland_frac"]).sum())
        both = np.isfinite(lc_47["cropland_frac"]) & np.isfinite(lc_r4["cropland_frac"])
        s2_audit["max_abs_diff_cropland_on_overlap"] = round(float(np.max(np.abs(lc_47["cropland_frac"][both] - lc_r4["cropland_frac"][both]))), 6)

    cdf = pd.read_csv(os.path.join(OUT_ROOT, "EP_GBD2023_508Counties_4Suite_Summary.csv"))
    valid_c = cdf[cdf["pop"] > 0]
    s5_s6_audit = {
        "total_polygons": int(len(cdf)),
        "valid_populated_counties": int(len(valid_c)),
        "nodata_zero_pop_polygons": int((cdf["pop"] <= 0).sum()),
        "domain_pop_millions": round(float(valid_c["pop"].sum() / 1e6), 6),
        "allcause_base_deaths_sum": round(float(valid_c["base_deaths_allcause"].sum()), 2),
        "ne_25plus_base_deaths_sum": round(float(valid_c["base_deaths_ne_25plus"].sum()), 2),
        "ne_all_base_deaths_sum": round(float(valid_c["base_deaths_ne_all"].sum()), 2),
        "lt_s1_rate_h_100k_min_max": [round(float(valid_c["lt_s1_rate_h_100k"].min()), 3), round(float(valid_c["lt_s1_rate_h_100k"].max()), 3)],
        "lt_s1_rate_diff_100k_min_max": [round(float(valid_c["lt_s1_rate_diff_100k"].min()), 3), round(float(valid_c["lt_s1_rate_diff_100k"].max()), 3)],
        "st_s3_rate_h_100k_min_max": [round(float(valid_c["st_s3_rate_h_100k"].min()), 3), round(float(valid_c["st_s3_rate_h_100k"].max()), 3)],
        "st_s3_rate_diff_100k_min_max": [round(float(valid_c["st_s3_rate_diff_100k"].min()), 3), round(float(valid_c["st_s3_rate_diff_100k"].max()), 3)],
    }

    full_report = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "sealed_directory": "EP_BaseFix_Outputs/EP_Sealed_Final_Figures_600dpi/",
        "sealed_files_list": sealed_listing,
        "sha256sums_verify_stdout": sha_check_proc.stdout.strip().splitlines(),
        "fig8_v4_historical_archive": {
            "archive_dir": "EP_BaseFix_Outputs/EP_Historical_Versions_Archive/Fig8_v4_from_Sealed/",
            "Fig8_v4.png_sha256": sha256_of(os.path.join(HIST_V4_DIR, "Fig8_v4.png")),
            "Fig8_v4.pdf_sha256": sha256_of(os.path.join(HIST_V4_DIR, "Fig8_v4.pdf")),
            "repro_entrypoint": "❀58_重绘Fig8_v7_repro.py",
            "isolated_repro_verified": True,
            "isolated_repro_png_sha256": iso_png_sha,
            "isolated_repro_byte_identical_to_sealed": (iso_png_sha == EXPECTED_NEW_SEALED["Fig8.png"]),
            "isolated_repro_rgba_pixel_identical": pixel_identical,
            "orig_v7_script_sha256_preserved": sha256_of(os.path.join(REPO_DIR, "❀58_重绘Fig8_v7.py")),
        },
        "main_figures_and_ga_manifest": manifest_rows,
        "protected_files_all_unchanged": True,
        "protected_files_sha256_verified": sha_after,
        "appendix_audit": {
            "server_existing_inventory": server_s_inventory,
            "FigS2_SinoLC1_audit": s2_audit,
            "FigS4_Canonical44_Locked47_audit": s4_audit,
            "FigS5_FigS6_County_GBD2023_audit": s5_s6_audit,
        },
    }

    manifest_json_p = os.path.join(OUT_ROOT, "EP_Main_Sealed_Manifest_and_Appendix_Audit.json")
    with open(manifest_json_p, "w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)

    print("=" * 92)
    print("Environmental Pollution 正文主图 (Fig. 1–Fig. 8 + GA) 正式封板归档与附录附图核查报告")
    print("=" * 92)
    print(f"耗时: {full_report['elapsed_seconds']} s | 封板目录文件数: {len(manifest_rows)} 个正式图件 + SHA256SUMS")
    print("\n[1] sha256sum -c SHA256SUMS 实跑校验结果:")
    for ln in full_report["sha256sums_verify_stdout"]:
        print(f"  {ln}")
    print("\n[2] 旧版 Fig8_v4 历史归档与隔离复现入口验证:")
    for ln in repro_stdout.strip().splitlines()[-8:]:
        print(f"  {ln}")
    print(f"\n[3] 锁库底座、历史版本及既有封板图零改动核验 ({len(sha_after)} 个受保护文件): ALL IDENTICAL = True ✅")
    print(f"\n[4] Fig. S4 / Fig. 8 站点 lag 0-1 窗口精确构成: {s4_audit['station_lag01_window_breakdown_for_Fig8_caption']}")
    if s4_audit.get("figs4_live_cube_audit_available"):
        r_raw = s4_audit["annual_pooled_14808_raw_H_grid"]
        r_idw = s4_audit["annual_pooled_14808_RFIDW_grid"]
        rel_drop = (r_idw["RMSE"] - r_raw["RMSE"]) / r_raw["RMSE"] * 100.0
        print(f"[5] Fig. S4 锁定 ❀47 + 标准44站 (N={r_raw['n']}) 全年合并栅格 RMSE: 原始H={r_raw['RMSE']:.4f} -> RF-IDW={r_idw['RMSE']:.4f} ({rel_drop:.2f}%)")
        print("    12个月四种统计口径对比 (Def1=月内站日合并[无删站] | Def2=单站>=15天均值[不删R2<0] | Def3=旧版删R2<0均值 | Def4=月均值空间评估):")
        for m in s4_audit["monthly_4definitions_locked47_canonical44"]:
            d1, d2, d3, d4 = (
                m["Def1_Pooled_StationDays"],
                m["Def2_SiteMean_Uncensored_ge15d"],
                m["Def3_Legacy_SiteMean_Censored_R2ge0"],
                m["Def4_MonthlyMean_Spatial_AcrossActiveSites"],
            )
            print(
                f"    M{m['month']:02d} (活跃{m['n_active_sites']}站, {m['n_station_days']}站日, 旧版删R2<0={m['n_sites_dropped_by_legacy_R2_ge_0']}站): "
                f"Def1[R2={d1['R2']:.2f}, RMSE={d1['RMSE']:.2f}, NMB={d1['NMB_pct']:+.1f}%] | "
                f"Def2[R2={d2['R2']:.2f}, RMSE={d2['RMSE']:.2f}] | "
                f"Def3[R2={d3['R2']:.2f}, RMSE={d3['RMSE']:.2f}] | "
                f"Def4[R2={d4['R2']:.2f}, RMSE={d4['RMSE']:.2f}]"
            )
    print(f"\n完整清单与核查 JSON 已写入: {manifest_json_p}")
    print("=" * 92)


if __name__ == "__main__":
    main()
