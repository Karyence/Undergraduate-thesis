#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
❀49_锁定GBD2023四套方案归因总账与明细表.py
基于 IHME 官方导出的 GBD 2023 (year = 2021, China, Both sexes) 精确死亡构成数据，
零重推锁定四套长短期非意外归因死亡总账、9 省汇总表、508 区县明细表与 44 站观测基准，
严格完成“504,169 人口栅格 == 省级分层 == 508 区县多边形”三维零误差闭合核验。
"""
import json, math, os, time, warnings
import numpy as np, pandas as pd
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely import wkb

try:
    from shapely import vectorized as shp_vec
    HAS_SV = True
except ImportError:
    HAS_SV = False

warnings.filterwarnings("ignore")

REPO_DIR = "/home/wangzonghan/1" if os.path.exists("/home/wangzonghan/1/EP_BaseFix_Outputs") else os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(REPO_DIR, "EP_BaseFix_Outputs")

def find_file(rel_candidates):
    for rel in rel_candidates:
        p = rel if os.path.isabs(rel) else os.path.join(REPO_DIR, rel)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Missing required input among: {rel_candidates}")

GBD2023_CHINA_2021 = {
    "study_round": "Global Burden of Disease Study 2023 (GBD 2023)",
    "calendar_year": 2021,
    "location": "China (location_id=6)",
    "sex": "Both (sex_id=3)",
    "metric": "Number (metric_id=1)",
    "measure": "Deaths (measure_id=1)",
    "official_citation": (
        "Global Burden of Disease Collaborative Network. Global Burden of Disease Study 2023 "
        "(GBD 2023) Results. Seattle, United States: Institute for Health Metrics and Evaluation "
        "(IHME), 2024. Available from https://vizhub.healthdata.org/gbd-results/."
    ),
    "all_causes_all_ages_22": {
        "val": 9778482.153151562, "upper": 10620525.002975535, "lower": 8939099.514231797
    },
    "injuries_all_ages_22": {
        "val": 544064.6783178167, "upper": 599855.7026149927, "lower": 488844.52572587493
    },
    "all_causes_25plus_157": {
        "val": 9639807.903181361, "upper": 10474007.88259429, "lower": 8808144.331637006
    },
    "injuries_25plus_157": {
        "val": 487780.743801078, "upper": 540200.5171342525, "lower": 436120.7793961051
    },
}

ALL_ALL = GBD2023_CHINA_2021["all_causes_all_ages_22"]["val"]
INJ_ALL = GBD2023_CHINA_2021["injuries_all_ages_22"]["val"]
ALL_25P = GBD2023_CHINA_2021["all_causes_25plus_157"]["val"]
INJ_25P = GBD2023_CHINA_2021["injuries_25plus_157"]["val"]

Q_NE_25PLUS = (ALL_25P - INJ_25P) / ALL_ALL   # 0.9359353517481128
Q_NE_ALL    = (ALL_ALL - INJ_ALL) / ALL_ALL   # 0.9443610296088068

PROV_EN = {
    "上海": "Shanghai", "江苏": "Jiangsu", "浙江": "Zhejiang", "安徽": "Anhui",
    "江西": "Jiangxi", "山东": "Shandong", "福建": "Fujian", "河南": "Henan",
    "湖北": "Hubei", "其他/海岸边缘": "Other/Coastal",
}

def af_lt(c, rr10, c0=5.0):
    return 1.0 - np.exp(-(math.log(rr10) / 10.0) * np.maximum(0.0, c - c0))

def scale_block(unscaled_dict, q):
    out = {}
    for tg, lv_map in unscaled_dict.items():
        out[tg] = {}
        for lv, d in lv_map.items():
            h_key = "domain_H_unscaled" if "domain_H_unscaled" in d else "domain_H"
            d_key = "domain_D_unscaled" if "domain_D_unscaled" in d else "domain_D"
            ph_key = "by_province_H_unscaled" if "by_province_H_unscaled" in d else "by_province_H"
            pd_key = "by_province_D_unscaled" if "by_province_D_unscaled" in d else "by_province_D"
            sh = float(d[h_key]) * q
            sd = float(d[d_key]) * q
            out[tg][lv] = {
                "domain_H": sh,
                "domain_D": sd,
                "domain_H_minus_D": sh - sd,
                "rel_diff_pct": (sh - sd) / sd * 100.0 if sd > 0 else 0.0,
                "by_province_H": {k: float(v) * q for k, v in d[ph_key].items()},
                "by_province_D": {k: float(v) * q for k, v in d[pd_key].items()},
            }
    return out

def compute_44station_benchmarks(csv_path):
    df_st = pd.read_csv(csv_path)
    df_st["date_dt"] = pd.to_datetime(df_st["date"])
    df_st = df_st.sort_values(["site_code", "date_dt"]).reset_index(drop=True)
    df_st["prev_date"] = df_st.groupby("site_code")["date_dt"].shift(1)
    df_st["is_consec"] = (df_st["date_dt"] - df_st["prev_date"]) == pd.Timedelta(days=1)
    for col in ["obs_daily", "pred_hourly_agg", "pred_direct_daily"]:
        pv = df_st.groupby("site_code")[col].shift(1)
        df_st[f"{col}_lag01"] = np.where(df_st["is_consec"], 0.5 * (df_st[col] + pv), df_st[col])
    df_st["regime"] = pd.cut(
        df_st["obs_daily"], bins=[-np.inf, 35.0, 75.0, np.inf], right=False,
        labels=["Clean (<35)", "Moderate (35-75)", "High (>=75)"]
    )
    beta = math.log(1.0041) / 10.0
    sites = sorted(df_st["site_code"].unique())
    for c0 in [0, 15, 75]:
        for tag, col in [("o", "obs_daily_lag01"), ("h", "pred_hourly_agg_lag01"), ("d", "pred_direct_daily_lag01")]:
            ex = np.maximum(df_st[col].values - c0, 0.0)
            df_st[f"e{tag}_{c0}"] = ex
            df_st[f"a{tag}_{c0}"] = 1.0 - np.exp(-beta * ex)
    cols_agg = [f"{p}_{c0}" for c0 in [0, 15, 75] for p in ["eo", "eh", "ed", "ao", "ah", "ad"]]
    grp_mat = df_st.groupby("site_code")[cols_agg].sum().loc[sites].values
    c_i = {c: i for i, c in enumerate(cols_agg)}
    rng = np.random.default_rng(42)
    boot = grp_mat[rng.integers(0, len(sites), size=(1000, len(sites)))].sum(axis=1)

    st_bench = {}
    for c0 in [15, 75, 0]:
        out_c = {}
        for kind, po, ph, pd_c in [("exc", f"eo_{c0}", f"eh_{c0}", f"ed_{c0}"), ("af", f"ao_{c0}", f"ah_{c0}", f"ad_{c0}")]:
            so, sh, sd = float(df_st[po].sum()), float(df_st[ph].sum()), float(df_st[pd_c].sum())
            bo, bh, bd = boot[:, c_i[po]], boot[:, c_i[ph]], boot[:, c_i[pd_c]]
            regs = {}
            for rn in ["Clean (<35)", "Moderate (35-75)", "High (>=75)"]:
                rm = df_st["regime"] == rn
                ro, rh, rd = float(df_st.loc[rm, po].sum()), float(df_st.loc[rm, ph].sum()), float(df_st.loc[rm, pd_c].sum())
                regs[rn] = {"n": int(rm.sum()), "Obs": ro, "H": rh, "D": rd, "H_minus_D": rh - rd, "share_pct": (rh - rd) / (sh - sd) * 100.0}
            rm75 = df_st["regime"] != "High (>=75)"
            ro75, rh75, rd75 = float(df_st.loc[rm75, po].sum()), float(df_st.loc[rm75, ph].sum()), float(df_st.loc[rm75, pd_c].sum())
            regs["Clean_Mod (<75)"] = {"n": int(rm75.sum()), "Obs": ro75, "H": rh75, "D": rd75, "H_minus_D": rh75 - rd75, "share_pct": (rh75 - rd75) / (sh - sd) * 100.0}
            out_c[kind] = {
                "Obs": so, "H": sh, "D": sd,
                "H_vs_Obs_pct": (sh - so) / so * 100.0,
                "H_vs_Obs_pct_CI95": [float(x) for x in np.percentile((bh - bo) / bo * 100.0, [2.5, 97.5])],
                "D_vs_Obs_pct": (sd - so) / so * 100.0,
                "D_vs_Obs_pct_CI95": [float(x) for x in np.percentile((bd - bo) / bo * 100.0, [2.5, 97.5])],
                "H_minus_D": sh - sd,
                "H_minus_D_CI95": [float(x) for x in np.percentile(bh - bd, [2.5, 97.5])],
                "H_minus_D_vs_D_pct": (sh - sd) / sd * 100.0,
                "H_minus_D_vs_D_pct_CI95": [float(x) for x in np.percentile((bh - bd) / bd * 100.0, [2.5, 97.5])],
                "regimes": regs,
            }
        st_bench[f"C0_{c0}"] = out_c

    st_ann = df_st.groupby("site_code").agg(
        n_days=("obs_daily", "count"),
        obs_ann=("obs_daily", "mean"),
        h_ann=("pred_hourly_agg", "mean"),
        d_ann=("pred_direct_daily", "mean"),
    ).reset_index()
    b_lt1 = math.log(1.11) / 10.0
    lt_bench = {}
    for lbl, sdf in [("All_44_Stations", st_ann), ("FullYear_40_Stations_ge300d", st_ann[st_ann["n_days"] >= 300].reset_index(drop=True))]:
        ao = 1.0 - np.exp(-b_lt1 * np.maximum(sdf["obs_ann"].values - 5.0, 0.0))
        ah = 1.0 - np.exp(-b_lt1 * np.maximum(sdf["h_ann"].values - 5.0, 0.0))
        ad = 1.0 - np.exp(-b_lt1 * np.maximum(sdf["d_ann"].values - 5.0, 0.0))
        rng_l = np.random.default_rng(42)
        ib = rng_l.integers(0, len(sdf), size=(1000, len(sdf)))
        bo_m, bh_m, bd_m = ao[ib].mean(axis=1), ah[ib].mean(axis=1), ad[ib].mean(axis=1)
        lt_bench[lbl] = {
            "n_stations": int(len(sdf)),
            "Obs_AF_pct": float(ao.mean() * 100.0),
            "H_AF_pct": float(ah.mean() * 100.0),
            "D_AF_pct": float(ad.mean() * 100.0),
            "H_vs_Obs_rel_pct": float((ah.mean() - ao.mean()) / ao.mean() * 100.0),
            "H_vs_Obs_rel_CI95": [float(x) for x in np.percentile((bh_m - bo_m) / bo_m * 100.0, [2.5, 97.5])],
            "D_vs_Obs_rel_pct": float((ad.mean() - ao.mean()) / ao.mean() * 100.0),
            "D_vs_Obs_rel_CI95": [float(x) for x in np.percentile((bd_m - bo_m) / bo_m * 100.0, [2.5, 97.5])],
            "H_minus_D_rel_pct": float((ah.mean() - ad.mean()) / ad.mean() * 100.0),
            "H_minus_D_rel_CI95": [float(x) for x in np.percentile((bh_m - bd_m) / bd_m * 100.0, [2.5, 97.5])],
        }
    return {"LongTerm_Suite1_Annual_AF": lt_bench, "ShortTerm_Suite3_Lag01_SumAF": st_bench}

def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    npz_path = find_file([
        "EP_BaseFix_Outputs/EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz",
        "basefix_pulled/EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz",
    ])
    rep48_path = find_file([
        "EP_BaseFix_Outputs/EP_FigS4_and_ExactCIs_Report.json",
        "basefix_pulled/EP_FigS4_and_ExactCIs_Report.json",
    ])
    gis_path = find_file([
        "EP_Round4_Outputs/EP_Round4_Clipped_GIS.json",
        "round4_pulled/EP_Round4_Clipped_GIS.json",
    ])

    npz = np.load(npz_path, allow_pickle=True)
    rep48 = json.load(open(rep48_path, "r", encoding="utf-8"))
    gis = json.load(open(gis_path, "r", encoding="utf-8"))

    lons = npz["lon"].astype(np.float64)
    lats = npz["lat"].astype(np.float64)
    pop = npz["pop_conserved"].astype(np.float64)
    pcode = npz["prov_code"].astype(np.int32)
    porder = [str(x) for x in npz["prov_order"]]
    mr = npz["mort_rate"].astype(np.float64)
    mh = npz["mean_h"].astype(np.float64)
    md = npz["mean_d"].astype(np.float64)
    e75h = npz["exc75_h"].astype(np.float64)
    e75d = npz["exc75_d"].astype(np.float64)
    pmk = pop > 0

    ab_raw = pop * mr
    db_raw = pop * mr / 365.0

    pix_s1_h = ab_raw * Q_NE_25PLUS * af_lt(mh, 1.11, 5.0)
    pix_s1_d = ab_raw * Q_NE_25PLUS * af_lt(md, 1.11, 5.0)
    pix_s2_h = ab_raw * Q_NE_25PLUS * af_lt(mh, 1.08, 5.0)
    pix_s2_d = ab_raw * Q_NE_25PLUS * af_lt(md, 1.08, 5.0)

    pix_s3_15_h = db_raw * Q_NE_ALL * npz["sum_af_s3_15_mid_h"].astype(np.float64)
    pix_s3_15_d = db_raw * Q_NE_ALL * npz["sum_af_s3_15_mid_d"].astype(np.float64)
    pix_s3_75_h = db_raw * Q_NE_ALL * npz["sum_af_s3_75_mid_h"].astype(np.float64)
    pix_s3_75_d = db_raw * Q_NE_ALL * npz["sum_af_s3_75_mid_d"].astype(np.float64)
    pix_s4_15_h = db_raw * Q_NE_ALL * npz["sum_af_s4_15_mid_h"].astype(np.float64)
    pix_s4_15_d = db_raw * Q_NE_ALL * npz["sum_af_s4_15_mid_d"].astype(np.float64)

    by_gb = {}
    for it in gis["中国_县.shp"]:
        gb = it["a"].get("gb", "")
        nm = it["a"].get("name", "")
        by_gb.setdefault((gb, nm), []).append(wkb.loads(bytes.fromhex(it["w"])))
    crecs = []
    for (gb, nm), gs in by_gb.items():
        u = unary_union(gs)
        if not u.is_empty:
            crecs.append({"gb": str(gb), "name": str(nm), "geom": u})
    assert len(crecs) == 508, f"Expected 508 counties, got {len(crecs)}"

    cidx = np.full(len(lons), -1, dtype=np.int32)
    vpos = np.where(pmk)[0]
    vx, vy = lons[vpos], lats[vpos]
    mt = np.zeros(len(vpos), dtype=bool)
    for cid, rec in enumerate(crecs):
        g = rec["geom"]
        x0, y0, x1, y1 = g.bounds
        cd = np.where((~mt) & (vx >= x0) & (vx <= x1) & (vy >= y0) & (vy <= y1))[0]
        if len(cd) == 0:
            continue
        if HAS_SV:
            ins = shp_vec.contains(g, vx[cd], vy[cd])
        else:
            pg = prep(g)
            ins = np.array([pg.contains(Point(x, y)) for x, y in zip(vx[cd], vy[cd])], dtype=bool)
        ht = cd[ins]
        if len(ht) > 0:
            cidx[vpos[ht]] = cid
            mt[ht] = True

    unm = np.where(~mt)[0]
    if len(unm) > 0:
        bbs = np.array([r["geom"].bounds for r in crecs])
        for u in unm:
            px, py = float(vx[u]), float(vy[u])
            pt = Point(px, py)
            dx = np.maximum(0.0, np.maximum(bbs[:, 0] - px, px - bbs[:, 2]))
            dy = np.maximum(0.0, np.maximum(bbs[:, 1] - py, py - bbs[:, 3]))
            topk = np.argsort(dx * dx + dy * dy)[:15]
            cidx[vpos[u]] = int(min(topk, key=lambda c: crecs[int(c)]["geom"].distance(pt)))
    assert np.all(cidx[pmk] >= 0)

    county_rows = []
    for cid, rec in enumerate(crecs):
        m = (cidx == cid) & pmk
        n_pix = int(m.sum())
        cp = float(pop[m].sum())
        b_all = float(ab_raw[m].sum())
        s1h, s1d = float(pix_s1_h[m].sum()), float(pix_s1_d[m].sum())
        s2h, s2d = float(pix_s2_h[m].sum()), float(pix_s2_d[m].sum())
        s3h, s3d = float(pix_s3_15_h[m].sum()), float(pix_s3_15_d[m].sum())
        s4h, s4d = float(pix_s4_15_h[m].sum()), float(pix_s4_15_d[m].sum())
        if n_pix > 0:
            vc, cc = np.unique(pcode[m], return_counts=True)
            pzh = porder[int(vc[np.argmax(cc)])]
        else:
            pzh = ""
        county_rows.append({
            "cid": cid, "gb": rec["gb"], "name": rec["name"],
            "prov_zh": pzh, "prov_en": PROV_EN.get(pzh, pzh),
            "n_pix": n_pix, "pop": cp,
            "base_deaths_allcause": b_all,
            "base_deaths_ne_25plus": b_all * Q_NE_25PLUS,
            "base_deaths_ne_all": b_all * Q_NE_ALL,
            "pwe_h": float((pop[m] * mh[m]).sum() / cp) if cp > 0 else np.nan,
            "pwe_d": float((pop[m] * md[m]).sum() / cp) if cp > 0 else np.nan,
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
    cdf = pd.DataFrame(county_rows)

    lt_scaled = scale_block(rep48["LongTerm_Annual_Unscaled_q1"], Q_NE_25PLUS)
    st_ann_scaled = scale_block(rep48["ShortTerm_Annual_Unscaled_q1"], Q_NE_ALL)
    q_old_48 = float(rep48["Q_NE_ALL_GBD2021"])
    st_win_unscaled = scale_block(rep48["ShortTerm_Winter_Scaled_qNEall"], 1.0 / q_old_48)
    st_win_scaled = scale_block(st_win_unscaled, Q_NE_ALL)

    prov_rows = []
    for pi, pzh in enumerate(porder):
        m = (pcode == pi) & pmk
        if not np.any(m):
            continue
        cp = float(pop[m].sum())
        pen = PROV_EN[pzh]
        prov_rows.append({
            "prov_zh": pzh, "prov_en": pen,
            "n_pop_cells": int(m.sum()),
            "pop_millions": cp / 1e6,
            "crude_mort_permille": float(mr[m][0] * 1000.0),
            "base_deaths_allcause": float(ab_raw[m].sum()),
            "base_deaths_ne_25plus": float(ab_raw[m].sum() * Q_NE_25PLUS),
            "base_deaths_ne_all": float(ab_raw[m].sum() * Q_NE_ALL),
            "pwe_ann_h": float((pop[m] * mh[m]).sum() / cp),
            "pwe_ann_d": float((pop[m] * md[m]).sum() / cp),
            "pwe_ann_diff": float((pop[m] * (mh[m] - md[m])).sum() / cp),
            "pwe_ann_rel_pct": float((pop[m] * (mh[m] - md[m])).sum() / (pop[m] * md[m]).sum() * 100.0),
            "exc75_h": float((pop[m] * e75h[m]).sum() / cp),
            "exc75_d": float((pop[m] * e75d[m]).sum() / cp),
            "exc75_rel_pct": float((pop[m] * (e75h[m] - e75d[m])).sum() / (pop[m] * e75d[m]).sum() * 100.0),
            "lt_s1_h": float(pix_s1_h[m].sum()),
            "lt_s1_h_low": lt_scaled["s1_c0_5"]["low"]["by_province_H"][pzh],
            "lt_s1_h_high": lt_scaled["s1_c0_5"]["high"]["by_province_H"][pzh],
            "lt_s1_d": float(pix_s1_d[m].sum()),
            "lt_s1_d_low": lt_scaled["s1_c0_5"]["low"]["by_province_D"][pzh],
            "lt_s1_d_high": lt_scaled["s1_c0_5"]["high"]["by_province_D"][pzh],
            "lt_s1_diff": float((pix_s1_h[m] - pix_s1_d[m]).sum()),
            "lt_s1_diff_low": lt_scaled["s1_c0_5"]["low"]["by_province_H"][pzh] - lt_scaled["s1_c0_5"]["low"]["by_province_D"][pzh],
            "lt_s1_diff_high": lt_scaled["s1_c0_5"]["high"]["by_province_H"][pzh] - lt_scaled["s1_c0_5"]["high"]["by_province_D"][pzh],
            "lt_s1_rel_pct": float((pix_s1_h[m] - pix_s1_d[m]).sum() / pix_s1_d[m].sum() * 100.0),
            "lt_s2_h": float(pix_s2_h[m].sum()),
            "lt_s2_h_low": lt_scaled["s2_c0_5"]["low"]["by_province_H"][pzh],
            "lt_s2_h_high": lt_scaled["s2_c0_5"]["high"]["by_province_H"][pzh],
            "lt_s2_d": float(pix_s2_d[m].sum()),
            "lt_s2_d_low": lt_scaled["s2_c0_5"]["low"]["by_province_D"][pzh],
            "lt_s2_d_high": lt_scaled["s2_c0_5"]["high"]["by_province_D"][pzh],
            "lt_s2_diff": float((pix_s2_h[m] - pix_s2_d[m]).sum()),
            "lt_s2_rel_pct": float((pix_s2_h[m] - pix_s2_d[m]).sum() / pix_s2_d[m].sum() * 100.0),
            "st_s3_15_h": float(pix_s3_15_h[m].sum()),
            "st_s3_15_h_low": st_ann_scaled["s3_c0_15"]["low"]["by_province_H"][pzh],
            "st_s3_15_h_high": st_ann_scaled["s3_c0_15"]["high"]["by_province_H"][pzh],
            "st_s3_15_d": float(pix_s3_15_d[m].sum()),
            "st_s3_15_d_low": st_ann_scaled["s3_c0_15"]["low"]["by_province_D"][pzh],
            "st_s3_15_d_high": st_ann_scaled["s3_c0_15"]["high"]["by_province_D"][pzh],
            "st_s3_15_diff": float((pix_s3_15_h[m] - pix_s3_15_d[m]).sum()),
            "st_s3_15_diff_low": st_ann_scaled["s3_c0_15"]["low"]["by_province_H"][pzh] - st_ann_scaled["s3_c0_15"]["low"]["by_province_D"][pzh],
            "st_s3_15_diff_high": st_ann_scaled["s3_c0_15"]["high"]["by_province_H"][pzh] - st_ann_scaled["s3_c0_15"]["high"]["by_province_D"][pzh],
            "st_s3_15_rel_pct": float((pix_s3_15_h[m] - pix_s3_15_d[m]).sum() / pix_s3_15_d[m].sum() * 100.0),
            "st_s3_75_h": float(pix_s3_75_h[m].sum()),
            "st_s3_75_d": float(pix_s3_75_d[m].sum()),
            "st_s3_75_diff": float((pix_s3_75_h[m] - pix_s3_75_d[m]).sum()),
            "st_s4_15_h": float(pix_s4_15_h[m].sum()),
            "st_s4_15_h_low": st_ann_scaled["s4_c0_15"]["low"]["by_province_H"][pzh],
            "st_s4_15_h_high": st_ann_scaled["s4_c0_15"]["high"]["by_province_H"][pzh],
            "st_s4_15_d": float(pix_s4_15_d[m].sum()),
            "st_s4_15_d_low": st_ann_scaled["s4_c0_15"]["low"]["by_province_D"][pzh],
            "st_s4_15_d_high": st_ann_scaled["s4_c0_15"]["high"]["by_province_D"][pzh],
            "st_s4_15_diff": float((pix_s4_15_h[m] - pix_s4_15_d[m]).sum()),
            "st_s4_15_rel_pct": float((pix_s4_15_h[m] - pix_s4_15_d[m]).sum() / pix_s4_15_d[m].sum() * 100.0),
        })
    pdf_prov = pd.DataFrame(prov_rows)

    for lbl, parr, ccol, pcol, jval in [
        ("Pop", pop, "pop", None, None),
        ("LT_Suite1_H", pix_s1_h, "lt_s1_h", "lt_s1_h", lt_scaled["s1_c0_5"]["mid"]["domain_H"]),
        ("LT_Suite1_D", pix_s1_d, "lt_s1_d", "lt_s1_d", lt_scaled["s1_c0_5"]["mid"]["domain_D"]),
        ("LT_Suite2_H", pix_s2_h, "lt_s2_h", "lt_s2_h", lt_scaled["s2_c0_5"]["mid"]["domain_H"]),
        ("ST_Suite3_15_H", pix_s3_15_h, "st_s3_h", "st_s3_15_h", st_ann_scaled["s3_c0_15"]["mid"]["domain_H"]),
        ("ST_Suite3_15_D", pix_s3_15_d, "st_s3_d", "st_s3_15_d", st_ann_scaled["s3_c0_15"]["mid"]["domain_D"]),
        ("ST_Suite4_15_H", pix_s4_15_h, "st_s4_h", "st_s4_15_h", st_ann_scaled["s4_c0_15"]["mid"]["domain_H"]),
    ]:
        vp = float(parr[pmk].sum())
        vc = float(cdf[ccol].sum())
        assert abs(vp - vc) < 1e-2, f"County closure mismatch on {lbl}: {vp} vs {vc}"
        if pcol is not None:
            vpr = float(pdf_prov[pcol].sum())
            assert abs(vp - vpr) < 1e-2, f"Province closure mismatch on {lbl}: {vp} vs {vpr}"
        if jval is not None:
            assert abs(vp - jval) < 0.5, f"Report48 closure mismatch on {lbl}: {vp} vs {jval}"

    m_s3 = npz["monthly_deaths_raw_s3_15"].astype(np.float64) * Q_NE_ALL
    monthly_s3 = []
    for mi in range(12):
        mh_m, md_m = float(m_s3[mi, 0, :].sum()), float(m_s3[mi, 1, :].sum())
        monthly_s3.append({
            "month": mi + 1, "H": mh_m, "D": md_m,
            "H_minus_D": mh_m - md_m,
            "rel_pct": (mh_m - md_m) / md_m * 100.0 if md_m > 0 else 0.0,
        })

    st44_bench = None
    for cand in ["EP_Fig1_Fig4_Stats/EP_44Stations_Daily_Scatter_14808.csv", "ep_final_figs/EP_44Stations_Daily_Scatter_14808.csv"]:
        p_st = os.path.join(REPO_DIR, cand)
        if os.path.exists(p_st):
            st44_bench = compute_44station_benchmarks(p_st)
            break

    pop_cnts = cdf[cdf["pop"] > 0]
    final_rep = {
        "Generated_At": time.strftime("%Y-%m-%d %H:%M:%S"),
        "Elapsed_Seconds": round(time.time() - t0, 2),
        "GBD2023_Baseline_Provenance": GBD2023_CHINA_2021,
        "Q_NE_25PLUS_LongTerm": Q_NE_25PLUS,
        "Q_NE_ALL_ShortTerm": Q_NE_ALL,
        "Domain_Population_Millions": float(pop[pmk].sum() / 1e6),
        "Populated_Pixels": int(pmk.sum()),
        "Total_Counties": int(len(cdf)),
        "Populated_Counties": int(len(pop_cnts)),
        "Counties_H_gt_D_LT_Suite1": int((pop_cnts["lt_s1_diff"] > 0).sum()),
        "Counties_H_gt_D_ST_Suite3": int((pop_cnts["st_s3_diff"] > 0).sum()),
        "LongTerm_Annual_Scaled_qNE25plus": lt_scaled,
        "ShortTerm_Annual_Scaled_qNEall": st_ann_scaled,
        "ShortTerm_Winter_Scaled_qNEall": st_win_scaled,
        "Monthly_ShortTerm_Suite3_C0_15": monthly_s3,
        "Station_44_GroundTruth_Benchmarks": st44_bench,
    }

    out_json = os.path.join(OUT_DIR, "EP_GBD2023_4Suite_Final_Report.json")
    out_prov = os.path.join(OUT_DIR, "EP_GBD2023_Provincial_4Suite_Summary.csv")
    out_cnty = os.path.join(OUT_DIR, "EP_GBD2023_508Counties_4Suite_Summary.csv")
    out_cite = os.path.join(OUT_DIR, "IHME_GBD_2023_citation.txt")
    json.dump(final_rep, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    pdf_prov.to_csv(out_prov, index=False, encoding="utf-8-sig")
    cdf.to_csv(out_cnty, index=False, encoding="utf-8-sig")
    with open(out_cite, "w", encoding="utf-8") as fc:
        fc.write(GBD2023_CHINA_2021["official_citation"] + "\n")

    s1 = lt_scaled["s1_c0_5"]["mid"]; s1_l = lt_scaled["s1_c0_5"]["low"]; s1_h = lt_scaled["s1_c0_5"]["high"]
    s2 = lt_scaled["s2_c0_5"]["mid"]
    s3 = st_ann_scaled["s3_c0_15"]["mid"]; s3_l = st_ann_scaled["s3_c0_15"]["low"]; s3_h = st_ann_scaled["s3_c0_15"]["high"]
    s4 = st_ann_scaled["s4_c0_15"]["mid"]
    print(f"✅ 49_GBD2023_SEALED ({time.time()-t0:.2f}s) | 3-Way Closure Verified (504,169 px == 10 strata == 508 counties)")
    print(f"   q_NE,25+ = {Q_NE_25PLUS:.8f} | q_NE,all = {Q_NE_ALL:.8f}")
    print(f"   [Suite 1 LT China-PAR C0=5] H={s1['domain_H']:,.0f} ({s1_l['domain_H']:,.0f}-{s1_h['domain_H']:,.0f}), D={s1['domain_D']:,.0f} ({s1_l['domain_D']:,.0f}-{s1_h['domain_D']:,.0f}), H-D={s1['domain_H_minus_D']:+,.0f} ({s1_l['domain_H_minus_D']:+,.0f} to {s1_h['domain_H_minus_D']:+,.0f}, {s1['rel_diff_pct']:+.2f}%)")
    print(f"   [Suite 2 LT WHO      C0=5] H={s2['domain_H']:,.0f}, D={s2['domain_D']:,.0f}, H-D={s2['domain_H_minus_D']:+,.0f} ({s2['rel_diff_pct']:+.2f}%)")
    print(f"   [Suite 3 ST MCC272  C0=15] H={s3['domain_H']:,.0f} ({s3_l['domain_H']:,.0f}-{s3_h['domain_H']:,.0f}), D={s3['domain_D']:,.0f} ({s3_l['domain_D']:,.0f}-{s3_h['domain_D']:,.0f}), H-D={s3['domain_H_minus_D']:+,.0f} ({s3_l['domain_H_minus_D']:+,.0f} to {s3_h['domain_H_minus_D']:+,.0f}, {s3['rel_diff_pct']:+.2f}%)")
    print(f"   [Suite 4 ST Chen17  C0=15] H={s4['domain_H']:,.0f}, D={s4['domain_D']:,.0f}, H-D={s4['domain_H_minus_D']:+,.0f} ({s4['rel_diff_pct']:+.2f}%)")

if __name__ == "__main__":
    main()
