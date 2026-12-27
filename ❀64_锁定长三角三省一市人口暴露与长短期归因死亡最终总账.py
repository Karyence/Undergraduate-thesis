#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json, math, os, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from shapely import wkb
from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep

try:
    from shapely import prepare as shp_prepare, contains_xy as shp_contains_xy
except ImportError:
    shp_prepare, shp_contains_xy = None, None

try:
    from shapely import vectorized as shp_vec
    HAS_SV = True
except ImportError:
    HAS_SV = False

warnings.filterwarnings("ignore")

REPO_DIR = Path("/home/wangzonghan/1") if Path("/home/wangzonghan/1/EP_BaseFix_Outputs").exists() else Path.cwd()
OUT_DIR = REPO_DIR / "EP_BaseFix_Outputs" / "EP_YRD4_Final_Locked_Ledger"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_file(cands, required=True):
    for rel in cands:
        p = Path(rel) if os.path.isabs(rel) else (REPO_DIR / rel)
        if p.exists():
            return p
    if required:
        raise FileNotFoundError(f"Missing input among: {cands}")
    return None


Q_NE_ALL_2023 = (10660792.111214122 - 532886.3421955359) / 10660792.111214122
Q_NE_20PLUS_2023 = ((10660792.111214122 - 110605.12603363855) - (532886.3421955359 - 40192.41157977911)) / 10660792.111214122

YRD_PROVS = ["上海", "江苏", "浙江", "安徽"]
PROV_EN = {"上海": "Shanghai", "江苏": "Jiangsu", "浙江": "Zhejiang", "安徽": "Anhui"}
GB2_TO_PROV = {"31": "上海", "32": "江苏", "33": "浙江", "34": "安徽"}
CRUDE_MORT_2025 = {"上海": 661.0e-5, "江苏": 780.0e-5, "浙江": 654.0e-5, "安徽": 867.0e-5}
SHARE_20PLUS_2025 = {"上海": 0.878150, "江苏": 0.824950, "浙江": 0.838830, "安徽": 0.775880}
RATE_SENIOR_GBD2016 = 849.87e-5


def af_lt(conc, rr10, c0):
    return -np.expm1(-(math.log(rr10) / 10.0) * np.maximum(conc - c0, 0.0))


def main():
    t0 = time.time()
    print("=== 锁定长三角三省一市 (沪苏浙皖 305 区县) 人口暴露与长短期归因死亡最终总账 ===", flush=True)

    npz_path = find_file(["EP_BaseFix_Outputs/EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz", "basefix_pulled/EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz"])
    gis_path = find_file(["EP_Round4_Outputs/EP_Round4_Clipped_GIS.json", "round4_pulled/EP_Round4_Clipped_GIS.json"])
    st_path = find_file(["EP_Fig1_Fig4_Stats/EP_44Stations_Daily_Scatter_14808.csv", "ep_final_figs/EP_44Stations_Daily_Scatter_14808.csv"], required=False)

    npz = np.load(npz_path, allow_pickle=True)
    gis = json.loads(gis_path.read_text(encoding="utf-8"))

    lons, lats = npz["lon"].astype(np.float64), npz["lat"].astype(np.float64)
    pop, dens = npz["pop_conserved"].astype(np.float64), npz["pop_density_km2"].astype(np.float64)
    mh, md = npz["mean_h"].astype(np.float64), npz["mean_d"].astype(np.float64)
    wh, wd = npz["win_h"].astype(np.float64), npz["win_d"].astype(np.float64)
    e75h, e75d = npz["exc75_h"].astype(np.float64), npz["exc75_d"].astype(np.float64)
    pmk = pop > 0

    by_gb = {}
    for it in gis["中国_县.shp"]:
        by_gb.setdefault((str(it["a"].get("gb", "")), str(it["a"].get("name", ""))), []).append(wkb.loads(bytes.fromhex(it["w"])))
    crecs = [{"gb": g, "name": n, "prov_gb2": g[3:5], "geom": unary_union(gs)} for (g, n), gs in by_gb.items()]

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
        elif shp_prepare is not None and shp_contains_xy is not None:
            shp_prepare(g)
            ins = shp_contains_xy(g, vx[cd], vy[cd])
        else:
            pg = prep(g)
            ins = np.array([pg.contains(Point(x, y)) for x, y in zip(vx[cd], vy[cd])], dtype=bool)
        ht = cd[ins]
        if len(ht) > 0:
            cidx[vpos[ht]] = cid
            mt[ht] = True

    bbs = np.array([r["geom"].bounds for r in crecs])
    for u in np.where(~mt)[0]:
        px, py = float(vx[u]), float(vy[u])
        pt = Point(px, py)
        dx = np.maximum(0.0, np.maximum(bbs[:, 0] - px, px - bbs[:, 2]))
        dy = np.maximum(0.0, np.maximum(bbs[:, 1] - py, py - bbs[:, 3]))
        topk = np.argsort(dx * dx + dy * dy)[:15]
        cidx[vpos[u]] = int(min(topk, key=lambda c: crecs[int(c)]["geom"].distance(pt)))

    pix_prov = np.array([GB2_TO_PROV.get(crecs[c]["prov_gb2"], "") if c >= 0 else "" for c in cidx])
    m_yrd = pmk & np.isin(pix_prov, YRD_PROVS)
    ab_all = pop * np.array([CRUDE_MORT_2025.get(p, 0.0) for p in pix_prov])
    ab_ne_20p, ab_ne_all = ab_all * Q_NE_20PLUS_2023, ab_all * Q_NE_ALL_2023
    db_ne_all = ab_ne_all / 365.0
    pop20_pix = pop * np.array([SHARE_20PLUS_2025.get(p, 0.0) for p in pix_prov])
    print(f"[1/4] 空间归属完成 ({time.time()-t0:.2f}s): 305/305 区县 | {int(m_yrd.sum()):,} 栅格 | 总人口 {pop[m_yrd].sum():,.2f}", flush=True)

    ly, ay, py, dy = lons[m_yrd], lats[m_yrd], pop[m_yrd], dens[m_yrd]
    hy, dmy, why, wdy, ehy, edy = mh[m_yrd], md[m_yrd], wh[m_yrd], wd[m_yrd], e75h[m_yrd], e75d[m_yrd]

    def exp_row(mk, lbl):
        p = py[mk]; ps = float(p.sum())
        ph, pd_ = float((p * hy[mk]).sum() / ps), float((p * dmy[mk]).sum() / ps)
        w1, w2 = float((p * why[mk]).sum() / ps), float((p * wdy[mk]).sum() / ps)
        x1, x2 = float((p * ehy[mk]).sum() / ps), float((p * edy[mk]).sum() / ps)
        return {
            "group": lbl, "n_cells": int(mk.sum()), "pop_millions": ps / 1e6, "pop_share_pct": ps / float(py.sum()) * 100.0,
            "area_mean_H": float(hy[mk].mean()), "area_mean_D": float(dmy[mk].mean()),
            "annual_PWE_H": ph, "annual_PWE_D": pd_, "annual_PWE_diff": ph - pd_, "annual_PWE_rel_pct": (ph - pd_) / pd_ * 100.0,
            "winter_PWE_H": w1, "winter_PWE_D": w2, "winter_PWE_diff": w1 - w2,
            "pop_weighted_exc75_days_H": x1, "pop_weighted_exc75_days_D": x2,
            "pop_weighted_exc75_days_diff": x1 - x2, "pop_weighted_exc75_rel_pct": (x1 - x2) / x2 * 100.0 if x2 > 0 else 0.0,
        }

    erows = [exp_row(np.ones(len(py), dtype=bool), "YRD4_All_Populated_Cells")]
    qs = np.quantile(dy, np.linspace(0, 1, 11)); qs[0], qs[-1] = -np.inf, np.inf
    for i in range(10):
        erows.append(exp_row((dy > qs[i]) & (dy <= qs[i + 1]), f"POP_Decile_{i + 1:02d}"))

    coords_csv = OUT_DIR / "EP_298Stations_Coords.csv"
    pq_path = Path("/home/wangzonghan/bisheshuju/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet")
    sinfo = pd.read_csv(coords_csv) if coords_csv.exists() else (
        pd.read_parquet(pq_path, columns=["site_code", "lon", "lat"]).drop_duplicates().sort_values("site_code").reset_index(drop=True)
        if pq_path.exists() else None
    )
    if sinfo is not None and not coords_csv.exists():
        sinfo.to_csv(coords_csv, index=False)
    if sinfo is not None and len(sinfo) > 0:
        cs = math.cos(math.radians(float(ay.mean())))
        dk, _ = cKDTree(np.column_stack([sinfo["lon"] * 111.32 * cs, sinfo["lat"] * 110.57])).query(np.column_stack([ly * 111.32 * cs, ay * 110.57]), k=1)
        for lbl, lo_k, hi_k in [("Dist_0_5km", 0.0, 5.0), ("Dist_5_10km", 5.0, 10.0), ("Dist_10_25km", 10.0, 25.0), ("Dist_gt25km", 25.0, np.inf)]:
            mk = (dk >= lo_k) & (dk < hi_k) if lo_k == 0 else (dk > lo_k) & (dk <= hi_k)
            if np.any(mk):
                erows.append(exp_row(mk, lbl))
    df_exp = pd.DataFrame(erows)
    df_exp.to_csv(OUT_DIR / "1_EP_YRD4_Exposure_PWE_Deciles_Dist.csv", index=False, encoding="utf-8-sig")

    suite_defs = []
    for c0 in (5.0, 2.4, 0.0):
        suite_defs.append((f"LT_Suite1_Burnett_RR1064_C0_{c0}", "LongTerm_Primary_2025Communique_NE20plus", c0,
                           [ab_ne_20p * af_lt(mh, r, c0) for r in (1.017, 1.064, 1.115)],
                           [ab_ne_20p * af_lt(md, r, c0) for r in (1.017, 1.064, 1.115)]))
    suite_defs.append(("LT_Suite2_ChenHoek_RR1080_C0_5.0", "LongTerm_Sensitivity_2025Communique_NE20plus", 5.0,
                       [ab_ne_20p * af_lt(mh, r, 5.0) for r in (1.06, 1.08, 1.09)],
                       [ab_ne_20p * af_lt(md, r, 5.0) for r in (1.06, 1.08, 1.09)]))
    for c0 in (5.0, 2.4, 0.0):
        suite_defs.append((f"LT_SeniorRef_Fixed849p87_RR1064_C0_{c0}", "LongTerm_SeniorBenchmark_GBD2016FixedRate", c0,
                           [pop20_pix * RATE_SENIOR_GBD2016 * af_lt(mh, r, c0) for r in (1.017, 1.064, 1.115)],
                           [pop20_pix * RATE_SENIOR_GBD2016 * af_lt(md, r, c0) for r in (1.017, 1.064, 1.115)]))
    for sc, cat, c0, pfx in [
        ("ST_Suite3_Liu2019_ER041_C0_15", "ShortTerm_Primary_Lag01_NEall", 15.0, "s3_15"),
        ("ST_Suite3_Liu2019_ER041_C0_75", "ShortTerm_ClassII_Lag01_NEall", 75.0, "s3_75"),
        ("ST_Suite4_Chen2017_ER022_C0_15", "ShortTerm_Sensitivity_Lag01_NEall", 15.0, "s4_15"),
    ]:
        suite_defs.append((sc, cat, c0,
                           [db_ne_all * npz[f"sum_af_{pfx}_{lv}_h"].astype(np.float64) for lv in ("low", "mid", "high")],
                           [db_ne_all * npz[f"sum_af_{pfx}_{lv}_d"].astype(np.float64) for lv in ("low", "mid", "high")]))
    r_lo, r_hi = math.log(1.0032) / math.log(1.0041), math.log(1.0050) / math.log(1.0041)
    s0h, s0d = db_ne_all * npz["sum_af_s3_0_mid_h"].astype(np.float64), db_ne_all * npz["sum_af_s3_0_mid_d"].astype(np.float64)
    suite_defs.append(("ST_Suite3_Liu2019_ER041_C0_0", "ShortTerm_ZeroThreshold_Lag01_NEall", 0.0, [s0h * r_lo, s0h, s0h * r_hi], [s0d * r_lo, s0d, s0d * r_hi]))

    mrows = []
    for s_code, s_cat, c0, ah, ad in suite_defs:
        for reg in [*YRD_PROVS, "长三角三省一市合计"]:
            mk = m_yrd if reg == "长三角三省一市合计" else (m_yrd & (pix_prov == reg))
            hl, hm, hh = [float(a[mk].sum()) for a in ah]; dl, dm, dh = [float(a[mk].sum()) for a in ad]
            mrows.append({
                "suite_code": s_code, "category": s_cat, "region": reg, "c0_ugm3": c0, "n_cells": int(mk.sum()),
                "pop_all_ages": float(pop[mk].sum()), "pop_20plus_est": float(pop20_pix[mk].sum()),
                "annual_PWE_H": float((pop[mk] * mh[mk]).sum() / pop[mk].sum()), "annual_PWE_D": float((pop[mk] * md[mk]).sum() / pop[mk].sum()),
                "H_mid": hm, "H_low": hl, "H_high": hh, "D_mid": dm, "D_low": dl, "D_high": dh,
                "H_minus_D_mid": hm - dm, "H_minus_D_low": hl - dl, "H_minus_D_high": hh - dh,
                "rel_diff_pct": (hm - dm) / dm * 100.0 if dm > 0 else 0.0,
            })
    df_master = pd.DataFrame(mrows)
    df_master.to_csv(OUT_DIR / "2_EP_YRD4_Provincial_HIA_MasterTable.csv", index=False, encoding="utf-8-sig")

    pix_lt1_h, pix_lt1_d = suite_defs[0][3][1], suite_defs[0][4][1]
    pix_st3_h, pix_st3_d = suite_defs[7][3][1], suite_defs[7][4][1]
    crows = []
    for cid, rec in enumerate(crecs):
        pzh = GB2_TO_PROV.get(rec["prov_gb2"], "")
        if pzh not in YRD_PROVS:
            continue
        mk = (cidx == cid) & m_yrd; cp = float(pop[mk].sum())
        lth, ltd = float(pix_lt1_h[mk].sum()), float(pix_lt1_d[mk].sum())
        sth, std = float(pix_st3_h[mk].sum()), float(pix_st3_d[mk].sum())
        crows.append({
            "cid": cid, "gb": rec["gb"], "name": rec["name"], "prov_zh": pzh, "prov_en": PROV_EN[pzh],
            "n_pix": int(mk.sum()), "pop": cp, "base_deaths_allcause": float(ab_all[mk].sum()),
            "base_deaths_ne_20plus": float(ab_ne_20p[mk].sum()), "base_deaths_ne_all": float(ab_ne_all[mk].sum()),
            "pwe_h": float((pop[mk] * mh[mk]).sum() / cp), "pwe_d": float((pop[mk] * md[mk]).sum() / cp),
            "lt_s1_c0_5_h": lth, "lt_s1_c0_5_d": ltd, "lt_s1_c0_5_diff": lth - ltd, "lt_s1_c0_5_rel_pct": (lth - ltd) / ltd * 100.0,
            "lt_s1_rate_h_100k": lth / cp * 1e5, "lt_s1_rate_d_100k": ltd / cp * 1e5, "lt_s1_rate_diff_100k": (lth - ltd) / cp * 1e5,
            "st_s3_c0_15_h": sth, "st_s3_c0_15_d": std, "st_s3_c0_15_diff": sth - std, "st_s3_c0_15_rel_pct": (sth - std) / std * 100.0,
            "st_s3_rate_h_100k": sth / cp * 1e5, "st_s3_rate_d_100k": std / cp * 1e5, "st_s3_rate_diff_100k": (sth - std) / cp * 1e5,
        })
    df_cnty = pd.DataFrame(crows)
    assert len(df_cnty) == 305 and abs(float(pix_lt1_h[m_yrd].sum()) - float(df_cnty["lt_s1_c0_5_h"].sum())) < 1e-4
    df_cnty.to_csv(OUT_DIR / "4_EP_YRD4_305Counties_Exposure_and_HIA.csv", index=False, encoding="utf-8-sig")

    porder = [str(x) for x in npz["prov_order"]]
    m_raw_4 = npz["monthly_deaths_raw_s3_15"][:, :, [porder.index(p) for p in YRD_PROVS]].astype(np.float64).sum(axis=2) * Q_NE_ALL_2023
    kh, kd = float(pix_st3_h[m_yrd].sum() / m_raw_4[:, 0].sum()), float(pix_st3_d[m_yrd].sum() / m_raw_4[:, 1].sum())
    pd.DataFrame([
        {"month": i + 1, "H_deaths": float(m_raw_4[i, 0] * kh), "D_deaths": float(m_raw_4[i, 1] * kd),
         "H_minus_D": float(m_raw_4[i, 0] * kh - m_raw_4[i, 1] * kd),
         "rel_diff_pct": float((m_raw_4[i, 0] * kh - m_raw_4[i, 1] * kd) / (m_raw_4[i, 1] * kd) * 100.0)}
        for i in range(12)
    ]).to_csv(OUT_DIR / "3_EP_YRD4_ShortTerm_Monthly_Suite3_C0_15.csv", index=False, encoding="utf-8-sig")

    st_bench = None
    if st_path is not None:
        ds = pd.read_csv(st_path); ds["dt"] = pd.to_datetime(ds["date"]); ds = ds.sort_values(["site_code", "dt"]).reset_index(drop=True)
        ic = (ds["dt"] - ds.groupby("site_code")["dt"].shift(1)) == pd.Timedelta(days=1)
        for col in ("obs_daily", "pred_hourly_agg", "pred_direct_daily"):
            ds[f"{col}_l"] = np.where(ic, 0.5 * (ds[col] + ds.groupby("site_code")[col].shift(1)), ds[col])
        yp = unary_union([wkb.loads(bytes.fromhex(x["w"])) for x in gis["长三角.shp"]])
        sm = ds.drop_duplicates("site_code")[["site_code", "lon", "lat"]]
        ys = set(sm[[yp.contains(Point(r.lon, r.lat)) or yp.distance(Point(r.lon, r.lat)) < 0.02 for r in sm.itertuples()]]["site_code"])
        st_bench, bs3 = {}, math.log(1.0041) / 10.0
        for sn, sd in [("YRD4_32Stations", ds[ds["site_code"].isin(ys)].copy()), ("FullBox_44Stations", ds.copy())]:
            sts = sorted(sd["site_code"].unique())
            an = sd.groupby("site_code").agg(nd=("obs_daily", "count"), oa=("obs_daily", "mean"), ha=("pred_hourly_agg", "mean"), da=("pred_direct_daily", "mean")).loc[sts]
            ltr = {}
            for tg, asb in [("All_Sites", an), ("Sites_ge300d", an[an["nd"] >= 300])]:
                ao, ah_, ad_ = af_lt(asb["oa"].values, 1.064, 5.0), af_lt(asb["ha"].values, 1.064, 5.0), af_lt(asb["da"].values, 1.064, 5.0)
                ib = np.random.default_rng(42).integers(0, len(asb), (1000, len(asb)))
                bo, bh, bd = ao[ib].mean(1), ah_[ib].mean(1), ad_[ib].mean(1)
                ltr[tg] = {"n_sites": int(len(asb)), "Obs_AF_pct": float(ao.mean() * 100), "H_AF_pct": float(ah_.mean() * 100), "D_AF_pct": float(ad_.mean() * 100),
                           "H_vs_Obs_rel_pct": float((ah_.mean() / ao.mean() - 1) * 100), "H_vs_Obs_CI95": np.percentile((bh / bo - 1) * 100, [2.5, 97.5]).tolist(),
                           "D_vs_Obs_rel_pct": float((ad_.mean() / ao.mean() - 1) * 100), "D_vs_Obs_CI95": np.percentile((bd / bo - 1) * 100, [2.5, 97.5]).tolist(),
                           "H_minus_D_rel_pct": float((ah_.mean() / ad_.mean() - 1) * 100), "H_minus_D_CI95": np.percentile((bh / bd - 1) * 100, [2.5, 97.5]).tolist()}
            for c0 in (15, 75):
                for k, col in (("o", "obs_daily_l"), ("h", "pred_hourly_agg_l"), ("d", "pred_direct_daily_l")):
                    ex = np.maximum(sd[col].values - c0, 0.0); sd[f"e{k}_{c0}"] = ex; sd[f"a{k}_{c0}"] = -np.expm1(-bs3 * ex)
            ca = [f"{p}_{c0}" for c0 in (15, 75) for p in ("eo", "eh", "ed", "ao", "ah", "ad")]
            gm = sd.groupby("site_code")[ca].sum().loc[sts].values; ci = {c: i for i, c in enumerate(ca)}
            bt = gm[np.random.default_rng(42).integers(0, len(sts), (1000, len(sts)))].sum(1)
            str_ = {}
            for c0 in (15, 75):
                str_[f"C0_{c0}"] = {}
                for kd_, po_, ph_, pdc in (("sum_excess", f"eo_{c0}", f"eh_{c0}", f"ed_{c0}"), ("sum_af", f"ao_{c0}", f"ah_{c0}", f"ad_{c0}")):
                    so, sh, sd_ = float(sd[po_].sum()), float(sd[ph_].sum()), float(sd[pdc].sum())
                    bo, bh, bd = bt[:, ci[po_]], bt[:, ci[ph_]], bt[:, ci[pdc]]
                    str_[f"C0_{c0}"][kd_] = {"Obs": so, "H": sh, "D": sd_, "H_vs_Obs_rel_pct": (sh / so - 1) * 100, "H_vs_Obs_CI95": np.percentile((bh / bo - 1) * 100, [2.5, 97.5]).tolist(),
                                             "D_vs_Obs_rel_pct": (sd_ / so - 1) * 100, "D_vs_Obs_CI95": np.percentile((bd / bo - 1) * 100, [2.5, 97.5]).tolist(),
                                             "H_minus_D_rel_pct": (sh / sd_ - 1) * 100, "H_minus_D_CI95": np.percentile((bh / bd - 1) * 100, [2.5, 97.5]).tolist()}
            st_bench[sn] = {"LongTerm_Burnett_C0_5": ltr, "ShortTerm_Liu2019_Lag01": str_}
        (OUT_DIR / "5_EP_YRD4_Station_AF_Verification_TableS4.json").write_text(json.dumps(st_bench, ensure_ascii=False, indent=2), encoding="utf-8")

    lt_main = df_master[(df_master["suite_code"] == "LT_Suite1_Burnett_RR1064_C0_5.0") & (df_master["region"] == "长三角三省一市合计")].iloc[0]
    st_main = df_master[(df_master["suite_code"] == "ST_Suite3_Liu2019_ER041_C0_15") & (df_master["region"] == "长三角三省一市合计")].iloc[0]
    (OUT_DIR / "6_EP_YRD4_Master_Locked_Ledger.json").write_text(json.dumps({
        "Generated_At": time.strftime("%Y-%m-%d %H:%M:%S"), "Elapsed_Seconds": round(time.time() - t0, 2),
        "Valid_Counties": 305, "Populated_1km_Cells": int(m_yrd.sum()), "Total_AllAge_Population": float(pop[m_yrd].sum()),
        "Q_NE_20PLUS_GBD2023_Year2023": Q_NE_20PLUS_2023, "Q_NE_ALL_GBD2023_Year2023": Q_NE_ALL_2023,
        "Exposure_Headline_YRD4": df_exp.iloc[0].to_dict(),
        "Primary_LongTerm_Suite1_Burnett_C0_5": lt_main.to_dict(),
        "Primary_ShortTerm_Suite3_Liu2019_C0_15": st_main.to_dict(),
        "County_H_gt_D_Counts_Out_Of_305": {"LT_C0_5": int((df_cnty["lt_s1_c0_5_diff"] > 0).sum()), "ST_C0_15": int((df_cnty["st_s3_c0_15_diff"] > 0).sum())},
        "Station_Verification_Summary": st_bench,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[2/4] 长期主报 (C0=5): H={lt_main['H_mid']:,.0f} vs D={lt_main['D_mid']:,.0f} | H-D=+{lt_main['H_minus_D_mid']:,.0f} (+{lt_main['rel_diff_pct']:.2f}%)", flush=True)
    print(f"[3/4] 短期主报 (C0=15): H={st_main['H_mid']:,.0f} vs D={st_main['D_mid']:,.0f} | H-D=+{st_main['H_minus_D_mid']:,.0f} (+{st_main['rel_diff_pct']:.2f}%)", flush=True)
    print(f"[4/4] 全部完成! 总耗时 {time.time()-t0:.2f}s，已归档至: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
