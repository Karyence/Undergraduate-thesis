#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json, math, os, time, warnings
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")
np.seterr(divide="ignore", invalid="ignore")

BASE_DIR = "/home/wangzonghan/bisheshuju" if os.path.exists("/home/wangzonghan/bisheshuju") else os.path.expanduser("~/bisheshuju")
REPO_DIR = "/home/wangzonghan/1" if os.path.exists("/home/wangzonghan/1") else os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(REPO_DIR, "EP_BaseFix_Outputs")
CUBE_DIR = "/data/Machine_Learning/wangzonghan/YRD_PM25_Project/EP_UTC8_9Prov_Daily_Cube"
DATASET_PATH = f"{BASE_DIR}/训练集/YRD_PM25_Hourly_ML_Dataset_2025.parquet"
SUMMARY_NPZ = f"{OUT_DIR}/EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz"

NY = NX = 851
N_PIX = NY * NX
LON_1D = np.round(np.linspace(114.5, 123.0, NX), 3)
LAT_1D = np.round(np.linspace(27.0, 35.5, NY), 3)
Q_NE_ALL = 11007.7 / 11696.3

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

def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    cube_h = np.load(f"{CUBE_DIR}/PM25_Daily_H_2025_365x724201_float32.npy", mmap_mode="r")
    cube_d = np.load(f"{CUBE_DIR}/PM25_Daily_D_2025_365x724201_float32.npy", mmap_mode="r")
    dlist = json.load(open(f"{CUBE_DIR}/dates_2025_UTC8_9Prov.json", "r", encoding="utf-8"))["dates"]
    bnpz = np.load(SUMMARY_NPZ)

    pop_f = bnpz["pop_conserved"].astype(np.float64)
    mr_f = bnpz["mort_rate"].astype(np.float64)
    porder = [str(x) for x in bnpz["prov_order"]]
    n_prov = len(porder)
    pmk = pop_f > 0
    pc_pop = np.clip(bnpz["prov_code"].astype(np.int64)[pmk], 0, n_prov - 1)
    mh, md = bnpz["mean_h"].astype(np.float64), bnpz["mean_d"].astype(np.float64)
    grid_xy = np.column_stack([np.tile(LON_1D, NY), np.repeat(LAT_1D, NX)]).astype(np.float64)

    odf = pd.read_parquet(DATASET_PATH, columns=["site_code", "lon", "lat", "date", "pm25_hourly"])
    odf["dt"] = pd.to_datetime(odf["date"])
    odf["date_iso"] = odf["dt"].dt.strftime("%Y-%m-%d")
    odf["month"] = odf["dt"].dt.month
    dobs = odf.groupby(["site_code", "lon", "lat", "month", "date_iso"])["pm25_hourly"].mean().reset_index()
    dobs.rename(columns={"pm25_hourly": "pm25_daily"}, inplace=True)
    del odf

    sinfo = dobs[["site_code", "lon", "lat"]].drop_duplicates().reset_index(drop=True)
    sinfo["cl"] = KMeans(n_clusters=int(len(sinfo) * 0.15), random_state=42, n_init=10).fit_predict(sinfo[["lon", "lat"]])
    tdf = sinfo.groupby("cl").apply(lambda x: x.sample(n=1, random_state=42)).reset_index(drop=True)
    tset = set(tdf["site_code"].tolist())
    tcoords = tdf[["site_code", "lon", "lat"]].copy().reset_index(drop=True)

    iy = np.clip(np.rint((dobs["lat"].values - 27.0) * 100).astype(np.int64), 0, NY - 1)
    ix = np.clip(np.rint((dobs["lon"].values - 114.5) * 100).astype(np.int64), 0, NX - 1)
    dobs["pid"] = iy * NX + ix
    tr_by_d = {d: g for d, g in dobs[~dobs["site_code"].isin(tset)].groupby("date_iso")}
    te_obs = dobs[dobs["site_code"].isin(tset)].copy()
    te_by_d = {d: g for d, g in te_obs.groupby("date_iso")}

    m_sum = np.zeros((12, N_PIX), dtype=np.float64)
    m_cnt = np.zeros(12, dtype=np.int32)
    m_recs = {m: [] for m in range(1, 13)}
    sb = {
        "s3_mid": math.log(1.0041) / 10.0, "s3_low": math.log(1.0032) / 10.0, "s3_high": math.log(1.0050) / 10.0,
        "s4_mid": math.log(1.0022) / 10.0, "s4_low": math.log(1.0015) / 10.0, "s4_high": math.log(1.0028) / 10.0,
    }
    db_raw = (pop_f * mr_f / 365.0)[pmk]
    st_keys = [(su, c0, lv) for su in ("s3", "s4") for c0 in (15.0, 75.0, 0.0) for lv in ("mid", "low", "high")]
    ann_raw = {k: np.zeros((2, n_prov), dtype=np.float64) for k in st_keys}
    win_raw = {k: np.zeros((2, n_prov), dtype=np.float64) for k in st_keys}
    prev_h = prev_d = None
    w_cache = {}

    for idx, ds in enumerate(dlist):
        mn = int(ds[5:7]); mi = mn - 1; is_w = mn in (12, 1, 2)
        vh, vd = np.asarray(cube_h[idx], dtype=np.float64), np.asarray(cube_d[idx], dtype=np.float64)
        gtr = tr_by_d.get(ds)
        if gtr is not None and len(gtr) > 5:
            gs = gtr.sort_values("site_code")
            sig = tuple(gs["site_code"].values)
            res = gs["pm25_daily"].values - vh[gs["pid"].values]
            ku = min(15, len(res))
            if sig in w_cache:
                nni, wn = w_cache[sig]
            else:
                tr = cKDTree(np.column_stack([gs["lon"].values, gs["lat"].values]))
                try: dist, nni = tr.query(grid_xy, k=ku, workers=-1)
                except TypeError: dist, nni = tr.query(grid_xy, k=ku)
                wr = 1.0 / (dist ** 2 + 1e-12)
                wn = (wr / np.sum(wr, axis=1, keepdims=True)).astype(np.float32)
                nni = nni.astype(np.int32)
                if len(w_cache) < 24: w_cache[sig] = (nni, wn)
            rday = np.clip(vh + np.sum(wn * res[nni], axis=1), 0.0, 300.0)
        else:
            rday = vh.copy()
        m_sum[mi] += rday; m_cnt[mi] += 1
        gte = te_by_d.get(ds)
        if gte is not None and not gte.empty:
            sub = gte[["site_code", "pm25_daily", "pid"]].copy()
            sub["pred_rfidw"] = rday[sub["pid"].values]
            m_recs[mn].append(sub[["site_code", "pm25_daily", "pred_rfidw"]])

        ch = vh[pmk] if prev_h is None else 0.5 * (vh[pmk] + prev_h)
        cd = vd[pmk] if prev_d is None else 0.5 * (vd[pmk] + prev_d)
        prev_h, prev_d = vh[pmk].copy(), vd[pmk].copy()
        for c0 in (15.0, 75.0, 0.0):
            exh, exd = np.maximum(0.0, ch - c0), np.maximum(0.0, cd - c0)
            for su in ("s3", "s4"):
                for lv in ("mid", "low", "high"):
                    b = sb[f"{su}_{lv}"]
                    bh = np.bincount(pc_pop, weights=db_raw * (1.0 - np.exp(-b * exh)), minlength=n_prov)
                    bd = np.bincount(pc_pop, weights=db_raw * (1.0 - np.exp(-b * exd)), minlength=n_prov)
                    ann_raw[(su, c0, lv)][0] += bh; ann_raw[(su, c0, lv)][1] += bd
                    if is_w:
                        win_raw[(su, c0, lv)][0] += bh; win_raw[(su, c0, lv)][1] += bd
        if (idx + 1) % 90 == 0 or idx + 1 == 365:
            print(f"  -> Day {idx+1:3d}/365 ({ds}) | {time.time()-t0:.1f}s", flush=True)

    m_maps = np.zeros((12, NY, NX), dtype=np.float32)
    m_rep = []
    for mn in range(1, 13):
        mi = mn - 1
        m_maps[mi] = np.round(np.clip(m_sum[mi] / max(1, m_cnt[mi]), 0.0, 150.0).reshape(NY, NX), 2).astype(np.float32)
        sm = []
        if m_recs[mn]:
            for _, grp in pd.concat(m_recs[mn], ignore_index=True).groupby("site_code"):
                nmb, nme, r2, rv, rmse = calc_site_metrics(grp["pm25_daily"].values, grp["pred_rfidw"].values)
                if not np.isnan(r2) and r2 >= 0: sm.append([nmb, nme, r2, rv, rmse])
        m_nmb, m_nme, m_r2, m_r, m_rmse = [float(x) for x in np.nanmean(np.asarray(sm), axis=0)] if sm else [float("nan")] * 5
        adf = te_obs[te_obs["month"] == mn].groupby(["site_code", "lon", "lat"], as_index=False)["pm25_daily"].mean().dropna(subset=["pm25_daily"])
        mdf = tcoords[~tcoords["site_code"].isin(set(adf["site_code"].tolist()))]
        m_rep.append({
            "month": mn, "n_days": int(m_cnt[mi]), "n_active_test_sites": int(len(adf)), "n_missing_test_sites": int(len(mdf)),
            "R2": m_r2, "r": m_r, "RMSE": m_rmse, "NMB_pct": m_nmb, "NME_pct": m_nme,
            "active_sites": adf.rename(columns={"pm25_daily": "obs_mean"}).to_dict(orient="records"),
            "missing_sites": mdf.to_dict(orient="records"),
        })

    ab_raw = (pop_f * mr_f)[pmk]
    lt_b = {"s1_mid": math.log(1.11)/10, "s1_low": math.log(1.08)/10, "s1_high": math.log(1.14)/10,
            "s2_mid": math.log(1.08)/10, "s2_low": math.log(1.06)/10, "s2_high": math.log(1.09)/10}
    lt_un = {}
    for su in ("s1", "s2"):
        for c0 in (5.0, 0.0):
            tg = f"{su}_c0_{int(c0)}"; lt_un[tg] = {}
            exh, exd = np.maximum(0.0, mh[pmk] - c0), np.maximum(0.0, md[pmk] - c0)
            for lv in ("mid", "low", "high"):
                b = lt_b[f"{su}_{lv}"]
                bh = np.bincount(pc_pop, weights=ab_raw * (1.0 - np.exp(-b * exh)), minlength=n_prov)
                bd = np.bincount(pc_pop, weights=ab_raw * (1.0 - np.exp(-b * exd)), minlength=n_prov)
                lt_un[tg][lv] = {
                    "domain_H_unscaled": float(bh.sum()), "domain_D_unscaled": float(bd.sum()),
                    "domain_H_minus_D_unscaled": float(bh.sum() - bd.sum()),
                    "rel_diff_pct": float((bh.sum() - bd.sum()) / bd.sum() * 100.0),
                    "by_province_H_unscaled": {porder[i]: float(bh[i]) for i in range(n_prov)},
                    "by_province_D_unscaled": {porder[i]: float(bd[i]) for i in range(n_prov)},
                }

    def pack_st(src, q):
        out = {}
        for su in ("s3", "s4"):
            for c0 in (15.0, 75.0, 0.0):
                tg = f"{su}_c0_{int(c0)}"; out[tg] = {}
                for lv in ("mid", "low", "high"):
                    a = src[(su, c0, lv)] * q; sh, sd = float(a[0].sum()), float(a[1].sum())
                    out[tg][lv] = {
                        "domain_H": sh, "domain_D": sd, "domain_H_minus_D": sh - sd,
                        "rel_diff_pct": (sh - sd) / sd * 100.0 if sd > 0 else 0.0,
                        "by_province_H": {porder[i]: float(a[0, i]) for i in range(n_prov)},
                        "by_province_D": {porder[i]: float(a[1, i]) for i in range(n_prov)},
                    }
        return out

    rep = {
        "Generated_At": time.strftime("%Y-%m-%d %H:%M:%S"), "Elapsed_Seconds": round(time.time() - t0, 2),
        "Q_NE_ALL_GBD2021": Q_NE_ALL, "FigS4_Monthly_RFIDW_Stats": m_rep,
        "ShortTerm_Annual_Scaled_qNEall": pack_st(ann_raw, Q_NE_ALL),
        "ShortTerm_Winter_Scaled_qNEall": pack_st(win_raw, Q_NE_ALL),
        "ShortTerm_Annual_Unscaled_q1": pack_st(ann_raw, 1.0),
        "LongTerm_Annual_Unscaled_q1": lt_un,
    }
    out_npz, out_json = f"{OUT_DIR}/EP_FigS4_and_ExactCIs.npz", f"{OUT_DIR}/EP_FigS4_and_ExactCIs_Report.json"
    np.savez_compressed(out_npz, lon_1d=LON_1D.astype(np.float32), lat_1d=LAT_1D.astype(np.float32), monthly_rfidw_12x851x851=m_maps)
    json.dump(rep, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    s3 = rep["ShortTerm_Annual_Scaled_qNEall"]["s3_c0_15"]["mid"]
    print(f"✅ 48_DONE ({time.time()-t0:.1f}s) | S3_15 H={s3['domain_H']:.1f}, D={s3['domain_D']:.1f}, H-D={s3['domain_H_minus_D']:+.1f} | NPZ={os.path.getsize(out_npz)/1e6:.2f}MB", flush=True)

if __name__ == "__main__":
    main()
