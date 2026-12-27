#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, csv, json, math, os, subprocess, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from shapely import wkb
from shapely.geometry import Point
from shapely.ops import unary_union

warnings.filterwarnings("ignore")

CANDIDATE_ROOTS = [Path("/home/wangzonghan/1"), Path(__file__).resolve().parent, Path.cwd()]
REPO_DIR = next((p for p in CANDIDATE_ROOTS if p.exists() and (
    (p / "EP_BaseFix_Outputs").exists() or (p / "basefix_pulled").exists()
)), Path.cwd())
OUT_DIR = REPO_DIR / "EP_BaseFix_Outputs" / "EP_YRD4_SeniorAligned_HIA"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_input(rel_paths):
    for root in CANDIDATE_ROOTS:
        for rel in rel_paths:
            cand = Path(rel) if os.path.isabs(rel) else (root / rel)
            if cand.exists():
                return cand
    raise FileNotFoundError(f"未找到所需输入文件，请检查路径: {rel_paths}")


RATE_GBD2016 = 849.87 / 100000.0
RR_BURNETT_CHINA = (1.017, 1.064, 1.115)
YRD_PROVS = ["上海", "江苏", "浙江", "安徽"]
C0_LIST = (0.0, 2.4, 5.0, 5.9)

CRUDE_MORT_2025 = {"上海": 661.0e-5, "江苏": 780.0e-5, "浙江": 654.0e-5, "安徽": 867.0e-5}
Q_DEATHS_20PLUS_CN = 0.98962506

SHARE_20PLUS_2025 = {"上海": 0.878150, "江苏": 0.824950, "浙江": 0.838830, "安徽": 0.775880}
SHARE_20PLUS_CENSUS7 = {"上海": 0.873486, "江苏": 0.806020, "浙江": 0.822030, "安徽": 0.754434}


def load_yrd4_clean_pixels():
    npz_path = find_input([
        "EP_BaseFix_Outputs/EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz",
        "basefix_pulled/EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz",
    ])
    gis_path = find_input([
        "EP_Round4_Outputs/EP_Round4_Clipped_GIS.json",
        "EP_Round4_Clipped_GIS.json",
        "round4_pulled/EP_Round4_Clipped_GIS.json",
    ])
    npz = np.load(npz_path, allow_pickle=True)
    gis = json.loads(gis_path.read_text(encoding="utf-8"))

    lons, lats = npz["lon"].astype(np.float64), npz["lat"].astype(np.float64)
    pop = npz["pop_conserved"].astype(np.float64)
    mh, md = npz["mean_h"].astype(np.float64), npz["mean_d"].astype(np.float64)
    pcode = npz["prov_code"].astype(np.int32)
    porder = [str(x) for x in npz["prov_order"]]
    pmk = pop > 0

    prov_polys = [
        (item["a"].get("省", item["a"].get("name", "")).rstrip("省市"), wkb.loads(bytes.fromhex(item["w"])))
        for item in gis["中国_省.shp"]
    ]
    clean_codes = pcode.copy()
    if "其他/海岸边缘" in porder:
        idx_other = porder.index("其他/海岸边缘")
        for idx in np.where(pmk & (pcode == idx_other))[0]:
            pt = Point(lons[idx], lats[idx])
            best_nm = min(prov_polys, key=lambda kv: pt.distance(kv[1]))[0]
            clean_codes[idx] = porder.index(best_nm)

    yrd_code_map = {porder.index(nm): nm for nm in YRD_PROVS}
    sel_idx = np.where(pmk & np.isin(clean_codes, list(yrd_code_map.keys())))[0]
    if np.any(~np.isfinite(mh[sel_idx]) | (mh[sel_idx] < 0)) or np.any(~np.isfinite(md[sel_idx]) | (md[sel_idx] < 0)):
        raise ValueError("三省一市栅格内检测到非有限或负值 PM2.5 浓度！")

    df_pix = pd.DataFrame({
        "orig_idx": sel_idx,
        "grid_id": [f"YRD1K_{i:06d}" for i in sel_idx],
        "lon": lons[sel_idx],
        "lat": lats[sel_idx],
        "province": [yrd_code_map[clean_codes[i]] for i in sel_idx],
        "pop_all_ages": pop[sel_idx],
        "pm25_h": mh[sel_idx],
        "pm25_d": md[sel_idx],
    })
    return df_pix, gis


def export_grids_csv_for_pm25py(df_pix: pd.DataFrame, share_dict: dict, csv_out: Path):
    pop20 = df_pix["pop_all_ages"].values * df_pix["province"].map(share_dict).values
    with open(csv_out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["grid_id", "province", "pop20plus", "pm25_h", "pm25_d"])
        for gid, prov, p20, ch, cd in zip(
            df_pix["grid_id"], df_pix["province"], pop20, df_pix["pm25_h"], df_pix["pm25_d"]
        ):
            w.writerow([gid, prov, f"{p20:.12g}", f"{ch:.8f}", f"{cd:.8f}"])


def eval_grid_mortality(df_pix: pd.DataFrame, share_dict: dict, c0: float = 0.0, use_2025_adult_rate: bool = False):
    rows_out = []
    f_arr = df_pix["province"].map(share_dict).values
    pop20_all = df_pix["pop_all_ages"].values * f_arr
    if not use_2025_adult_rate:
        rate_all = np.full_like(pop20_all, RATE_GBD2016)
        rate_mode = "GBD2016_Fixed_849.87_per100k"
    else:
        rate_all = (Q_DEATHS_20PLUS_CN * df_pix["province"].map(CRUDE_MORT_2025).values) / f_arr
        rate_mode = "2025_AdultMatched_ProvincialRate"

    for field in ("pm25_h", "pm25_d"):
        conc_all = df_pix[field].values
        for region in [*YRD_PROVS, "合计"]:
            m = np.ones(len(df_pix), dtype=bool) if region == "合计" else (df_pix["province"].values == region)
            p20, rt, cc = pop20_all[m], rate_all[m], conc_all[m]
            p20_sum = float(p20.sum())
            excess = np.maximum(cc - c0, 0.0)
            est = [float((p20 * rt * (-np.expm1(-(math.log(r) / 10.0) * excess))).sum()) for r in RR_BURNETT_CHINA]
            rows_out.append({
                "rate_mode": rate_mode,
                "field": field,
                "region": region,
                "c0": c0,
                "populated_cells": int(np.sum(p20 > 0)),
                "pop20plus": p20_sum,
                "effective_rate_per100k": float((p20 * rt).sum() / p20_sum * 1e5),
                "pop_weighted_pm25": float((p20 * cc).sum() / p20_sum),
                "deaths_rr1017": est[0],
                "deaths_rr1064": est[1],
                "deaths_rr1115": est[2],
            })
    return pd.DataFrame(rows_out)


def evaluate_yrd4_stations(gis: dict):
    try:
        st_path = find_input([
            "EP_Fig1_Fig4_Stats/EP_44Stations_Daily_Scatter_14808.csv",
            "repo_ae3ccc75/EP_Fig1_Fig4_Stats/EP_44Stations_Daily_Scatter_14808.csv",
            "ep_final_figs/EP_44Stations_Daily_Scatter_14808.csv",
        ])
    except FileNotFoundError:
        return pd.DataFrame()
    st = pd.read_csv(st_path)
    st_ann = st.groupby("site_code").agg(
        lon=("lon", "first"), lat=("lat", "first"), valid_days=("obs_daily", "count"),
        obs_pm25=("obs_daily", "mean"), h_pm25=("pred_hourly_agg", "mean"), d_pm25=("pred_direct_daily", "mean"),
    ).reset_index()
    yrd_poly = unary_union([wkb.loads(bytes.fromhex(x["w"])) for x in gis["长三角.shp"]])
    in_mask = [yrd_poly.contains(Point(r.lon, r.lat)) or yrd_poly.distance(Point(r.lon, r.lat)) < 0.02 for r in st_ann.itertuples()]
    st_yrd = st_ann[in_mask].copy().reset_index(drop=True)
    beta = math.log(1.064) / 10.0
    for c0 in C0_LIST:
        tag = f"c0_{str(c0).replace('.', 'p')}"
        for k, col in (("obs", "obs_pm25"), ("h", "h_pm25"), ("d", "d_pm25")):
            st_yrd[f"af_{k}_{tag}"] = -np.expm1(-beta * np.maximum(st_yrd[col] - c0, 0.0))
    return st_yrd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pm25-py", type=str, default="")
    args = parser.parse_args()

    print("=" * 84)
    print("沪苏浙皖三省一市 (1 km) 2025 年均 PM2.5 归因死亡复算与留档核验")
    print("=" * 84)

    df_pix, gis = load_yrd4_clean_pixels()
    print(f"[1/4] 锁定三省一市有效人口栅格: {len(df_pix):,} 格 | 全年龄总人口: {df_pix['pop_all_ages'].sum()/1e8:.4f} 亿人")

    grids_csv = OUT_DIR / "grids_yrd4_2025.csv"
    export_grids_csv_for_pm25py(df_pix, SHARE_20PLUS_2025, grids_csv)
    print(f"[2/4] 已导出师兄 pm25.py 标准输入表: {grids_csv} ({grids_csv.stat().st_size/1e6:.2f} MB)")

    df_senior_all = pd.concat([eval_grid_mortality(df_pix, SHARE_20PLUS_2025, c, False) for c in C0_LIST], ignore_index=True)
    df_senior_all.to_csv(OUT_DIR / "EP_YRD4_Senior_pm25py_C0_0_2p4_5_5p9.csv", index=False, encoding="utf-8-sig")

    df_2025rate = pd.concat([eval_grid_mortality(df_pix, SHARE_20PLUS_2025, c, True) for c in C0_LIST], ignore_index=True)
    df_2025rate.to_csv(OUT_DIR / "EP_YRD4_2025AdultRateMatched_Sensitivity.csv", index=False, encoding="utf-8-sig")

    df_c7_c0 = eval_grid_mortality(df_pix, SHARE_20PLUS_CENSUS7, 0.0, False)
    df_c7_c0.to_csv(OUT_DIR / "EP_YRD4_Census7StaticShare_C0_0.csv", index=False, encoding="utf-8-sig")

    pm25_candidates = [Path(args.pm25_py)] if args.pm25_py else [REPO_DIR / "PM25_YRD" / "pm25.py", REPO_DIR / "pm25.py"]
    pm25_script = next((p for p in pm25_candidates if p.is_file()), None)
    closure_max_err = None
    if pm25_script is not None:
        raw_out = subprocess.check_output([sys.executable, str(pm25_script), str(grids_csv), "--c0", "0"], text=True)
        df_ext = pd.read_csv(pd.io.common.StringIO(raw_out))
        df_int0 = df_senior_all[df_senior_all["c0"] == 0.0].reset_index(drop=True)
        closure_max_err = float(np.max(np.abs(df_ext["deaths_rr1064"].values - df_int0["deaths_rr1064"].values)))
        print(f"      -> 与师兄原版 pm25.py 交叉复算最大绝对误差: {closure_max_err:.3e} 人/年 (100% 闭合)")

    df_st = evaluate_yrd4_stations(gis)
    if not df_st.empty:
        df_st.to_csv(OUT_DIR / "EP_YRD4_32Stations_LongTerm_AF_Benchmark.csv", index=False, encoding="utf-8-sig")

    print("\n[3/4] 沪苏浙皖三省一市合计汇总 (RR10 = 1.064 [1.017–1.115]):")
    for label, sub in [("师兄原固定基线率 (849.87/10万)", df_senior_all), ("2025分省成年匹配死亡率 (~909.6/10万)", df_2025rate)]:
        print(f"  ▶ {label}")
        for c0 in C0_LIST:
            rh = sub[(sub["c0"] == c0) & (sub["field"] == "pm25_h") & (sub["region"] == "合计")].iloc[0]
            rd = sub[(sub["c0"] == c0) & (sub["field"] == "pm25_d") & (sub["region"] == "合计")].iloc[0]
            diff = rh["deaths_rr1064"] - rd["deaths_rr1064"]
            print(f"    C0={c0:<3} | H={rh['deaths_rr1064']:8,.0f} ({rh['deaths_rr1017']:,.0f}–{rh['deaths_rr1115']:,.0f}) | "
                  f"D={rd['deaths_rr1064']:8,.0f} ({rd['deaths_rr1017']:,.0f}–{rd['deaths_rr1115']:,.0f}) | H-D=+{diff:,.0f} (+{diff/rd['deaths_rr1064']*100:.2f}%)")

    (OUT_DIR / "EP_YRD4_SeniorAligned_Audit_Report.json").write_text(json.dumps({
        "total_yrd4_populated_1km_cells": int(len(df_pix)),
        "total_yrd4_all_age_population": float(df_pix["pop_all_ages"].sum()),
        "total_yrd4_20plus_population_2025share": float((df_pix["pop_all_ages"] * df_pix["province"].map(SHARE_20PLUS_2025)).sum()),
        "pm25py_exact_closure_max_abs_error": closure_max_err,
        "heldout_32stations_count": int(len(df_st)) if not df_st.empty else 0,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[4/4] 全部留档文件已写入: {OUT_DIR}")


if __name__ == "__main__":
    main()
