#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json, os, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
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

REPO_DIR = Path("/home/wangzonghan/1")
CUBE_DIR = Path("/data/Machine_Learning/wangzonghan/YRD_PM25_Project/EP_UTC8_9Prov_Daily_Cube")
GEBCO_NC = Path(os.path.expanduser("~/bisheshuju/GEBCO/GEBCO_2025_YRD_1km_with_slope.nc"))
OUT_DIR = REPO_DIR / "EP_BaseFix_Outputs" / "EP_Phase2_Supplement"
OUT_DIR.mkdir(parents=True, exist_ok=True)

YRD_PROVS = ["上海", "江苏", "浙江", "安徽"]
GB2_TO_PROV = {"31": "上海", "32": "江苏", "33": "浙江", "34": "安徽"}
PROV_EN = {"上海": "Shanghai", "江苏": "Jiangsu", "浙江": "Zhejiang", "安徽": "Anhui"}

t0 = time.time()
npz = np.load(REPO_DIR / "EP_BaseFix_Outputs/EP_BaseFix_Pixel_Summary_UTC8_9Prov.npz", allow_pickle=True)
gis = json.loads((REPO_DIR / "EP_Round4_Outputs/EP_Round4_Clipped_GIS.json").read_text(encoding="utf-8"))

lons, lats = npz["lon"].astype(np.float64), npz["lat"].astype(np.float64)
pop = npz["pop_conserved"].astype(np.float64)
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
yrd_idx = np.where(m_yrd)[0]
yrd_pop = pop[yrd_idx]
yrd_prov = pix_prov[yrd_idx]
assert len(yrd_idx) == 307304, f"Expected 307304 YRD-4 cells, got {len(yrd_idx)}"

grids_csv = REPO_DIR / "EP_BaseFix_Outputs/EP_YRD4_SeniorAligned_HIA/grids_yrd4_2025.csv"
grids_csv_match = None
if grids_csv.exists():
    gids = pd.read_csv(grids_csv, usecols=["grid_id"])["grid_id"].astype(str)
    csv_idx = np.sort(gids.str.split("_").str[-1].astype(np.int64).values)
    grids_csv_match = bool(np.array_equal(csv_idx, np.sort(yrd_idx)))
    print(f"[Check] grids_yrd4_2025.csv exact pixel index match: {grids_csv_match}", flush=True)

cube_h = np.load(CUBE_DIR / "PM25_Daily_H_2025_365x724201_float32.npy", mmap_mode="r")
cube_d = np.load(CUBE_DIR / "PM25_Daily_D_2025_365x724201_float32.npy", mmap_mode="r")
assert cube_h.shape == (365, 724201) and cube_d.shape == (365, 724201)

thrs = [75.0, 60.0, 50.0]
cnt_h = {t: np.zeros(len(yrd_idx), dtype=np.uint16) for t in thrs}
cnt_d = {t: np.zeros(len(yrd_idx), dtype=np.uint16) for t in thrs}
for d_i in range(365):
    vh = np.asarray(cube_h[d_i, yrd_idx], dtype=np.float32)
    vd = np.asarray(cube_d[d_i, yrd_idx], dtype=np.float32)
    for t in thrs:
        cnt_h[t] += (vh >= t).astype(np.uint16)
        cnt_d[t] += (vd >= t).astype(np.uint16)

def summarize(mask):
    w = yrd_pop[mask]
    ws = float(w.sum())
    out = {"n_cells": int(mask.sum()), "pop_all_ages": ws}
    for t in thrs:
        eh = float((w * cnt_h[t][mask].astype(np.float64)).sum() / ws)
        ed = float((w * cnt_d[t][mask].astype(np.float64)).sum() / ws)
        out[f"ge_{int(t)}"] = {
            "Hour_RF_days": eh,
            "Day_RF_days": ed,
            "diff_days": eh - ed,
            "rel_diff_pct": (eh - ed) / ed * 100.0 if ed > 0 else 0.0,
        }
    return out

yrd_all = summarize(np.ones(len(yrd_idx), dtype=bool))
h75, d75 = yrd_all["ge_75"]["Hour_RF_days"], yrd_all["ge_75"]["Day_RF_days"]
print(f"[Assert >=75] Hour-RF={h75:.6f} (locked 14.855771), Day-RF={d75:.6f} (locked 13.128334)", flush=True)
assert abs(round(h75, 4) - 14.8558) < 1e-6 and abs(round(d75, 4) - 13.1283) < 1e-6, "Locked >=75 assertion FAILED!"

prov_res = {PROV_EN[p]: summarize(yrd_prov == p) for p in YRD_PROVS}
payload = {
    "Generated_At": time.strftime("%Y-%m-%d %H:%M:%S"),
    "Elapsed_Seconds": round(time.time() - t0, 2),
    "Source_Cube_Dir": str(CUBE_DIR),
    "YRD4_Populated_Cells": int(len(yrd_idx)),
    "Grids_CSV_Exact_Match": grids_csv_match,
    "Locked_75_Assertion_Passed": True,
    "YRD4_Total": yrd_all,
    "By_Province": prov_res,
}
out_json = OUT_DIR / "EP_YRD4_GB2026_Grid_Exceedance_60_50.json"
out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)

if GEBCO_NC.exists():
    LAT_1D = np.round(np.linspace(27.0, 35.5, 851), 3)
    LON_1D = np.round(np.linspace(114.5, 123.0, 851), 3)
    with xr.open_dataset(GEBCO_NC) as ds:
        if "longitude" in ds.dims:
            ds = ds.rename({"longitude": "lon", "latitude": "lat"})
        dv = next((v for v in ds.data_vars if v.lower() in ("dem", "z_high", "elevation")), list(ds.data_vars)[0])
        dem = ds[dv].sel(lat=LAT_1D, lon=LON_1D, method="nearest").values.astype(np.float32)
    out_dem = OUT_DIR / "EP_GEBCO_DEM_851x851_float32.npz"
    np.savez_compressed(out_dem, lon=LON_1D.astype(np.float32), lat=LAT_1D.astype(np.float32), dem=dem)
    print(f"[DEM Exported] {out_dem} ({out_dem.stat().st_size:,} bytes)", flush=True)
