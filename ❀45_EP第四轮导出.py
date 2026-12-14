import gc, glob, importlib.util, json, os, time
import joblib, numpy as np, pandas as pd, xarray as xr
import cartopy.io.shapereader as sr
from shapely.geometry import box
from shapely import wkb
sp = importlib.util.spec_from_file_location("m", glob.glob("❀42*.py")[0])
m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
if m.HAS_CUDF: import cudf
t0 = time.time(); OUT = "EP_Round4_Outputs"; os.makedirs(OUT, exist_ok=True)
f32, f64 = np.float32, np.float64
hm, hf = joblib.load(m.HOURLY_MODEL_PATH), list(joblib.load(m.HOURLY_FEAT_PATH))
dm, df = joblib.load(m.DAILY_MODEL_PATH), list(joblib.load(m.DAILY_FEAT_PATH))
dp = xr.open_dataset(m.POP_NC_PATH); dap = dp[list(dp.data_vars)[0]]
if "longitude" in dap.dims: dap = dap.rename({"longitude": "lon", "latitude": "lat"})
gfs = sorted(glob.glob(f"{m.INFERENCE_DIR}/YRD_Grid_Hourly_Features_Terrain_2025*.parquet"))
acs = pd.read_parquet(gfs[0]).columns.tolist()
mcs, pcs = [c for c in df if c not in acs], [c for c in df if c in acs]
lcs = m.load_static_missing_lc_features(mcs) if mcs else None
beta = m.er_pct_to_beta(0.68); lons = ph = pd_ = None; ma = {}
for i, fp in enumerate(gfs):
 g = pd.read_parquet(fp); g["lon"], g["lat"] = g["lon"].round(3), g["lat"].round(3)
 for c in hf:
  if c not in g: g[c] = 0.0
 g["ph"] = np.clip(m.batch_predict(hm, g[hf].astype(f32).values), 0.0, 300.0)
 ac = ["ph"] + [c for c in pcs if c != "ph"]
 d = cudf.from_pandas(g[["lat", "lon"] + ac]).groupby(["lat", "lon"], sort=True)[ac].mean().reset_index().to_pandas() if m.HAS_CUDF else g.groupby(["lat", "lon"], sort=True)[ac].mean().reset_index()
 if lons is None:
  lons, lats = d["lon"].values.astype(f64), d["lat"].values.astype(f64)
  pv = dap.sel(lat=xr.DataArray(lats, dims="p"), lon=xr.DataArray(lons, dims="p"), method="nearest", tolerance=0.015).values
  dp.close(); pop = np.maximum(np.nan_to_num(pv, nan=0.0), 0.0).astype(f64)
  _, mr = m.assign_province_mortality(lons, lats, pop); db = pop * mr / 365.0
  ml = pd.merge(d[["lon", "lat"]], lcs, on=["lon", "lat"], how="left") if lcs is not None else None
  for c in mcs: ma[c] = np.nan_to_num(ml[c].values, nan=0.0).astype(f32) if (ml is not None and c in ml) else np.zeros(len(lons), dtype=f32)
  sh, sd, dh, dd = [np.zeros(len(lons), dtype=f64) for _ in range(4)]
 for c in mcs: d[c] = ma[c]
 vd = np.clip(m.batch_predict(dm, d[df].astype(f32).values), 0.0, 300.0)
 vh = d["ph"].values.astype(f64); sh += vh; sd += vd
 ch = vh if ph is None else 0.5 * (vh + ph); cd_ = vd if pd_ is None else 0.5 * (vd + pd_)
 ph, pd_ = vh.copy(), vd.copy()
 dh += db * m.calc_af(ch, beta, 15.0); dd += db * m.calc_af(cd_, beta, 15.0)
 if (i + 1) % 30 == 0 or i + 1 == len(gfs): print(f"Day {i+1}/{len(gfs)} ({time.time()-t0:.1f}s)", flush=True)
 del g, d; gc.collect()
print(f"H={dh.sum():.2f}({round(dh.sum())}), D={dd.sum():.2f}({round(dd.sum())}), Diff={(dh-dd).sum():.2f}({round((dh-dd).sum())})", flush=True)
assert round(dh.sum()) == 23482 and round(dd.sum()) == 21211 and round((dh - dd).sum()) == 2270
cb = box(114.45, 26.95, 123.05, 35.55); gis = {}
for p in sorted(glob.glob("/home/yanchengzhu/Map/GIS/*.shp")):
 gis[os.path.basename(p)] = [{"a": {str(k): str(v) for k, v in r.attributes.items() if v is not None}, "w": wkb.dumps(r.geometry.intersection(cb)).hex()} for r in sr.Reader(p).records() if r.geometry and not r.geometry.is_empty and r.geometry.intersects(cb)]
nd = float(len(gfs))
np.savez_compressed(f"{OUT}/EP_Round4_Pixel_Summary.npz", lon=lons.astype(f32), lat=lats.astype(f32), pop=pop.astype(f32), mort_rate=mr.astype(f32), mean_h=(sh/nd).astype(f32), mean_d=(sd/nd).astype(f32), deaths_h_15=dh.astype(f32), deaths_d_15=dd.astype(f32))
with open(f"{OUT}/EP_Round4_Clipped_GIS.json", "w", encoding="utf-8") as f: json.dump(gis, f, ensure_ascii=False)
print("ALL_EXPORT_DONE", flush=True)
