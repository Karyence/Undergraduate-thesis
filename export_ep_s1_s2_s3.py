import gc, glob, os, subprocess, sys, time, warnings
import numpy as np, pandas as pd, xarray as xr
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from pykrige.ok import OrdinaryKriging
import chinese_calendar as conc

warnings.filterwarnings("ignore")
t0 = time.time()
BASE = "/home/wangzonghan/bisheshuju"
TRAIN_DIR = BASE + "/\u8bad\u7ec3\u96c6"
RF_DIR = BASE + "/Results/Models_\u968f\u673a\u68ee\u6797"
CB_DIR = BASE + "/Results/Models_CatBoost"
OUT = "EP_Round4_Outputs"
os.makedirs(OUT, exist_ok=True)

def open_xr_safe(candidates):
    for p in candidates:
        if not os.path.exists(p) or os.path.getsize(p) < 1024:
            continue
        for eng in [None, "netcdf4", "h5netcdf", "scipy", "rasterio"]:
            try:
                ds = xr.open_dataset(p) if eng is None else xr.open_dataset(p, engine=eng)
                if len(ds.data_vars) > 0:
                    print(f"   Opened {os.path.basename(p)} (engine={eng})", flush=True)
                    return ds
            except Exception:
                continue
    raise RuntimeError(f"Could not open any dataset from: {candidates}")

# 1. Fig. S1: 2025-01-15 02:00 UTC (time index 338) 1-km T2M 3-Step vs RK
print("[1/3] Exporting Fig. S1 native 1-km T2M (3-Step vs RK)...", flush=True)
t2m_ds = open_xr_safe([f"{BASE}/ERA5_LAND/ERA5_t2m_1km_downscaled.nc"] + sorted(glob.glob(f"{BASE}/ERA5_LAND/*.nc")))
t2m_hr = t2m_ds["t2m"].isel(time=338)
tk_lon = "lon" if "lon" in t2m_hr.coords else "longitude"
tk_lat = "lat" if "lat" in t2m_hr.coords else "latitude"
t_3step = t2m_hr.compute().values.astype(np.float64)

gebco_cands = [
    f"{BASE}/GEBCO/GEBCO_2025_YRD_1km_with_slope.nc",
    f"{BASE}/GEBCO/GEBCO_2025_YRD_1km.nc",
] + sorted(glob.glob(f"{BASE}/GEBCO/*.nc"))

try:
    dem_ds = open_xr_safe(gebco_cands)
    ev_key = next((v for v in ["DEM", "z_high", "elevation", "dem", "z"] if v in dem_ds.data_vars), list(dem_ds.data_vars)[0])
    dk_lon = "lon" if "lon" in dem_ds.coords else "longitude"
    dk_lat = "lat" if "lat" in dem_ds.coords else "latitude"
    s1_lon = dem_ds[dk_lon].values.astype(np.float32)
    s1_lat = dem_ds[dk_lat].values.astype(np.float32)
    h_arr = np.maximum(np.nan_to_num(dem_ds[ev_key].values.astype(np.float64), nan=0.0), 0.0)
    dem_ds.close()
except Exception as e:
    print(f"   Fallback DEM from Inference_Features parquet ({e})...", flush=True)
    pf = sorted(glob.glob("/data/Machine_Learning/wangzonghan/YRD_PM25_Project/Inference_Features/YRD_Grid_Hourly_Features_Terrain_2025*.parquet"))[0]
    gdf = pd.read_parquet(pf, columns=["lon", "lat", "DEM"])
    gdf["lon"], gdf["lat"] = gdf["lon"].round(3), gdf["lat"].round(3)
    gdf = gdf.drop_duplicates(["lat", "lon"]).sort_values(["lat", "lon"])
    s1_lon = t2m_hr[tk_lon].values.astype(np.float32)
    s1_lat = t2m_hr[tk_lat].values.astype(np.float32)
    piv = gdf.pivot(index="lat", columns="lon", values="DEM")
    h_arr = np.maximum(np.nan_to_num(piv.values.astype(np.float64), nan=0.0), 0.0)

if t2m_hr[tk_lat].values[0] > t2m_hr[tk_lat].values[-1]:
    t_3step = t_3step[::-1, :]
if s1_lat[0] > s1_lat[-1]:
    s1_lat = s1_lat[::-1]
    h_arr = h_arr[::-1, :]

step = 25
lons_c = s1_lon[::step].astype(np.float64)
lats_c = s1_lat[::step].astype(np.float64)
tc = t_3step[::step, ::step].flatten()
hc = h_arr[::step, ::step].flatten()
lm, ltm = np.meshgrid(lons_c, lats_c)
val = ~np.isnan(tc)

reg = LinearRegression().fit(hc[val].reshape(-1, 1), tc[val])
res_c = tc[val] - reg.predict(hc[val].reshape(-1, 1))
ok = OrdinaryKriging(lm.flatten()[val], ltm.flatten()[val], res_c, variogram_model="spherical", nlags=15)
res_1km, _ = ok.execute("grid", s1_lon.astype(np.float64), s1_lat.astype(np.float64), backend="loop")
t_rk = reg.predict(h_arr.reshape(-1, 1)).reshape(h_arr.shape) + np.asarray(res_1km.data, dtype=np.float64)
t_rk[np.isnan(t_3step)] = np.nan
t2m_ds.close()
print(f"   Fig. S1 OK: shape={t_3step.shape}, min_3step={np.nanmin(t_3step):.2f} C, min_rk={np.nanmin(t_rk):.2f} C", flush=True)

# 2. Fig. S2: 9 continuous 1-km land-cover fractions
print("[2/3] Exporting Fig. S2 native 1-km land-cover fractions...", flush=True)
lc_ds = open_xr_safe([f"{BASE}/LandCover/YRD_LandCover_Fractions_1km_Final.nc"] + sorted(glob.glob(f"{BASE}/LandCover/*.nc")))
lk_lon = "lon" if "lon" in lc_ds.coords else "longitude"
lk_lat = "lat" if "lat" in lc_ds.coords else "latitude"
s2_lon = lc_ds[lk_lon].values.astype(np.float32)
s2_lat = lc_ds[lk_lat].values.astype(np.float32)
lc_keys = [
    "cropland_frac", "forest_frac", "building_frac",
    "water_frac", "traffic_frac", "barren_frac",
    "grassland_frac", "shrubland_frac", "wetland_frac",
]
lc_dict = {}
flip_s2 = s2_lat[0] > s2_lat[-1]
if flip_s2:
    s2_lat = s2_lat[::-1]
for k in lc_keys:
    arr = lc_ds[k].values.astype(np.float32)
    lc_dict[k] = arr[::-1, :] if flip_s2 else arr
lc_ds.close()
print(f"   Fig. S2 OK: 9 classes x {lc_dict['cropland_frac'].shape}", flush=True)

# 3. Fig. S3: Hourly RF vs CatBoost on 44 K-Means held-out stations (N = 338,132)
print("[3/3] Exporting Fig. S3 native hourly RF vs CatBoost predictions...", flush=True)
import joblib
df = pd.read_parquet(f"{TRAIN_DIR}/YRD_PM25_Hourly_ML_Dataset_2025.parquet")
if "month" not in df.columns or "season" not in df.columns or "is_holiday" not in df.columns:
    dt = pd.to_datetime(df["date"])
    df["month"] = dt.dt.month
    df["day_of_week"] = dt.dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["season"] = (dt.dt.month % 12 // 3 + 1).astype(int)
    dt_n = dt.dt.normalize()
    hmap = {pd.Timestamp(d): int(conc.is_holiday(pd.Timestamp(d).date())) for d in dt_n.unique()}
    df["is_holiday"] = dt_n.map(hmap).astype(int)

feats = list(joblib.load(f"{RF_DIR}/best_features_list_terrain.pkl"))
sites = df[["site_code", "lon", "lat"]].drop_duplicates().reset_index(drop=True)
km = KMeans(n_clusters=int(len(sites) * 0.15), random_state=42)
sites["spatial_cluster"] = km.fit_predict(sites[["lon", "lat"]])
tcodes = sites.groupby("spatial_cluster").apply(lambda x: x.sample(n=1, random_state=42)).reset_index(drop=True)["site_code"].tolist()
tdf = df[df["site_code"].isin(tcodes)].copy()
del df; gc.collect()

X_te = tdf[feats].astype("float32").values
s3_obs = tdf["pm25_hourly"].values.astype(np.float32)
tmp_x = f"{OUT}/_tmp_X_te.npy"
np.save(tmp_x, X_te)

py_cands = [sys.executable] + sorted(glob.glob("/home/wangzonghan/*conda*/envs/*/bin/python")) + sorted(glob.glob("/opt/*conda*/envs/*/bin/python"))

def find_py(mod_name):
    for py in py_cands:
        if os.path.exists(py):
            r = subprocess.run([py, "-c", f"import {mod_name}, joblib"], capture_output=True)
            if r.returncode == 0:
                return py
    return sys.executable

rf_py = find_py("cuml")
cb_py = find_py("catboost")
print(f"   Using RF python: {rf_py} | CB python: {cb_py}", flush=True)

rf_helper = (
    "import joblib, numpy as np\n"
    "try:\n import rmm; rmm.reinitialize(managed_memory=True)\n"
    "except Exception: pass\n"
    f"X = np.load({tmp_x!r})\n"
    f"m = joblib.load({(RF_DIR + '/best_rf_model_terrain.pkl')!r})\n"
    "out = []\n"
    "for i in range(0, len(X), 50000):\n"
    " p = m.predict(X[i:i+50000])\n"
    " p = p.to_numpy() if hasattr(p, 'to_numpy') else (p.get() if hasattr(p, 'get') else np.asarray(p))\n"
    " out.append(p.astype(np.float32))\n"
    f"np.save({(OUT + '/_tmp_rf.npy')!r}, np.concatenate(out))\n"
)
subprocess.run([rf_py, "-c", rf_helper], check=True)
s3_rf = np.load(f"{OUT}/_tmp_rf.npy").astype(np.float32)

cb_helper = (
    "import joblib, numpy as np\n"
    "from catboost import CatBoostRegressor\n"
    f"X = np.load({tmp_x!r})\n"
    f"m = joblib.load({(CB_DIR + '/best_cb_model_terrain.pkl')!r})\n"
    f"np.save({(OUT + '/_tmp_cb.npy')!r}, np.asarray(m.predict(X), dtype=np.float32))\n"
)
subprocess.run([cb_py, "-c", cb_helper], check=True)
s3_cb = np.load(f"{OUT}/_tmp_cb.npy").astype(np.float32)

for tf in [tmp_x, f"{OUT}/_tmp_rf.npy", f"{OUT}/_tmp_cb.npy"]:
    if os.path.exists(tf):
        os.remove(tf)

print(f"   Fig. S3 OK: N={len(s3_obs):,} | RF R2={r2_score(s3_obs, s3_rf):.4f}, RMSE={np.sqrt(mean_squared_error(s3_obs, s3_rf)):.2f}", flush=True)
print(f"               CB R2={r2_score(s3_obs, s3_cb):.4f}, RMSE={np.sqrt(mean_squared_error(s3_obs, s3_cb)):.2f}", flush=True)

out_npz = f"{OUT}/EP_Appendix_S1_S2_S3_Native.npz"
np.savez_compressed(
    out_npz,
    s1_lon=s1_lon, s1_lat=s1_lat,
    t_3step=t_3step.astype(np.float32), t_rk=t_rk.astype(np.float32),
    s2_lon=s2_lon, s2_lat=s2_lat,
    **lc_dict,
    s3_obs=s3_obs, s3_rf=s3_rf, s3_cb=s3_cb,
)
sz_mb = os.path.getsize(out_npz) / (1024 * 1024)
print(f"EXPORT_SUCCESS: {os.path.abspath(out_npz)} ({sz_mb:.2f} MB) in {time.time() - t0:.1f}s", flush=True)
