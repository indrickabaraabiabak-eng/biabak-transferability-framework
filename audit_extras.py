"""Analyses added after the internal audit:
V1: distance between each design's distance distribution and the prediction domain;
D7: sensitivity of the domain distance distribution to grid spacing;
D6: composition of the 26-dimensional feature space."""
import pickle, numpy as np, pandas as pd, rasterio, warnings
warnings.filterwarnings("ignore")
from scipy.stats import wasserstein_distance, ks_2samp
from scipy.spatial import cKDTree
from pyproj import Transformer
from biabak import config as C, models as M
O2 = C.OUT_DIR / "step2"; OUT = C.OUT_DIR / "audit"; OUT.mkdir(exist_ok=True)

# ---- V1 ----
info = pickle.load(open(O2 / "nndm_info_classification.pkl", "rb")); G = info["Gij"]
dist_rows = []
for design in ["random_single", "random_repeated_100", "kmeans_8", "grid_10km", "grid_20km", "grid_35km", "grid_50km", "nndm_loo"]:
    P = pickle.load(open(O2 / "checkpoints" / f"classification__{design}.pkl", "rb"))[0]
    d = P[P.model == "logistic"].dist_nearest_train_km.values
    dist_rows.append(dict(design=design, wasserstein_km=wasserstein_distance(d, G), ks_statistic=ks_2samp(d, G).statistic))
DIST = pd.DataFrame(dist_rows)

# ---- D7 ----
T1 = pickle.load(open(C.OUT_DIR / "step1" / "step1_tables.pkl", "rb")); bh = T1["S3_borehole_covariates"]
tree = cKDTree(bh[["x_km", "y_km"]].values)
grid_rows = []
with rasterio.open(C.RASTER_DIR / "DEM_100m.tif") as r:
    a = r.read(1); ok = np.isfinite(a) & (a > -1e30)
    t = Transformer.from_crs(r.crs, C.CRS_ANALYSIS, always_xy=True)
    for step, lab in [(5, "0.5 km"), (10, "1 km"), (20, "2 km"), (50, "5 km")]:
        rows_, cols_ = np.where(ok[::step, ::step]); rows_ *= step; cols_ *= step
        xs, ys = rasterio.transform.xy(r.transform, rows_, cols_); px, py = t.transform(np.asarray(xs), np.asarray(ys))
        d = tree.query(np.c_[np.asarray(px) / 1000, np.asarray(py) / 1000], k=1)[0]
        q = np.percentile(d, [10, 50, 90])
        grid_rows.append(dict(grid=lab, cells=len(d), p10_km=q[0], median_km=q[1], p90_km=q[2], share_within_5km=np.mean(d <= 5)))
GRID = pd.DataFrame(grid_rows)

# ---- D6 ----
bh2 = bh.copy(); bh2["dist_fault_km"] = bh2["dist_fault_km"].astype(float)
pre = M.preprocessor().fit(bh2)
names = list(M.CONTINUOUS)
oh = pre.named_transformers_["cat"].named_steps["onehot"]
for var, cats in zip(M.CATEGORICAL, oh.categories_):
    names += [f"{var} = {c}" for c in cats]
FEAT = pd.DataFrame({"feature": names, "type": ["standardized continuous"] * len(M.CONTINUOUS) + ["one-hot level (0/1)"] * (len(names) - len(M.CONTINUOUS)),
                     "weight_in_dissimilarity_index": 1.0})
pickle.dump(dict(design_distance=DIST, grid=GRID, features=FEAT), open(OUT / "audit_tables.pkl", "wb"))
pd.set_option("display.width", 220)
print(DIST.round(3).to_string()); print(GRID.round(2).to_string()); print(len(FEAT), FEAT.feature.tolist())
