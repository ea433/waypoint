"""
Earth analogs for Mars sites: similarity search + positive-unlabeled ML.

Usage:
    python analog_finder.py <folder_with_nc_files> [output_folder]

Reads Giovanni NetCDF downloads (any resolution), regrids to 1 degree,
builds a percentile-ranked feature space over land, then:
  1. Scores every land cell against each Mars target (weighted nearest-neighbour)
  2. Trains a classifier on known analogs (PU learning) -> learned analog map
  3. Validates with leave-one-out on the known analogs
  4. Clusters Earth's environments (k-means) and makes a PCA plot
  5. Writes PNG maps and CSV tables
"""
import sys
import glob
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from targets import TARGETS, KNOWN_ANALOGS
from targets import TARGETS, KNOWN_ANALOGS, NEW_CANDIDATES

warnings.filterwarnings("ignore")

RES = 1.0
LATS = np.arange(-90 + RES / 2, 90, RES)
LONS = np.arange(-180 + RES / 2, 180, RES)

# keyword (lower-case, matched against variable name + long_name) -> feature
VAR_RULES = [
    ("lst_day",    ["lst_day", "day_cmg", "lst day", "daytime land surface"]),
    ("lst_night",  ["lst_night", "night_cmg", "lst night", "nighttime land surface"]),
    ("tsurf",      ["avgsurft", "surface skin temperature"]),
    ("soil_deep",  ["soiltmp100_200", "soil temperature (100-200", "soiltmp100"]),
    ("rain",       ["rainf", "precipitation", "precip"]),
    ("snow",       ["swe", "snowdepth", "snow depth", "snow_cover", "snow cover", "snow"]),
    ("ndvi",       ["ndvi", "vegetation index"]),
    ("uv",         ["uv_index", "uvindex", "uv index", "erythemal"]),
]


# ---------------------------------------------------------------- loading
def _latlon_names(da):
    lat = next(n for n in da.dims if n.lower() in ("lat", "latitude", "y"))
    lon = next(n for n in da.dims if n.lower() in ("lon", "longitude", "x"))
    return lat, lon


def to_1deg(da):
    """Average-down fine grids, then sample onto the common 1-degree grid."""
    if "time" in da.dims:
        da = da.mean("time", skipna=True)
    lat, lon = _latlon_names(da)
    da = da.rename({lat: "lat", lon: "lon"}).sortby("lat").sortby("lon")
    if float(da.lon.max()) > 180:
        da = da.assign_coords(lon=((da.lon + 180) % 360) - 180).sortby("lon")
    res = float(abs(da.lat[1] - da.lat[0]))
    factor = int(round(RES / res))
    if factor > 1:
        da = da.coarsen(lat=factor, lon=factor, boundary="trim").mean()
    return da.interp(lat=LATS, lon=LONS, method="nearest").values


def classify(name, attrs):
    text = (name + " " + str(attrs.get("long_name", "")) + " "
            + str(attrs.get("standard_name", ""))).lower()
    for feat, keys in VAR_RULES:
        if any(k in text for k in keys):
            return feat
    return None


def load_folder(folder):
    raw = {}
    files = sorted(glob.glob(os.path.join(folder, "**", "*.nc"), recursive=True))
    files += sorted(glob.glob(os.path.join(folder, "**", "*.nc4"), recursive=True))
    if not files:
        sys.exit(f"No .nc files found in {folder}")
    for f in files:
        ds = xr.open_dataset(f)
        for name, da in ds.data_vars.items():
            if da.ndim < 2 or not any(d.lower() in ("lat", "latitude") for d in da.dims):
                continue
            feat = classify(name, da.attrs)
            if feat is None:
                print(f"  ? skipped {name} ({os.path.basename(f)})")
                continue
            if feat in raw:
                print(f"  = {feat} already loaded, skipping {name}")
                continue
            raw[feat] = to_1deg(da.astype("float64"))
            print(f"  + {feat:10s} <- {name} ({os.path.basename(f)}) "
                  f"units={da.attrs.get('units', '?')}")
    return raw


# ---------------------------------------------------------------- features
def build_features(raw):
    feats = {}
    if "lst_day" in raw:
        feats["lst_day"] = raw["lst_day"]
    elif "tsurf" in raw:
        feats["lst_day"] = raw["tsurf"]          # fallback: mean skin temperature
    if "lst_day" in raw and "lst_night" in raw:
        feats["diurnal"] = raw["lst_day"] - raw["lst_night"]
    for k in ("rain", "snow", "ndvi", "uv"):
        if k in raw:
            feats[k] = raw[k]
    if "soil_deep" in raw:
        t = raw["soil_deep"]
        freeze = 273.15 if np.nanmedian(t) > 100 else 0.0   # Kelvin or Celsius
        feats["permafrost"] = np.where(np.isnan(t), np.nan, (t < freeze).astype(float))
    if "snow" in feats:                              # fraction of max, 0-1
        s = feats["snow"]
        feats["snow"] = np.clip(s / np.nanpercentile(s, 99), 0, 1)
    return feats


def land_mask(feats):
    stack = np.stack(list(feats.values()))
    return np.sum(~np.isnan(stack), axis=0) >= max(3, len(feats) - 2)


def percentile_rank(arr, mask):
    out = np.full(arr.shape, np.nan)
    vals = arr[mask]
    ok = ~np.isnan(vals)
    ranks = pd.Series(vals[ok]).rank(pct=True).values
    tmp = np.full(vals.shape, np.nan)
    tmp[ok] = ranks
    out[mask] = tmp
    return out


def normalise(feats, mask):
    norm = {}
    for k, v in feats.items():
        norm[k] = v.copy() if k in ("permafrost", "snow") else percentile_rank(v, mask)
        norm[k][~mask] = np.nan
    return norm


# ---------------------------------------------------------------- scoring
def similarity(norm, target):
    prof, w = target["profile"], target["weights"]
    num = np.zeros(next(iter(norm.values())).shape)
    den = np.zeros_like(num)
    for k, x in norm.items():
        if k not in prof:
            continue
        ok = ~np.isnan(x)
        d2 = np.where(ok, (x - prof[k]) ** 2, 0)
        num += w.get(k, 1) * d2
        den += w.get(k, 1) * ok
    with np.errstate(invalid="ignore", divide="ignore"):
        score = 1 - np.sqrt(num / den)
    score[den == 0] = np.nan
    return score


def cell_index(lat, lon):
    i = int(np.clip(np.floor((lat + 90) / RES), 0, len(LATS) - 1))
    j = int(np.clip(np.floor((lon + 180) / RES), 0, len(LONS) - 1))
    return i, j


def neighbourhood(lat, lon, r=1):
    i, j = cell_index(lat, lon)
    return [(a, b % len(LONS)) for a in range(i - r, i + r + 1)
            for b in range(j - r, j + r + 1) if 0 <= a < len(LATS)]


def site_value(grid, lat, lon, r=1):
    """Best value within +-r cells (sites are smaller than a 1-degree cell)."""
    vals = [grid[a, b] for a, b in neighbourhood(lat, lon, r)]
    vals = [v for v in vals if not np.isnan(v)]
    return max(vals) if vals else np.nan


def pct_of_land(grid, value):
    v = grid[~np.isnan(grid)]
    return float((v < value).mean()) if not np.isnan(value) else np.nan


def top_candidates(grid, n=10, min_sep=6.0, exclude=None):
    """Greedy peak picking so we don't list 10 cells of the same desert."""
    order = np.argsort(np.nan_to_num(grid, nan=-1).ravel())[::-1]
    picked = []
    for idx in order:
        i, j = divmod(idx, grid.shape[1])
        if np.isnan(grid[i, j]):
            break
        lat, lon = LATS[i], LONS[j]
        too_close = any(abs(lat - a) < min_sep and abs(((lon - b + 180) % 360) - 180) < min_sep
                        for a, b, _ in picked)
        near_known = exclude and any(abs(lat - a) < 3 and abs(((lon - b + 180) % 360) - 180) < 3
                                     for a, b in exclude)
        if not too_close and not near_known:
            picked.append((lat, lon, grid[i, j]))
        if len(picked) >= n:
            break
    return picked


# ---------------------------------------------------------------- ML
def feature_matrix(norm, mask):
    keys = sorted(norm)
    X = np.stack([norm[k][mask] for k in keys], axis=1)
    col_means = np.nanmean(X, axis=0)
    X = np.where(np.isnan(X), col_means, X)
    return X, keys


def pu_learning(norm, mask, n_unlabeled=4000, seed=0):
    """Known analog cells = positive, random land = unlabeled.
    Returns learned probability map + leave-one-out validation table."""
    rng = np.random.default_rng(seed)
    X_all, keys = feature_matrix(norm, mask)
    idx_map = -np.ones(mask.shape, dtype=int)
    idx_map[mask] = np.arange(mask.sum())

    site_cells = {}
    for name, (lat, lon) in KNOWN_ANALOGS.items():
        cells = [idx_map[a, b] for a, b in neighbourhood(lat, lon, 1) if idx_map[a, b] >= 0]
        if cells:
            site_cells[name] = cells
    if len(site_cells) < 3:
        print("  ! fewer than 3 known analogs on the land grid - skipping PU learning")
        return None, None, keys

    unl = rng.choice(len(X_all), size=min(n_unlabeled, len(X_all)), replace=False)

    def fit(sites):
        pos = sorted({c for s in sites for c in site_cells[s]})
        neg = np.setdiff1d(unl, pos)
        X = np.vstack([X_all[pos], X_all[neg]])
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                     class_weight="balanced", random_state=seed, n_jobs=-1)
        return clf.fit(X, y)

    # leave-one-out: can the model rediscover a site it never saw?
    rows = []
    for held in site_cells:
        clf = fit([s for s in site_cells if s != held])
        p = clf.predict_proba(X_all)[:, 1]
        site_p = p[site_cells[held]].max()
        rows.append({"site": held, "held_out_prob": round(site_p, 3),
                     "percentile_of_land": round(float((p < site_p).mean()) * 100, 1)})
    loo = pd.DataFrame(rows)

    clf = fit(list(site_cells))
    prob = np.full(mask.shape, np.nan)
    prob[mask] = clf.predict_proba(X_all)[:, 1]
    imp = pd.Series(clf.feature_importances_, index=keys).sort_values(ascending=False)
    return prob, loo, imp


# ---------------------------------------------------------------- plots
def plot_map(grid, title, path, points=None, cmap="magma", vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(12, 5.6), dpi=150)
    ax.set_facecolor("#dfe7ee")
    im = ax.imshow(grid, origin="lower", extent=[-180, 180, -90, 90],
                   cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    if points:
        for lat, lon, label, color in points:
            ax.plot(lon, lat, "o", ms=6, mfc="none", mec=color, mew=1.8)
            if label:
                ax.annotate(label, (lon, lat), xytext=(4, 4), textcoords="offset points",
                            fontsize=7, color=color,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    ax.set_xlim(-180, 180); ax.set_ylim(-60, 85)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title(title, fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    out = sys.argv[2] if len(sys.argv) > 2 else "output"
    os.makedirs(out, exist_ok=True)

    print("Loading data ...")
    raw = load_folder(data_dir)
    feats = build_features(raw)
    print(f"Features: {sorted(feats)}")
    mask = land_mask(feats)
    norm = normalise(feats, mask)
    print(f"Land cells: {mask.sum()}")

    known_pts = [(lat, lon, n.split(" (")[0], "#1f77b4") for n, (lat, lon) in KNOWN_ANALOGS.items()]
    excl = list(KNOWN_ANALOGS.values())

    # 1. similarity per Mars target
    scores, valid_rows, cand_rows = {}, [], []
    for tname, t in TARGETS.items():
        s = similarity(norm, t)
        scores[tname] = s
        for site, (lat, lon) in KNOWN_ANALOGS.items():
            v = site_value(s, lat, lon)
            valid_rows.append({"target": tname, "known_analog": site,
                               "score": round(v, 3) if not np.isnan(v) else None,
                               "percentile_of_land": round(pct_of_land(s, v) * 100, 1)
                               if not np.isnan(v) else None})
        for rank, (lat, lon, sc) in enumerate(top_candidates(s, 10, exclude=excl), 1):
            i, j = cell_index(lat, lon)
            detail = {k: round(float(feats[k][i, j]), 2) for k in feats if not np.isnan(feats[k][i, j])}
            cand_rows.append({"target": tname, "rank": rank, "lat": lat, "lon": lon,
                              "score": round(sc, 3), **detail})
        top = top_candidates(s, 5, exclude=excl)
        pts = known_pts + [(a, b, f"#{r}", "#d62728") for r, (a, b, _) in enumerate(top, 1)]
        plot_map(s, f"Earth similarity to {tname} (Mars)  -  blue: known analogs, red: new candidates",
                 os.path.join(out, f"map_{tname.replace(' ', '_')}.png"), pts, vmin=np.nanpercentile(s, 50))
        print(f"  scored {tname}")

    valid = pd.DataFrame(valid_rows)
    valid.to_csv(os.path.join(out, "validation_similarity.csv"), index=False)
    pd.DataFrame(cand_rows).to_csv(os.path.join(out, "new_candidates.csv"), index=False)
    best = valid.groupby("known_analog")["percentile_of_land"].max().sort_values(ascending=False)
    print("\nKnown analogs - best percentile across the 3 Mars targets:")
    print(best.to_string())

    # 2. PU learning + leave-one-out
    print("\nTraining PU classifier ...")
    prob, loo, imp = pu_learning(norm, mask)
    if prob is not None:
        loo.to_csv(os.path.join(out, "validation_leave_one_out.csv"), index=False)
        print(loo.to_string(index=False))
        print("\nFeature importance:\n" + imp.round(3).to_string())
        imp.to_csv(os.path.join(out, "feature_importance.csv"))
        plot_map(prob, "Learned 'analog-likeness' (random forest, PU learning)",
                 os.path.join(out, "map_learned_ML.png"), known_pts, cmap="viridis")
        # agreement map: physics-based (best of 3 targets) x learned
        best_sim = np.nanmax(np.stack([percentile_rank(s, mask) for s in scores.values()]), axis=0)
        agree = best_sim * percentile_rank(prob, mask)

        plot_map(agree, "Agreement: Mars-similarity x learned probability",
                 os.path.join(out, "map_agreement.png"),
                 known_pts + [(lat, lon, name, "#d62728") for name, (lat, lon) in NEW_CANDIDATES.items()],
                 cmap="inferno", vmin=0.3)
        
        pd.DataFrame([{"rank": r, "lat": a, "lon": b, "agreement": round(v, 3)} for r, (a, b, v)
                      in enumerate(top_candidates(agree, 15, exclude=excl), 1)]
                     ).to_csv(os.path.join(out, "top_agreement_candidates.csv"), index=False)

    # 3. clustering + PCA
    print("\nClustering environments ...")
    X, keys = feature_matrix(norm, mask)
    km = KMeans(n_clusters=7, n_init=10, random_state=0).fit(X)
    cl = np.full(mask.shape, np.nan); cl[mask] = km.labels_
    plot_map(cl, "Earth environment types (k-means, k=7)", os.path.join(out, "map_clusters.png"),
             known_pts, cmap="tab10")
    pca = PCA(n_components=2).fit(X)
    P = pca.transform(X)
    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    ax.scatter(P[:, 0], P[:, 1], s=2, c=km.labels_, cmap="tab10", alpha=0.35)
    for tname, t in TARGETS.items():
        v = np.array([[t["profile"].get(k, 0.5) for k in keys]])
        q = pca.transform(v)[0]
        ax.plot(*q, marker="*", ms=18, color="#d62728", mec="k")
        ax.annotate(tname, q, xytext=(6, 6), textcoords="offset points", fontsize=9, weight="bold")
    idx_map = -np.ones(mask.shape, dtype=int); idx_map[mask] = np.arange(mask.sum())
    for name, (lat, lon) in KNOWN_ANALOGS.items():
        i, j = cell_index(lat, lon)
        if idx_map[i, j] >= 0:
            ax.plot(*P[idx_map[i, j]], "o", ms=7, mfc="#1f77b4", mec="k")
            ax.annotate(name.split(" (")[0], P[idx_map[i, j]], xytext=(4, -10),
                        textcoords="offset points", fontsize=7)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} of variance)")
    ax.set_title("Earth's land environments in feature space\n(stars: Mars targets, blue: known analogs)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "pca_feature_space.png")); plt.close(fig)

    print(f"\nDone. Outputs in {out}/")


if __name__ == "__main__":
    main()
