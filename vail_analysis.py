"""
vail_analysis.py
----------------
Pure-Python (NumPy/Pandas) analysis helpers for the Vail Amenity Access
dashboard. Kept separate from the Streamlit UI so the logic can be tested
and reused inside the Jupyter notebook.

Functions
---------
load_boundary(path)            -> list of polygons (each a list of rings)
points_in_boundary(lon, lat, polygons) -> boolean mask
make_grid(polygons, spacing_mi)  -> DataFrame of grid points inside Vail
haversine_miles(...)             -> pairwise great-circle distances (miles)
nearest_distance(grid, amenities)-> distance from each grid point to nearest amenity
coverage_share(dist, threshold)  -> share of grid points within threshold
best_new_sites(grid, d0, threshold, k) -> greedy facility-location suggestions
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

EARTH_RADIUS_MI = 3958.8


# ---------------------------------------------------------------------------
# Boundary handling (no GeoPandas/Shapely needed, which keeps deployment light)
# ---------------------------------------------------------------------------
def load_boundary(path: str | Path) -> list[list[list[tuple[float, float]]]]:
    """Read a GeoJSON file and return a list of polygons.

    Each polygon is a list of rings: ring[0] is the exterior, any further
    rings are holes. Coordinates are (lon, lat) tuples.
    """
    with open(path, encoding="utf-8") as f:
        gj = json.load(f)

    geoms = []
    if gj.get("type") == "FeatureCollection":
        geoms = [feat["geometry"] for feat in gj["features"] if feat.get("geometry")]
    elif gj.get("type") == "Feature":
        geoms = [gj["geometry"]]
    else:
        geoms = [gj]

    polygons = []
    for g in geoms:
        if g["type"] == "Polygon":
            polygons.append([[tuple(pt[:2]) for pt in ring] for ring in g["coordinates"]])
        elif g["type"] == "MultiPolygon":
            for poly in g["coordinates"]:
                polygons.append([[tuple(pt[:2]) for pt in ring] for ring in poly])
    if not polygons:
        raise ValueError("No Polygon/MultiPolygon geometry found in boundary file.")
    return polygons


def _ring_contains(lon: np.ndarray, lat: np.ndarray, ring) -> np.ndarray:
    """Vectorised ray-casting test for a single closed ring."""
    xs = np.array([p[0] for p in ring])
    ys = np.array([p[1] for p in ring])
    inside = np.zeros(lon.shape, dtype=bool)
    j = len(xs) - 1
    for i in range(len(xs)):
        xi, yi, xj, yj = xs[i], ys[i], xs[j], ys[j]
        crosses = (yi > lat) != (yj > lat)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_int = (xj - xi) * (lat - yi) / (yj - yi) + xi
        inside ^= crosses & (lon < x_int)
        j = i
    return inside


def points_in_boundary(lon, lat, polygons) -> np.ndarray:
    """Return True where (lon, lat) falls inside any polygon (holes excluded)."""
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    result = np.zeros(lon.shape, dtype=bool)
    for poly in polygons:
        in_poly = _ring_contains(lon, lat, poly[0])
        for hole in poly[1:]:
            in_poly &= ~_ring_contains(lon, lat, hole)
        result |= in_poly
    return result


def boundary_bounds(polygons):
    """(min_lon, min_lat, max_lon, max_lat) of all exterior rings."""
    pts = np.array([pt for poly in polygons for pt in poly[0]])
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def make_grid(polygons, spacing_mi: float = 0.25) -> pd.DataFrame:
    """Regular grid of sample points (approx. `spacing_mi` apart) inside Vail.

    Each grid point represents an equal share of Vail's land area. Without
    block-level population inside the CDP, grid points act as an *area-based*
    proxy for where residents could live.
    """
    min_lon, min_lat, max_lon, max_lat = boundary_bounds(polygons)
    mid_lat = (min_lat + max_lat) / 2
    dlat = spacing_mi / 69.0
    dlon = spacing_mi / (69.0 * np.cos(np.radians(mid_lat)))
    lons = np.arange(min_lon, max_lon + dlon, dlon)
    lats = np.arange(min_lat, max_lat + dlat, dlat)
    glon, glat = np.meshgrid(lons, lats)
    glon, glat = glon.ravel(), glat.ravel()
    mask = points_in_boundary(glon, glat, polygons)
    return pd.DataFrame({"longitude": glon[mask], "latitude": glat[mask]}).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Distance and accessibility metrics
# ---------------------------------------------------------------------------
def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Pairwise straight-line distance in miles.

    lat1/lon1 have shape (n,), lat2/lon2 shape (m,); result has shape (n, m).
    """
    lat1 = np.radians(np.asarray(lat1, float))[:, None]
    lon1 = np.radians(np.asarray(lon1, float))[:, None]
    lat2 = np.radians(np.asarray(lat2, float))[None, :]
    lon2 = np.radians(np.asarray(lon2, float))[None, :]
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def nearest_distance(grid: pd.DataFrame, amenities: pd.DataFrame) -> np.ndarray:
    """Distance (miles) from each grid point to its nearest amenity.

    Returns an array of inf if there are no amenities.
    """
    if amenities is None or len(amenities) == 0:
        return np.full(len(grid), np.inf)
    d = haversine_miles(grid["latitude"], grid["longitude"],
                        amenities["latitude"], amenities["longitude"])
    return d.min(axis=1)


def coverage_share(distances: np.ndarray, threshold_mi: float) -> float:
    """Share (0–1) of grid points within `threshold_mi` of an amenity."""
    if len(distances) == 0:
        return float("nan")
    return float(np.mean(distances <= threshold_mi))


def category_access_table(grid, amenities, categories, threshold_mi) -> pd.DataFrame:
    """One row per category: counts, mean/max distance, % of Vail covered."""
    rows = []
    for cat in categories:
        sub = amenities[amenities["category"] == cat]
        d = nearest_distance(grid, sub)
        finite = d[np.isfinite(d)]
        rows.append({
            "Category": cat,
            "Mapped amenities (search area)": len(sub),
            "Inside Vail": int((sub["location"] == "Inside Vail").sum()) if "location" in sub else np.nan,
            "Mean distance (mi)": round(float(finite.mean()), 2) if len(finite) else np.nan,
            "Worst-case distance (mi)": round(float(finite.max()), 2) if len(finite) else np.nan,
            f"% of Vail within {threshold_mi:g} mi": round(100 * coverage_share(d, threshold_mi), 1),
        })
    return pd.DataFrame(rows)


def best_new_sites(grid: pd.DataFrame, current_dist: np.ndarray,
                   threshold_mi: float, k: int = 3) -> pd.DataFrame:
    """Greedy maximal-coverage search for up to `k` new amenity sites.

    Candidate sites are the grid points themselves. At each step the site
    that brings the largest additional share of Vail within `threshold_mi`
    is chosen (ties broken by lowest mean distance).
    """
    lat = grid["latitude"].to_numpy()
    lon = grid["longitude"].to_numpy()
    pair = haversine_miles(lat, lon, lat, lon)          # grid x candidate
    d = current_dist.copy()
    chosen = []
    for rank in range(1, k + 1):
        new_d = np.minimum(d[:, None], pair)             # distance after adding each candidate
        cov = (new_d <= threshold_mi).mean(axis=0)
        mean_d = np.where(np.isfinite(new_d), new_d, 1e6).mean(axis=0)
        # lexicographic: maximise coverage, then minimise mean distance
        best = np.lexsort((mean_d, -cov))[0]
        before = coverage_share(d, threshold_mi)
        d = new_d[:, best]
        chosen.append({
            "Rank": rank,
            "latitude": round(float(lat[best]), 5),
            "longitude": round(float(lon[best]), 5),
            "Coverage before (%)": round(100 * before, 1),
            "Coverage after (%)": round(100 * coverage_share(d, threshold_mi), 1),
            "Mean distance after (mi)": round(float(d[np.isfinite(d)].mean()), 2),
        })
    return pd.DataFrame(chosen)


def per_10k(count: int, population: float) -> float:
    """Amenities per 10,000 residents (NaN if population unknown)."""
    if not population or pd.isna(population):
        return float("nan")
    return round(10_000 * count / population, 2)
