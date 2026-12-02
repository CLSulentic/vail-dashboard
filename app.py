"""
app.py — Vail, Arizona Amenity Access & Community Development Dashboard
=====================================================================

Interactive Streamlit dashboard built for the Vail technical report.

Data inputs (produced by the Jupyter notebook):
    data/processed/vail_amenities_latest.csv     cleaned OpenStreetMap amenities
    data/processed/vail_boundary.geojson         Vail study boundary
    data/snapshots/vail_amenities_*.csv          dated historical snapshots
    data/raw/arizona_communities_acs2024.csv     ACS 2020–2024 place estimates

Run locally:   streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import vail_analysis as va

# ---------------------------------------------------------------------------
# Page configuration (wide layout lets the map and charts reflow on any screen)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Vail Amenity Access Dashboard",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(__file__).parent / "data"
AMENITY_FILE = DATA_DIR / "processed" / "vail_amenities_latest.csv"
BOUNDARY_FILE = DATA_DIR / "processed" / "vail_boundary.geojson"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
CENSUS_FILE = DATA_DIR / "raw" / "arizona_communities_acs2024.csv"

# Values from the ACS 2020–2024 retrieval in the notebook (fallback only).
VAIL_FALLBACK = {"NAME": "Vail CDP, Arizona", "population": 16315,
                 "median_household_income": 130904, "median_age": 40.7,
                 "households": 5529, "housing_units": 5750}

CATEGORY_COLORS = {
    "Grocery Store": "#2a9d8f", "Pharmacy": "#e76f51", "Coffee Shop": "#8d5a3b",
    "Restaurant": "#f4a261", "Gas Station": "#6c757d", "Hardware Store": "#264653",
}

# Streamlit renamed `use_container_width` to `width="stretch"` in v1.50.
_ST_VERSION = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
_STRETCH = {"width": "stretch"} if _ST_VERSION >= (1, 50) else {"use_container_width": True}


def show_fig(fig):
    """Render a Plotly figure at full container width (responsive)."""
    st.plotly_chart(fig, **_STRETCH)


def show_table(df, **kwargs):
    st.dataframe(df, hide_index=True, **_STRETCH, **kwargs)


# ---------------------------------------------------------------------------
# Data loading (cached so filters respond instantly)
# ---------------------------------------------------------------------------
@st.cache_data
def load_amenities(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["name"] = df["name"].fillna("(unnamed in OpenStreetMap)")
    df["review_required"] = df["review_required"].astype(str).str.lower().eq("true")
    return df


@st.cache_data
def list_snapshots(folder: Path) -> list[Path]:
    return sorted(folder.glob("vail_amenities_*.csv")) if folder.exists() else []


@st.cache_data
def load_snapshot_history(paths: tuple[str, ...]) -> pd.DataFrame:
    frames = []
    for p in paths:
        snap = pd.read_csv(p)
        stamp = Path(p).stem.replace("vail_amenities_", "")
        snap["snapshot"] = pd.to_datetime(stamp, format="%Y-%m-%d_%H%M%S", errors="coerce")
        frames.append(snap)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data
def load_boundary(path: Path):
    return va.load_boundary(path)


@st.cache_data
def build_grid(path: Path, spacing: float) -> pd.DataFrame:
    return va.make_grid(va.load_boundary(path), spacing)


@st.cache_data
def load_census(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype={"GEOID": str, "state": str, "place": str})
    df["persons_per_household"] = df["population"] / df["households"].replace(0, np.nan)
    df["short_name"] = df["NAME"].str.replace(", Arizona", "", regex=False)
    return df


@st.cache_data
def greedy_sites(grid: pd.DataFrame, dist: np.ndarray, threshold: float, k: int):
    return va.best_new_sites(grid, dist, threshold, k)


# ---------------------------------------------------------------------------
# Guard: required files
# ---------------------------------------------------------------------------
missing = [p for p in (AMENITY_FILE, BOUNDARY_FILE) if not p.exists()]
if missing:
    st.error("Required data files are missing:\n\n" + "\n".join(f"- `{p}`" for p in missing)
             + "\n\nRun the Jupyter notebook (Sections 1.1–1.8 and 2.1) to create them.")
    st.stop()

polygons = load_boundary(BOUNDARY_FILE)
census = load_census(CENSUS_FILE)
if census is not None and census["NAME"].str.startswith("Vail CDP,").any():
    vail = census.loc[census["NAME"].str.startswith("Vail CDP,")].iloc[0].to_dict()
else:
    vail = VAIL_FALLBACK

# ---------------------------------------------------------------------------
# Sidebar — filters and layer controls
# ---------------------------------------------------------------------------
st.sidebar.title("🎛️ Controls")
st.sidebar.caption("Every chart, map, and table updates when you change these settings.")

snapshots = list_snapshots(SNAPSHOT_DIR)
snapshot_options = ["Latest"] + [p.stem.replace("vail_amenities_", "") for p in reversed(snapshots)]
snapshot_choice = st.sidebar.selectbox(
    "📅 Data snapshot (time period)", snapshot_options,
    help="Each snapshot is a dated OpenStreetMap download saved by the notebook. "
         "Choose an older one to see what was mapped at that time.")
if snapshot_choice == "Latest":
    amenities = load_amenities(AMENITY_FILE)
else:
    amenities = load_amenities(SNAPSHOT_DIR / f"vail_amenities_{snapshot_choice}.csv")

all_categories = sorted(amenities["category"].unique())
selected_categories = st.sidebar.multiselect(
    "🏪 Amenity categories", all_categories, default=all_categories,
    help="Choose which store/service types appear on the map and in the charts.")

location_filter = st.sidebar.radio(
    "📍 Location", ["All (10-mile search area)", "Inside Vail only", "Outside Vail only"],
    help="Amenities just outside Vail still serve Vail residents, so 'All' is the default.")

exclude_flagged = st.sidebar.checkbox(
    "Exclude records flagged for review", value=False,
    help="Flags unnamed records and likely misclassifications (e.g., an RV service tagged as a cafe).")

st.sidebar.markdown("---")
st.sidebar.subheader("♿ Accessibility settings")
access_category = st.sidebar.selectbox(
    "Category for access layer", all_categories,
    index=all_categories.index("Grocery Store") if "Grocery Store" in all_categories else 0,
    help="The shaded grid on the map shows distance to the nearest amenity of this type.")
threshold = st.sidebar.slider(
    "Acceptable distance (miles, straight-line)", 0.5, 10.0, 3.0, 0.5,
    help="Areas farther than this from the nearest amenity are treated as under-served.")
grid_spacing = st.sidebar.select_slider(
    "Analysis grid spacing (miles)", options=[0.2, 0.25, 0.4, 0.5, 0.75, 1.0], value=0.4,
    help="Smaller spacing = finer detail but slower calculations.")

st.sidebar.markdown("---")
st.sidebar.subheader("🗺️ Map layers")
show_boundary = st.sidebar.checkbox("Vail boundary", True)
show_points = st.sidebar.checkbox("Amenity locations", True)
show_grid = st.sidebar.checkbox("Accessibility grid (distance shading)", True)
show_sites = st.sidebar.checkbox("Suggested new sites", True)
basemap = st.sidebar.selectbox("Basemap", ["open-street-map", "carto-positron", "carto-darkmatter"])

# ---------------------------------------------------------------------------
# Apply filters
# ---------------------------------------------------------------------------
filtered = amenities[amenities["category"].isin(selected_categories)].copy()
if location_filter == "Inside Vail only":
    filtered = filtered[filtered["location"] == "Inside Vail"]
elif location_filter == "Outside Vail only":
    filtered = filtered[filtered["location"] == "Outside Vail"]
if exclude_flagged:
    filtered = filtered[~filtered["review_required"]]

# Accessibility is always measured against *all* reachable amenities of the
# chosen category (location filter not applied) unless the user restricts it.
access_pool = amenities if not exclude_flagged else amenities[~amenities["review_required"]]
if location_filter == "Inside Vail only":
    access_pool = access_pool[access_pool["location"] == "Inside Vail"]

grid = build_grid(BOUNDARY_FILE, grid_spacing)
access_amenities = access_pool[access_pool["category"] == access_category]
grid_dist = va.nearest_distance(grid, access_amenities)
grid = grid.assign(distance_mi=np.round(grid_dist, 2))
current_cov = va.coverage_share(grid_dist, threshold)

# ---------------------------------------------------------------------------
# Header and key indicators
# ---------------------------------------------------------------------------
st.title("Vail, Arizona — Amenity Access & Community Development Dashboard")
st.markdown(
    "**Guiding question:** *Where could additional stores and services most improve "
    "geographic access for Vail residents?* Explore mapped amenities from OpenStreetMap, "
    "measure how far each part of Vail is from everyday services, and test where a new "
    "amenity would help the most. Open the **❓ Guide** tab for step-by-step help.")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Vail population (ACS 2020–24)", f"{int(vail['population']):,}")
k2.metric("Median household income", f"${int(vail['median_household_income']):,}")
k3.metric("Amenities shown", f"{len(filtered):,}",
          help="After applying the sidebar filters.")
inside_n = int((filtered["location"] == "Inside Vail").sum())
k4.metric("Inside Vail boundary", f"{inside_n:,}",
          f"{va.per_10k(inside_n, vail['population'])} per 10k residents", delta_color="off")
k5.metric(f"Vail within {threshold:g} mi of a {access_category.lower()}",
          f"{100 * current_cov:.0f}%", help="Share of Vail's land area (grid points).")

tabs = st.tabs(["🗺️ Map", "📊 Access analysis", "📍 What-if sites",
                "👥 Community comparison", "📈 Trends", "📄 Data", "❓ Guide"])

# ---------------------------------------------------------------------------
# Tab 1 — interactive map
# ---------------------------------------------------------------------------
suggestions = greedy_sites(grid[["longitude", "latitude"]], grid_dist, threshold, 3)

with tabs[0]:
    st.info(f"**How to read this map:** shaded squares cover Vail and show straight-line distance "
            f"to the nearest **{access_category.lower()}** (yellow = close, purple = far). "
            "Coloured dots are amenities — hover for details. Scroll or pinch to zoom, drag to pan, "
            "and click legend items to hide/show layers.", icon="💡")

    fig = go.Figure()
    if show_boundary:
        for poly in polygons:
            ring = poly[0]
            fig.add_trace(go.Scattermap(
                lon=[p[0] for p in ring], lat=[p[1] for p in ring], mode="lines",
                fill="toself", fillcolor="rgba(70,130,180,0.08)",
                line=dict(color="steelblue", width=2), name="Vail boundary",
                hoverinfo="skip", showlegend=(poly is polygons[0])))
    if show_grid and len(grid):
        capped = np.minimum(grid["distance_mi"].to_numpy(), 12)
        fig.add_trace(go.Scattermap(
            lon=grid["longitude"], lat=grid["latitude"], mode="markers",
            marker=dict(size=7, color=capped, colorscale="Viridis_r", opacity=0.55,
                        cmin=0, cmax=max(threshold * 2, 1),
                        colorbar=dict(title="Miles to<br>nearest", x=1.0, len=0.6)),
            customdata=grid[["distance_mi"]],
            hovertemplate=f"Distance to nearest {access_category.lower()}: "
                          "%{customdata[0]:.2f} mi<extra>Access grid</extra>",
            name=f"Access grid ({access_category})"))
    if show_points:
        for cat in selected_categories:
            sub = filtered[filtered["category"] == cat]
            if sub.empty:
                continue
            fig.add_trace(go.Scattermap(
                lon=sub["longitude"], lat=sub["latitude"], mode="markers",
                marker=dict(size=12, color=CATEGORY_COLORS.get(cat, "#333")),
                customdata=np.stack([sub["name"], sub["category"], sub["location"],
                                     np.where(sub["review_required"], "Yes", "No")], axis=-1),
                hovertemplate="<b>%{customdata[0]}</b><br>Type: %{customdata[1]}"
                              "<br>Location: %{customdata[2]}<br>Needs review: %{customdata[3]}"
                              "<br>(%{lat:.4f}, %{lon:.4f})<extra></extra>",
                name=cat))
    if show_sites and len(suggestions):
        fig.add_trace(go.Scattermap(
            lon=suggestions["longitude"], lat=suggestions["latitude"], mode="markers+text",
            marker=dict(size=20, color="crimson", opacity=0.85),
            text=[f"#{r}" for r in suggestions["Rank"]], textposition="top right",
            customdata=suggestions[["Rank", "Coverage after (%)"]],
            hovertemplate=f"<b>Suggested new {access_category.lower()} #%{{customdata[0]}}</b>"
                          "<br>Vail coverage after adding: %{customdata[1]}%<extra></extra>",
            name="Suggested sites"))

    min_lon, min_lat, max_lon, max_lat = va.boundary_bounds(polygons)
    fig.update_layout(
        map=dict(style=basemap, zoom=10.3,
                 center=dict(lat=(min_lat + max_lat) / 2, lon=(min_lon + max_lon) / 2)),
        height=650, margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
    )
    show_fig(fig)
    st.caption("Map data © OpenStreetMap contributors (ODbL). Distances are straight-line, "
               "not driving routes. The boundary comes from OpenStreetMap geocoding of Vail CDP.")

# ---------------------------------------------------------------------------
# Tab 2 — access analysis charts
# ---------------------------------------------------------------------------
with tabs[1]:
    st.subheader("How many amenities are inside vs. outside Vail?")
    counts = (filtered.groupby(["category", "location"]).size()
              .reset_index(name="count"))
    if counts.empty:
        st.warning("No amenities match the current filters.")
    else:
        bar = px.bar(counts, y="category", x="count", color="location", orientation="h",
                     color_discrete_map={"Inside Vail": "steelblue", "Outside Vail": "lightgray"},
                     labels={"count": "Mapped amenities", "category": ""},
                     hover_data={"count": True, "location": True})
        bar.update_layout(height=380, legend_title_text="", barmode="stack",
                          margin=dict(l=0, r=0, t=10, b=0))
        show_fig(bar)
        st.caption("Most everyday services sit outside the boundary — along Houghton Road "
                   "and I-10 — so residents depend on neighbouring areas.")

    st.subheader(f"Share of Vail within {threshold:g} miles of each amenity type")
    table = va.category_access_table(grid, access_pool, selected_categories or all_categories, threshold)
    cov_col = f"% of Vail within {threshold:g} mi"
    cov_fig = px.bar(table.sort_values(cov_col), x=cov_col, y="Category", orientation="h",
                     text=cov_col, color=cov_col, color_continuous_scale="RdYlGn", range_color=(0, 100))
    cov_fig.add_vline(x=50, line_dash="dot", annotation_text="Half of Vail",
                      annotation_position="top")
    cov_fig.update_layout(height=360, coloraxis_showscale=False, margin=dict(l=0, r=0, t=30, b=0))
    show_fig(cov_fig)
    show_table(table)

    st.subheader("How coverage grows as the acceptable distance increases")
    thresholds = np.arange(0.5, 10.5, 0.5)
    curve_rows = []
    for cat in (selected_categories or all_categories):
        d = va.nearest_distance(grid, access_pool[access_pool["category"] == cat])
        curve_rows += [{"Category": cat, "Miles": t, "% of Vail covered": 100 * va.coverage_share(d, t)}
                       for t in thresholds]
    line = px.line(pd.DataFrame(curve_rows), x="Miles", y="% of Vail covered", color="Category",
                   markers=True, color_discrete_map=CATEGORY_COLORS)
    line.add_vline(x=threshold, line_dash="dash", annotation_text="Your threshold")
    line.update_layout(height=400, margin=dict(l=0, r=0, t=30, b=0), yaxis_range=[0, 105])
    show_fig(line)
    st.caption("A steep curve means a small increase in travel distance reaches many more "
               "residents; a flat, low curve signals a genuine service gap.")

# ---------------------------------------------------------------------------
# Tab 3 — what-if site evaluation
# ---------------------------------------------------------------------------
with tabs[2]:
    st.subheader(f"Where would a new {access_category.lower()} help most?")
    st.markdown(
        "The **suggested sites** below come from a greedy *maximal-coverage* search: each grid "
        "point inside Vail is tested as a hypothetical location, and the one that brings the most "
        "additional area within your distance threshold is chosen, then the next, and so on.")
    n_sites = st.slider("Number of new sites to suggest", 1, 5, 3)
    sugg = greedy_sites(grid[["longitude", "latitude"]], grid_dist, threshold, n_sites)
    show_table(sugg)

    st.markdown("#### Test your own location")
    st.caption("Enter coordinates (e.g., from a parcel being considered for development). "
               "The defaults are the #1 suggested site.")
    c1, c2 = st.columns(2)
    lat_in = c1.number_input("Latitude", value=float(sugg.iloc[0]["latitude"]), format="%.5f")
    lon_in = c2.number_input("Longitude", value=float(sugg.iloc[0]["longitude"]), format="%.5f")
    new_d = np.minimum(grid_dist, va.haversine_miles(grid["latitude"], grid["longitude"],
                                                     [lat_in], [lon_in])[:, 0])
    m1, m2, m3 = st.columns(3)
    m1.metric("Coverage now", f"{100 * current_cov:.1f}%")
    m2.metric("Coverage with your site", f"{100 * va.coverage_share(new_d, threshold):.1f}%",
              f"{100 * (va.coverage_share(new_d, threshold) - current_cov):+.1f} pts")
    finite_now = grid_dist[np.isfinite(grid_dist)]
    m3.metric("Mean distance", f"{new_d.mean():.2f} mi",
              f"{new_d.mean() - finite_now.mean():+.2f} mi" if len(finite_now) else None,
              delta_color="inverse")
    inside = va.points_in_boundary([lon_in], [lat_in], polygons)[0]
    if not inside:
        st.warning("That point is outside the Vail boundary — results still apply, "
                   "but check that the location is realistic.")

    compare = pd.DataFrame({"Distance (mi)": np.concatenate([grid_dist, new_d]),
                            "Scenario": ["Current"] * len(grid) + ["With your site"] * len(grid)})
    hist = px.histogram(compare[np.isfinite(compare["Distance (mi)"])], x="Distance (mi)",
                        color="Scenario", barmode="overlay", nbins=30, opacity=0.65,
                        labels={"count": "Grid points"})
    hist.add_vline(x=threshold, line_dash="dash", annotation_text="Threshold")
    hist.update_layout(height=350, margin=dict(l=0, r=0, t=30, b=0), yaxis_title="Grid points")
    show_fig(hist)
    st.caption("Suggestions consider distance only — not zoning, land availability, traffic, or "
               "market demand. Treat them as starting points for discussion, not final decisions.")

# ---------------------------------------------------------------------------
# Tab 4 — demographic comparison with Arizona communities
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("How does Vail compare with other Arizona communities?")
    if census is None:
        st.warning("Census file not found. Run notebook Section 1.9 to create "
                   "`data/raw/arizona_communities_acs2024.csv`.")
    else:
        valid = census.dropna(subset=["median_household_income", "median_age"]).copy()
        valid = valid[valid["population"] > 0]
        c1, c2 = st.columns(2)
        pop_min, pop_max = c1.select_slider(
            "Population range (demographic group)",
            options=[0, 1000, 2500, 5000, 10000, 25000, 50000, 100000, 2_000_000],
            value=(5000, 50000))
        inc_min, inc_max = c2.slider(
            "Median household income range ($)", 0, 260_000, (60_000, 260_000), step=5_000)
        group = valid[valid["population"].between(pop_min, pop_max)
                      & valid["median_household_income"].between(inc_min, inc_max)].copy()
        group["Community"] = np.where(group["NAME"].str.startswith("Vail CDP,"), "Vail", "Other")

        scatter = px.scatter(
            group, x="population", y="median_household_income", color="Community",
            size="households", size_max=30, log_x=True, hover_name="short_name",
            color_discrete_map={"Vail": "crimson", "Other": "steelblue"},
            hover_data={"median_age": True, "households": ":,", "population": ":,",
                        "median_household_income": ":$,.0f", "Community": False},
            labels={"population": "Population (log scale)",
                    "median_household_income": "Median household income ($)"})
        scatter.update_layout(height=450, margin=dict(l=0, r=0, t=10, b=0))
        if "Vail" in group["Community"].values:
            scatter.add_annotation(x=np.log10(vail["population"]), y=vail["median_household_income"],
                                   text="Vail", showarrow=True, arrowhead=2, ax=30, ay=-30)
        show_fig(scatter)
        st.caption(f"{len(group)} communities match the selected demographic group.")

        st.markdown("#### Most statistically similar communities to Vail")
        feats = ["population", "median_household_income", "median_age", "persons_per_household"]
        base = valid.dropna(subset=feats).copy()
        base = base[base["population"] >= 1000]
        X = base[feats].copy()
        X["population"] = np.log10(X["population"])
        z = (X - X.mean()) / X.std()
        is_vail = base["NAME"].str.startswith("Vail CDP,")
        if is_vail.any():
            vz = z[is_vail].iloc[0]
            base["Similarity distance"] = np.sqrt(((z - vz) ** 2).sum(axis=1)).round(2)
            peers = (base[~is_vail].nsmallest(10, "Similarity distance")
                     [["short_name", "population", "median_household_income", "median_age",
                       "persons_per_household", "Similarity distance"]]
                     .rename(columns={"short_name": "Community"}))
            peers["persons_per_household"] = peers["persons_per_household"].round(2)
            show_table(peers)
            st.caption("Similarity uses standardized log-population, income, median age and "
                       "household size (lower = more similar). These peers can serve as benchmarks "
                       "when OpenStreetMap amenity counts are collected for them.")

# ---------------------------------------------------------------------------
# Tab 5 — trends across snapshots
# ---------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Mapped amenities over time")
    history = load_snapshot_history(tuple(str(p) for p in snapshots))
    if history.empty or history["snapshot"].nunique() < 2:
        st.info("Only one dated snapshot is available so far. Re-run the notebook's data "
                "retrieval (Sections 1.5–1.8) periodically; each run adds a snapshot and this "
                "chart will show how mapped amenities change.", icon="⏳")
    if not history.empty:
        trend = (history[history["category"].isin(selected_categories)]
                 .groupby(["snapshot", "category"]).size().reset_index(name="count"))
        tfig = px.line(trend, x="snapshot", y="count", color="category", markers=True,
                       color_discrete_map=CATEGORY_COLORS,
                       labels={"snapshot": "Snapshot date (UTC)", "count": "Mapped amenities"})
        tfig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0))
        show_fig(tfig)

# ---------------------------------------------------------------------------
# Tab 6 — underlying data
# ---------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Underlying data")
    st.markdown("**Amenities (after filters)**")
    show_table(filtered[["name", "category", "location", "latitude", "longitude",
                         "review_required"]].sort_values(["category", "name"]))
    st.download_button("⬇️ Download filtered amenities (CSV)",
                       filtered.to_csv(index=False), "vail_amenities_filtered.csv", "text/csv")
    st.markdown(f"**Accessibility grid — distance to nearest {access_category.lower()}**")
    show_table(grid.sort_values("distance_mi", ascending=False).head(200))
    st.download_button("⬇️ Download accessibility grid (CSV)",
                       grid.to_csv(index=False), "vail_access_grid.csv", "text/csv")
    if census is not None:
        st.markdown("**Arizona places — ACS 2020–2024 five-year estimates**")
        show_table(census.drop(columns=["short_name"]))

# ---------------------------------------------------------------------------
# Tab 7 — user guide
# ---------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Quick guide")
    st.markdown("""
**Purpose.** Help residents, planners, and businesses see where everyday amenities are, which
parts of Vail are farthest from them, and where new development could improve access.

**1 · Choose what to look at (sidebar).** Pick a *data snapshot* (time period), the amenity
*categories*, and whether to show amenities inside Vail, outside, or both.

**2 · Read the map.** Shaded squares cover Vail; colour shows distance to the nearest amenity of
the type picked under *Category for access layer*. Hover over any dot or square for details.
Zoom with the scroll wheel or a pinch; drag to pan; click legend entries to toggle layers.

**3 · Compare categories (📊 Access analysis).** Bars show the share of Vail within your chosen
distance. The line chart shows how that share grows as the distance grows.

**4 · Test locations (📍 What-if sites).** See the suggested sites or type in your own
coordinates to see how much coverage would improve.

**5 · Benchmark (👥 Community comparison).** Filter Arizona communities by population and
income, and see which are most similar to Vail.

**6 · Inspect and download data (📄 Data).**

**Metrics**
- *Distance to nearest* — straight-line miles from a grid point to the closest amenity.
- *% of Vail within X mi* — share of evenly spaced grid points (≈ land area) within the threshold.
- *Per 10k residents* — amenity count ÷ ACS population × 10,000.

**Data sources.** OpenStreetMap (via OSMnx/Overpass; © OpenStreetMap contributors, ODbL) and
U.S. Census Bureau ACS 2020–2024 5-year estimates.

**Limitations.** OSM can be incomplete; distances are straight-line; grid points measure area,
not where people actually live; suggested sites ignore zoning, land cost and demand.
""")
