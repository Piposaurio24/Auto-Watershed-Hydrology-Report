"""Get the terrain of the three test basins, check it and draw it (step 4).

    python scripts/terrain.py

About a minute the first time, then a few seconds: the terrain is kept in data/cache/. Writes
data/test_basins/terrain.csv and docs/figures/terrain.png. Needs scripts/test_basins.py to have run.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LightSource, LinearSegmentedColormap
from rasterio.features import geometry_mask
from shapely.geometry import Point

from hydroreport import dem
from hydroreport.config import load_study

ROOT = Path(__file__).resolve().parent.parent
SAVED = ROOT / "data" / "test_basins"
FIGURE = ROOT / "docs" / "figures" / "terrain.png"
SLUGS = ("big_arroyo", "rock_creek", "lena_gulch")

# Published by the USGS: each gauge's elevation (ft), and the basin's mean slope (%) from SIR 2016-5099 table 1,
# which leaves Lena Gulch out.
GAUGE_FT = {"big_arroyo": 5288, "rock_creek": 6390, "lena_gulch": 5610}
SLOPE_PCT = {"big_arroyo": 6.14, "rock_creek": 48.2}


def check(slug: str) -> dict:
    """Prepare one basin's terrain and measure it inside the StreamStats outline."""
    study = load_study(ROOT / "studies" / f"{slug}.yaml")
    terrain = dem.prepare(study)
    basin = gpd.read_file(SAVED / "basins.geojson").set_index("slug").loc[[slug]].to_crs(study.crs)
    outlet = gpd.GeoSeries([Point(study.lon, study.lat)], crs=4326).to_crs(study.crs).iloc[0]
    with rasterio.open(terrain.ground) as source:
        ground, transform, bounds = source.read(1).astype("float64"), source.transform, source.bounds
    with rasterio.open(terrain.drained) as source:
        drained = source.read(1)
    inside = ~geometry_mask(basin.geometry, ground.shape, transform)
    change = (drained - ground)[inside]
    edits = gpd.GeoDataFrame(dem.large_edits(terrain), columns=["lat", "lon", "feet"])
    points = gpd.GeoSeries(gpd.points_from_xy(edits.lon, edits.lat), crs=4326).to_crs(study.crs)
    edits = edits[points.within(basin.geometry.iloc[0].buffer(dem.CELL))]
    down, right = np.gradient(ground, dem.CELL)
    x0, y0, x1, y1 = basin.total_bounds
    margin = min(x0 - bounds.left, y0 - bounds.bottom, bounds.right - x1, bounds.top - y1)
    row, col = rasterio.transform.rowcol(transform, outlet.x, outlet.y)
    return {
        "slug": slug,
        "outlet_ft": round(ground[row, col]),
        "gauge_ft": GAUGE_FT[slug],
        "slope_pct": round(float(100 * np.hypot(down, right)[inside].mean()), 1),
        "published_slope_pct": SLOPE_PCT.get(slug),
        "lowest_ft": round(ground[inside].min()),
        "highest_ft": round(ground[inside].max()),
        "margin_miles": round(margin / 5280, 1),
        "pits_before": int((dem.pits(ground) & inside).sum()),
        "pits_after": int((dem.pits(drained) & inside).sum()),
        "changed_pct": round(float(100 * (np.abs(change) > 0.1).mean()), 2),
        "deepest_cut_ft": round(float(-change.min()), 1),
        "highest_fill_ft": round(float(change.max()), 1),
        "edits_over_20_ft": "; ".join(f"{e.feet:+.0f} at {e.lat:.4f} {e.lon:.4f}" for e in edits.itertuples()),
        "tiles": " ".join(f"{t['tile']}" for t in terrain.source["tiles"]),
        "retrieved": terrain.source["retrieved"],
    }


def draw() -> None:
    """Shaded relief of each basin and its surroundings, at one scale, each colored over its own range of heights."""
    basins = gpd.read_file(SAVED / "basins.geojson").set_index("slug")
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), dpi=220, layout="constrained")
    light = LightSource(azdeg=315, altdeg=45)
    earth = LinearSegmentedColormap.from_list("earth", ["#8fa97c", "#d9cfa3", "#b08d62", "#f4f1ec"])
    half = 4.3 * 5280
    for ax, slug in zip(axes, SLUGS, strict=True):
        study = load_study(ROOT / "studies" / f"{slug}.yaml")
        shape = basins.loc[[slug]].to_crs(study.crs)
        x0, y0, x1, y1 = shape.total_bounds
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        with rasterio.open(dem.prepare(study).ground) as source:
            window = source.window(cx - half, cy - half, cx + half, cy + half).round_offsets().round_lengths()
            ground, extent = source.read(1, window=window), source.window_bounds(window)
        relief = light.shade(ground, cmap=earth, vert_exag=2, dx=dem.CELL, dy=dem.CELL, blend_mode="soft")
        ax.imshow(relief, extent=(extent[0], extent[2], extent[1], extent[3]))
        shape.boundary.plot(ax=ax, color="#ffffff", lw=2.4)
        shape.boundary.plot(ax=ax, color="#c4472b", lw=1.3)
        outlet = gpd.GeoSeries([Point(study.lon, study.lat)], crs=4326).to_crs(study.crs).iloc[0]
        ax.plot(outlet.x, outlet.y, "o", color="#c4472b", mec="#ffffff", ms=6)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.axis("off")
        ax.set_title(
            f"{study.name}\n{ground.min():,.0f} to {ground.max():,.0f} ft", fontsize=8.5, color="#191919", y=1.0
        )
    left, bottom = axes[0].get_xlim()[0], axes[0].get_ylim()[0]
    axes[0].plot([left + 1500, left + 1500 + 2 * 5280], [bottom + 1500] * 2, color="#ffffff", lw=3)
    axes[0].text(left + 1500 + 5280, bottom + 2100, "2 miles", color="#ffffff", fontsize=8, ha="center")
    fig.savefig(FIGURE)
    plt.close(fig)


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        table = pd.DataFrame(pool.map(check, SLUGS))
    table.to_csv(SAVED / "terrain.csv", index=False, lineterminator="\n")
    print(table.set_index("slug").T.to_string())
    draw()
    print(f"wrote {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
