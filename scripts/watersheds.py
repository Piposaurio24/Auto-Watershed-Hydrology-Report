"""Trace the three test basins, compare them with StreamStats and draw them (step 5).

    python scripts/watersheds.py

Under a minute. Writes data/test_basins/watersheds.csv, data/test_basins/traced.geojson and docs/figures/watersheds.png.
Needs scripts/test_basins.py to have run.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import rasterio
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D

from hydroreport import delineate, dem, morph
from hydroreport.config import load_study

ROOT = Path(__file__).resolve().parent.parent
SAVED = ROOT / "data" / "test_basins"
FIGURE = ROOT / "docs" / "figures" / "watersheds.png"
SLUGS = ("big_arroyo", "rock_creek", "lena_gulch")
OURS, THEIRS, WATER, PATH = "#174f91", "#c4472b", "#257de0", "#191919"


def check(slug: str) -> tuple[dict, delineate.Watershed]:
    """Trace one basin and measure it against the StreamStats outline."""
    study = load_study(ROOT / "studies" / f"{slug}.yaml")
    found = delineate.trace(study, dem.prepare(study))
    row = gpd.read_file(SAVED / "basins.geojson").set_index("slug").loc[[slug]].to_crs(study.crs).iloc[0]
    ours, theirs = found.outline, row.geometry
    return {
        "slug": slug,
        "traced_sqmi": round(found.area_sqmi, 2),
        "streamstats_sqmi": row.streamstats_sqmi,
        "usgs_sqmi": row.published_sqmi,
        "difference_pct": round(100 * (found.area_sqmi / row.streamstats_sqmi - 1), 1),
        "only_traced_sqmi": round(ours.difference(theirs).area / delineate.SQ_MILE, 2),
        "only_streamstats_sqmi": round(theirs.difference(ours).area / delineate.SQ_MILE, 2),
        "overlap_pct": round(100 * ours.intersection(theirs).area / ours.union(theirs).area, 1),
        "contributing_sqmi": round(found.contributing_sqmi, 2),
        "hollow_depth_ft": round(max((h.depth_ft for h in found.hollows), default=0)),
        "hollow_acre_ft": round(sum(h.volume_acre_ft for h in found.hollows)),
        "flow_path_miles": round(found.flow_path.simplify(morph.SMOOTH).length / morph.MILE, 2),
        "outlet_moved_ft": round(found.moved_ft),
        "warnings": "; ".join(found.warnings),
    }, found


def draw(traced: dict[str, delineate.Watershed]) -> None:
    basins = gpd.read_file(SAVED / "basins.geojson").set_index("slug")
    light = LightSource(azdeg=315, altdeg=45)
    half = 3.6 * 5280
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.95), dpi=220, layout="constrained")
    for ax, (slug, found) in zip(axes, traced.items(), strict=True):
        study = load_study(ROOT / "studies" / f"{slug}.yaml")
        theirs = basins.loc[[slug]].to_crs(study.crs)
        x0, y0, x1, y1 = theirs.total_bounds
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        with rasterio.open(dem.prepare(study).ground) as source:
            window = source.window(cx - half, cy - half, cx + half, cy + half).round_offsets().round_lengths()
            ground, (w, s, e, n) = source.read(1, window=window), source.window_bounds(window)
        ax.imshow(light.hillshade(ground, vert_exag=2, dx=30, dy=30), cmap="gray", vmin=-1.2, extent=(w, e, s, n))
        layers = gpd.GeoSeries([found.outline], crs=study.crs)
        layers.plot(ax=ax, color=WATER, alpha=0.18)
        if found.closed.any():
            closed = gpd.GeoSeries([delineate.outline(found.closed, found.transform)])
            closed.plot(ax=ax, facecolor="#f2c14e", edgecolor="#8a6400", lw=0.5, alpha=0.85)
        gpd.GeoSeries(found.streams).plot(ax=ax, color=WATER, lw=0.6)
        gpd.GeoSeries([found.flow_path]).plot(ax=ax, color=PATH, lw=1.1)
        layers.boundary.plot(ax=ax, color=OURS, lw=1.5)
        theirs.boundary.plot(ax=ax, color=THEIRS, lw=0.9, ls=(0, (3, 1.5)))
        ax.plot(*found.outlet_point.xy, "o", color=PATH, mec="#ffffff", ms=5)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.axis("off")
        ax.set_title(f"{study.name}\n{found.area_sqmi:.2f} sq mi", fontsize=8.5, color="#191919", y=1.0)
    key = [
        Line2D([], [], color=OURS, lw=1.5, label="Traced"),
        Line2D([], [], color=THEIRS, lw=0.9, ls=(0, (3, 1.5)), label="StreamStats"),
        Line2D([], [], color=WATER, lw=0.8, label="Streams"),
        Line2D([], [], color=PATH, lw=1.1, label="Longest flow path"),
        Line2D([], [], color="#f2c14e", lw=5, label="Drains to a quarry"),
    ]
    fig.legend(handles=key, loc="outside lower center", ncol=5, fontsize=7.5, frameon=False)
    fig.savefig(FIGURE)
    plt.close(fig)


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        rows, found = zip(*pool.map(check, SLUGS), strict=True)
    table = pd.DataFrame(rows)
    table.to_csv(SAVED / "watersheds.csv", index=False, lineterminator="\n")
    print(table.set_index("slug").T.to_string())
    traced = dict(zip(SLUGS, found, strict=True))
    lines = [
        gpd.GeoDataFrame(
            {"slug": [slug] * 2, "what": ["outline", "flow path"]}, geometry=[w.outline, w.flow_path], crs=w.crs
        )
        for slug, w in traced.items()
    ]
    layers = pd.concat([part.to_crs(4326) for part in lines])
    layers.to_file(SAVED / "traced.geojson", driver="GeoJSON", COORDINATE_PRECISION=6)
    draw(traced)
    print(f"wrote {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
