"""Save what the USGS and NOAA know about the three test basins, and draw them (step 2).

    python scripts/test_basins.py            # download, save and draw, under a minute
    python scripts/test_basins.py --draw     # only redraw, from the saved files

Writes data/test_basins/ and docs/figures/test_basins.png. The project's own results are checked against these files,
so they are kept in Git.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from shapely.geometry import Point

from hydroreport import rain, usgs
from hydroreport.config import Study, load_study

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "test_basins"
FIGURE = ROOT / "docs" / "figures" / "test_basins.png"
SLUGS = ("big_arroyo", "rock_creek", "lena_gulch")
SOILS = "https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest"

# Drainage area (sq mi) and elevation (ft) the USGS publishes for each gauge.
GAUGES = {"07120620": (15.4, 5288), "07105945": (6.77, 6390), "06719560": (9.06, 5610)}

# Inputs of the regression equations as the USGS published them for these gauges: SIR 2016-5099 table 1 (rain, clay,
# elevation, slope) and SIR 2009-5136 table 1 (yearly precipitation). Lena Gulch is in neither report, so its rain and
# clay are worked out below, by a method checked against the two that are.
PUBLISHED = {
    "07120620": {"I6H100Y": 3.82, "STATSCLAY": 26.0},
    "07105945": {"I6H100Y": 3.91, "STATSCLAY": 22.8, "BSLDEM10M": 48.2, "PRECIP": 22.5},
}

# Flood frequency at the gauge, SIR 2016-5099 appendix 3: 2, 5, 10, 25, 50, 100, 200 and 500 years, cfs.
FREQUENCY = {
    "07120620": (56.0, 250, 518, 1090, 1720, 2560, 3650, 5520),
    "07105945": (39.9, 133, 260, 547, 900, 1430, 2200, 3750),
}


def soil_query(query: str) -> pd.DataFrame:
    reply = requests.post(SOILS, json={"query": query, "format": "JSON+COLUMNNAME"}, timeout=60)
    reply.raise_for_status()
    head, *rows = reply.json()["Table"]
    return pd.DataFrame(rows, columns=head)


def clay_percent(basin) -> float:
    """Mean clay content under the basin from STATSGO, the general soil map: by depth, then component, then area."""
    area = f"geometry::STGeomFromText('{basin.simplify(1e-4).wkt}', 4326)"
    units = soil_query(
        f"SELECT mukey, SUM(mupolygongeo.STIntersection({area}).STArea()) AS part FROM gsmmupolygon "
        f"WHERE mupolygongeo.STIntersects({area}) = 1 GROUP BY mukey"
    )
    part = units.set_index("mukey").part.astype(float)
    keys = ",".join(f"'{k}'" for k in part.index)
    layers = soil_query(
        "SELECT c.mukey, c.cokey, c.comppct_r AS pct, h.hzdepb_r - h.hzdept_r AS thick, h.claytotal_r AS clay "
        f"FROM component c JOIN chorizon h ON h.cokey = c.cokey WHERE c.mukey IN ({keys})"
    )
    layers = layers.astype({"pct": float, "thick": float, "clay": float}).dropna()
    layers["weighted"] = layers.thick * layers.clay
    soils = layers.groupby(["mukey", "cokey"]).agg(pct=("pct", "first"), t=("thick", "sum"), w=("weighted", "sum"))
    soils["clay"] = soils.w / soils.t * soils.pct
    unit = soils.groupby("mukey")[["clay", "pct"]].sum()
    clay = unit.clay / unit.pct
    return float((clay * part[clay.index]).sum() / part[clay.index].sum())


def mean_rain(basin, hours: float, years: int) -> float:
    """Atlas 14 depth averaged over points spread across the basin."""
    x0, y0, x1, y1 = basin.bounds
    points = [Point(x, y) for x in np.linspace(x0, x1, 5) for y in np.linspace(y0, y1, 5)]
    return float(np.mean([rain.depth(rain.atlas14(p.y, p.x), hours, years) for p in points if basin.contains(p)]))


def look_up(study: Study) -> dict:
    basin = usgs.delineate(study.lat, study.lon)
    area = usgs.area_sqmi(basin)
    published_area, elevation = GAUGES[study.gauge]
    rainfall, clay = mean_rain(basin, 6, 100), clay_percent(basin)
    inputs = {"DRNAREA": area, "OUTLETELEV": elevation, "I6H100Y": rainfall, "STATSCLAY": clay}
    inputs |= PUBLISHED.get(study.gauge, {})
    centre = basin.centroid
    table = rain.atlas14(centre.y, centre.x)
    return {
        "basin": {
            "slug": study.slug,
            "name": study.name,
            "gauge": study.gauge,
            "published_sqmi": published_area,
            "streamstats_sqmi": round(area, 2),
            "computed_6h_100yr_in": round(rainfall, 2),
            "computed_clay_pct": round(clay, 1),
            "geometry": basin,
        },
        "peaks": usgs.annual_peaks(study.gauge),
        "regression": [{"gauge": study.gauge, **row} for row in usgs.regression_peaks(basin, inputs)],
        "rain": [
            {"gauge": study.gauge, "hours": round(h, 4), "years": t, "depth_in": rain.depth(table, h, t)}
            for h in rain.DURATIONS
            for t in rain.RETURN_PERIODS
        ],
    }


def save(found: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    basins = gpd.GeoDataFrame([f["basin"] for f in found], crs=4326)
    basins.to_file(OUT / "basins.geojson", driver="GeoJSON", COORDINATE_PRECISION=6)
    for name in ("peaks", "regression", "rain"):
        rows = pd.DataFrame([row for f in found for row in f[name]])
        rows.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
    frequency = [
        {"gauge": gauge, "years": years, "cfs": q}
        for gauge, flows in FREQUENCY.items()
        for years, q in zip(usgs.RETURN_PERIODS.values(), flows, strict=True)
    ]
    pd.DataFrame(frequency).to_csv(OUT / "gauge_frequency.csv", index=False, lineterminator="\n")


def draw() -> None:
    """The three outlines at one scale, with each gauge's yearly peaks under it."""
    basins = gpd.read_file(OUT / "basins.geojson").set_index("slug").loc[list(SLUGS)]
    peaks = pd.read_csv(OUT / "peaks.csv", dtype={"site": str})
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.0), dpi=220, height_ratios=(1.5, 1))
    for col, (slug, basin) in enumerate(basins.iterrows()):
        study = load_study(ROOT / "studies" / f"{slug}.yaml")
        shape = gpd.GeoSeries([basin.geometry], crs=4326).to_crs(study.crs)
        outlet = gpd.GeoSeries([Point(study.lon, study.lat)], crs=4326).to_crs(study.crs).iloc[0]
        x0, y0, x1, y1 = shape.total_bounds / 5280
        top, bottom = axes[0, col], axes[1, col]
        shape.scale(1 / 5280, 1 / 5280, origin=(0, 0)).plot(ax=top, color="#d4e5fa", edgecolor="#257de0", lw=1.2)
        top.plot(outlet.x / 5280, outlet.y / 5280, "o", color="#c4472b", ms=5)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        top.set_xlim(cx - 4.2, cx + 4.2)
        top.set_ylim(cy - 4.4, cy + 4.0)
        top.set_aspect("equal")
        top.axis("off")
        top.set_title(f"{study.name}\n{basin.streamstats_sqmi:.1f} sq mi", fontsize=9, color="#191919")
        if col == 0:
            top.plot([cx - 4, cx - 2], [cy - 4.1] * 2, color="#191919", lw=2)
            top.text(cx - 3, cy - 3.95, "2 miles", fontsize=7.5, ha="center", va="bottom", color="#191919")
        mine = peaks[peaks.site == study.gauge]
        bottom.bar(mine.date.str[:4].astype(int), mine.cfs, color="#257de0", width=0.8)
        bottom.tick_params(colors="#666666", labelsize=7.5)
        for side in ("top", "right"):
            bottom.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            bottom.spines[side].set_color("#999999")
        if col == 0:
            bottom.set_ylabel("Yearly peak (cfs)", fontsize=8, color="#666666")
    fig.tight_layout()
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE)
    plt.close(fig)


def main() -> None:
    if "--draw" not in sys.argv:
        studies = [load_study(ROOT / "studies" / f"{slug}.yaml") for slug in SLUGS]
        with ThreadPoolExecutor(3) as pool:  # StreamStats allows four requests at once
            found = list(pool.map(look_up, studies))
        save(found)
        print(pd.DataFrame([f["basin"] for f in found]).drop(columns="geometry").to_string(index=False))
    draw()
    print(f"wrote {OUT.relative_to(ROOT)} and {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
