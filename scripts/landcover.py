"""Map the land cover of the three test basins and match it to TR-55's tables (step 7).

    python scripts/landcover.py

Under a minute, and a minute more the first time. Writes land_cover.csv and ground_cover.csv in data/test_basins/, and
docs/figures/land_cover.png.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from rasterio.warp import reproject

from hydroreport import cover, delineate, dem
from hydroreport.config import load_study

ROOT = Path(__file__).resolve().parent.parent
SAVED = ROOT / "data" / "test_basins"
FIGURE = ROOT / "docs" / "figures" / "land_cover.png"
SLUGS = ("big_arroyo", "rock_creek", "lena_gulch")
# Yearly ground cover estimated from satellite images: bands are annual plants, bare ground, litter, ...
RANGE = "http://rangeland.ntsg.umt.edu/data/rap/rap-vegetation-cover/v3/vegetation-cover-v3-{year}.tif"
BARE, YEARS = 2, range(1986, 2025)


def check(slug: str) -> tuple[pd.DataFrame, str, np.ndarray, delineate.Watershed]:
    study = load_study(ROOT / "studies" / f"{slug}.yaml")
    terrain = dem.prepare(study)
    found = delineate.trace(study, terrain)
    land = cover.prepare(study, terrain)
    whole = cover.table(study, land, found.basin)
    reaches = cover.table(study, land, found.basin & ~found.closed).set_index("nlcd").share_pct
    whole.insert(4, "contributing_share_pct", whole.nlcd.map(reaches).fillna(0))
    whole.insert(0, "slug", slug)
    return whole, study.name, land.classes, found


def ground_cover(slug: str, classes: np.ndarray, found: delineate.Watershed) -> pd.DataFrame:
    """Share of the ground covered by plants or litter, each year, on the basin's grassland and its shrubland."""
    shape = gpd.GeoSeries([found.outline], crs=found.crs).to_crs(4326)
    west, south, east, north = shape.total_bounds

    def year(number: int) -> dict:
        options = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_TIMEOUT": "40", "GDAL_HTTP_MAX_RETRY": "2"}
        with rasterio.Env(**options), rasterio.open("/vsicurl/" + RANGE.format(year=number)) as source:
            edges = (west - 0.002, south - 0.002, east + 0.002, north + 0.002)
            window = source.window(*edges).round_offsets().round_lengths()
            bare, where, crs = source.read(BARE, window=window), source.window_transform(window), source.crs
        on_cells = np.full(classes.shape, 255, dtype="uint8")
        reproject(
            bare, on_cells, src_transform=where, src_crs=crs, dst_transform=found.transform, dst_crs=found.crs,
            src_nodata=255, dst_nodata=255,
        )  # fmt: skip
        row = {"slug": slug, "year": number}
        for name, code in (("grassland_pct", 71), ("shrubland_pct", 52)):
            here = found.basin & (classes == code) & (on_cells <= 100)
            row[name] = round(100 - float(on_cells[here].mean()), 1)
        return row

    with ThreadPoolExecutor(4) as pool:
        return pd.DataFrame(pool.map(year, YEARS))


def draw(maps: list[tuple[str, np.ndarray, delineate.Watershed]], shown: list[int]) -> None:
    half = 3.6 * 5280
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.25), dpi=220, layout="constrained")
    palette = np.ones((256, 3))
    for code, kind in cover.CLASSES.items():
        palette[code] = to_rgb(kind.color)
    for ax, (name, classes, found) in zip(axes, maps, strict=True):
        image = palette[classes]
        image[~found.basin] = 1 - (1 - image[~found.basin]) * 0.28  # fade the surroundings
        west, north = found.transform.c, found.transform.f
        size = dem.CELL * classes.shape[0]
        ax.imshow(image, extent=(west, west + size, north - size, north), interpolation="nearest")
        gpd.GeoSeries([found.outline]).boundary.plot(ax=ax, color="#191919", lw=0.9)
        ax.plot(*found.outlet_point.xy, "o", color="#191919", mec="#ffffff", ms=5)
        x0, y0, x1, y1 = found.outline.bounds
        ax.set_xlim((x0 + x1) / 2 - half, (x0 + x1) / 2 + half)
        ax.set_ylim((y0 + y1) / 2 - half, (y0 + y1) / 2 + half)
        ax.axis("off")
        ax.set_title(name, fontsize=8.5, color="#191919", y=1.0)
    key = [Patch(color=cover.CLASSES[c].color, label=cover.CLASSES[c].name) for c in shown]
    fig.legend(handles=key, loc="outside lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.savefig(FIGURE)
    plt.close(fig)


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        found = list(pool.map(check, SLUGS))
    table = pd.concat([rows for rows, *_ in found])
    table.round(2).to_csv(SAVED / "land_cover.csv", index=False, lineterminator="\n")
    print(table.round(1).to_string(index=False))
    yearly = SAVED / "ground_cover.csv"
    if not yearly.exists():
        _, _, classes, watershed = found[0]
        ground_cover(SLUGS[0], classes, watershed).to_csv(yearly, index=False, lineterminator="\n")
    print(pd.read_csv(yearly).describe().round(1).loc[["min", "50%", "max"]].to_string())
    shown = sorted(set(table[table.share_pct >= 0.5].nlcd))
    draw([(name, classes, watershed) for _, name, classes, watershed in found], shown)
    print(f"wrote {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
