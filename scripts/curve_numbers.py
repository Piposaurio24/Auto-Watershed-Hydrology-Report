"""Combine cover and soil into the curve numbers of the three test basins (step 9).

    python scripts/curve_numbers.py

Under a minute. Writes curve_numbers.csv and composite.csv in data/test_basins/, and docs/figures/curve_numbers.png.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from hydroreport import cn, cover, delineate, dem, hydro, soils
from hydroreport.config import Study, load_study

ROOT = Path(__file__).resolve().parent.parent
SAVED = ROOT / "data" / "test_basins"
FIGURE = ROOT / "docs" / "figures" / "curve_numbers.png"
SLUGS = ("big_arroyo", "rock_creek", "lena_gulch")
RAMP = LinearSegmentedColormap.from_list("runoff", ["#f4f1e4", "#b9d3e0", "#6a9fc0", "#24567a", "#0b2239"])


def rain_24h(study: Study) -> dict[int, float]:
    """The saved 24-hour Atlas 14 depths, inches, for the study's storms."""
    table = pd.read_csv(SAVED / "rain.csv", dtype={"gauge": str})
    table = table[(table.gauge == study.gauge) & (table.hours == 24)].set_index("years").depth_in
    return {years: float(table[years]) for years in study.storms}


def check(slug: str) -> tuple[str, str, pd.DataFrame, pd.DataFrame, np.ndarray, delineate.Watershed]:
    study = load_study(ROOT / "studies" / f"{slug}.yaml")
    terrain = dem.prepare(study)
    found = delineate.trace(study, terrain)
    place = cover.prepare(study, terrain), soils.prepare(study, terrain, found), found.basin & ~found.closed

    def under(**options) -> Study:
        return replace(study, options=replace(study.options, **options))

    chosen = cn.combine(study, *place)
    cases = {
        "chosen": chosen,
        "fair": cn.combine(under(hydrologic_condition="fair", ground_cover={}), *place),
        "good": cn.combine(under(hydrologic_condition="good", ground_cover={}), *place),
        "dry": cn.combine(under(amc="I"), *place),
        "wet": cn.combine(under(amc="III"), *place),
        "dominant soils": cn.combine(study, *place, dominant_only=True),
    }
    rows = []
    for case, result in cases.items():
        for years, rain in rain_24h(study).items():
            rows.append(
                {
                    "slug": slug,
                    "case": case,
                    "cn": result.composite,
                    "years": years,
                    "rain_in": rain,
                    "runoff_in": float(result.runoff(rain)),  # the average of each part's runoff
                    "runoff_from_average_cn_in": float(hydro.runoff(rain, result.composite)),
                }
            )
    parts = chosen.table.sort_values("share", ascending=False)
    parts.insert(0, "slug", slug)
    return slug, study.name, parts, pd.DataFrame(rows), chosen.cells, found


def draw(maps: list[tuple[str, np.ndarray, delineate.Watershed]]) -> None:
    half = 3.6 * 5280
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), dpi=220, layout="constrained")
    for ax, (name, cells, found) in zip(axes, maps, strict=True):
        west, north = found.transform.c, found.transform.f
        size = dem.CELL * cells.shape[0]
        extent = (west, west + size, north - size, north)
        image = ax.imshow(cells, extent=extent, interpolation="nearest", cmap=RAMP, vmin=40, vmax=98)
        gpd.GeoSeries([found.outline]).boundary.plot(ax=ax, color="#191919", lw=0.9)
        ax.plot(*found.outlet_point.xy, "o", color="#191919", mec="#ffffff", ms=5)
        x0, y0, x1, y1 = found.outline.bounds
        ax.set_xlim((x0 + x1) / 2 - half, (x0 + x1) / 2 + half)
        ax.set_ylim((y0 + y1) / 2 - half, (y0 + y1) / 2 + half)
        ax.axis("off")
        ax.set_title(name, fontsize=8.5, color="#191919", y=1.0)
    bar = fig.colorbar(image, ax=axes, location="bottom", shrink=0.45, aspect=32, extend="min")
    bar.set_label("Curve number: more runoff to the right", fontsize=7.5, color="#191919")
    bar.ax.tick_params(labelsize=7.5, length=2)
    bar.outline.set_visible(False)
    fig.savefig(FIGURE)
    plt.close(fig)


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(check, SLUGS))
    parts = pd.concat([r[2] for r in results])
    parts.round({"cn": 1, "acres": 1, "share": 5}).to_csv(SAVED / "curve_numbers.csv", index=False, lineterminator="\n")
    cases = pd.concat([r[3] for r in results])
    cases.round({"cn": 2, "runoff_in": 5, "runoff_from_average_cn_in": 5}).to_csv(
        SAVED / "composite.csv", index=False, lineterminator="\n"
    )
    wide = cases.pivot_table(index=["slug", "case", "cn"], columns="years", values="runoff_in", sort=False)
    print(wide.round(2).to_string())
    other = cases.pivot_table(index=["slug", "case"], columns="years", values="runoff_from_average_cn_in", sort=False)
    print("by averaging the curve numbers instead\n" + other.round(2).to_string())
    draw([(name, cells, found) for _, name, _, _, cells, found in results])
    print(f"wrote {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
