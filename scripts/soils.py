"""Map the hydrologic soil groups of the three test basins (step 8).

    python scripts/soils.py

Under a minute. Writes soil_units.csv and soil_groups.csv in data/test_basins/, and docs/figures/soils.png.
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
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from hydroreport import delineate, dem, soils
from hydroreport.config import load_study

ROOT = Path(__file__).resolve().parent.parent
SAVED = ROOT / "data" / "test_basins"
FIGURE = ROOT / "docs" / "figures" / "soils.png"
SLUGS = ("big_arroyo", "rock_creek", "lena_gulch")
COLORS = {"A": "#f1e3b0", "B": "#d9a85b", "C": "#7fb0c9", "D": "#24567a"}


def check(slug: str) -> tuple[str, str, soils.Soils, delineate.Watershed]:
    study = load_study(ROOT / "studies" / f"{slug}.yaml")
    terrain = dem.prepare(study)
    found = delineate.trace(study, terrain)
    return slug, study.name, soils.prepare(study, terrain, found), found


def draw(results: list[tuple[str, str, soils.Soils, delineate.Watershed]]) -> None:
    """Each cell in its four groups' colors, mixed by their shares, so a mixed unit looks mixed."""
    half = 3.6 * 5280
    palette = np.array([to_rgb(COLORS[g]) for g in soils.GROUPS])
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.95), dpi=220, layout="constrained")
    for ax, (_, name, soil, found) in zip(axes, results, strict=True):
        mixed = soil.table[soils.GROUPS].fillna(0).to_numpy() @ palette
        image = np.ones((*soil.units.shape, 3))
        image[found.basin] = mixed[soil.units[found.basin]]
        west, north = found.transform.c, found.transform.f
        size = dem.CELL * soil.units.shape[0]
        ax.imshow(image, extent=(west, west + size, north - size, north), interpolation="nearest")
        gpd.GeoSeries([found.outline]).boundary.plot(ax=ax, color="#191919", lw=0.9)
        ax.plot(*found.outlet_point.xy, "o", color="#191919", mec="#ffffff", ms=5)
        x0, y0, x1, y1 = found.outline.bounds
        ax.set_xlim((x0 + x1) / 2 - half, (x0 + x1) / 2 + half)
        ax.set_ylim((y0 + y1) / 2 - half, (y0 + y1) / 2 + half)
        ax.axis("off")
        ax.set_title(name, fontsize=8.5, color="#191919", y=1.0)
    words = {"A": "A, takes water in fast", "B": "B", "C": "C", "D": "D, slow"}
    key = [Patch(facecolor=COLORS[g], edgecolor="#999999", lw=0.4, label=words[g]) for g in soils.GROUPS]
    fig.legend(handles=key, loc="outside lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.savefig(FIGURE)
    plt.close(fig)


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(check, SLUGS))
    units, groups = [], []
    for slug, _, soil, found in results:
        counts = np.bincount(soil.units[found.basin], minlength=len(soil.table))[: len(soil.table)]
        here = soil.table.assign(share_pct=100 * counts / found.basin.sum())
        here = here[here.share_pct > 0].sort_values("share_pct", ascending=False)
        here.insert(0, "slug", slug)
        units.append(here)
        part = soils.shares(soil, found.basin).rename_axis("group").reset_index()
        part.insert(0, "slug", slug)
        contributing = soils.shares(soil, found.basin & ~found.closed)
        part["contributing_pct"] = contributing.all_soils_pct.to_numpy()
        part["filled_pct"] = 100 * soil.filled[found.basin].mean()
        groups.append(part)
        print(slug, soil.source["surveys"], f"{len(here)} units, {part.filled_pct[0]:.2f}% filled")
    pd.concat(units).round(3).to_csv(SAVED / "soil_units.csv", index=False, lineterminator="\n")
    table = pd.concat(groups).round(2)
    table.to_csv(SAVED / "soil_groups.csv", index=False, lineterminator="\n")
    print(table.to_string(index=False))
    draw(results)
    print(f"wrote {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
