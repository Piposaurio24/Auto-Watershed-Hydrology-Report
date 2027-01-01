"""Measure the three test basins and compare them with what the USGS published (step 6).

    python scripts/morphometrics.py

Under a minute. Writes data/test_basins/morphometrics.csv and docs/figures/hypsometric.png.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from hydroreport import delineate, dem, morph
from hydroreport.config import load_study

ROOT = Path(__file__).resolve().parent.parent
SAVED = ROOT / "data" / "test_basins"
FIGURE = ROOT / "docs" / "figures" / "hypsometric.png"
COLORS = {"big_arroyo": "#c4472b", "rock_creek": "#174f91", "lena_gulch": "#257de0"}

# SIR 2009-5136 table 1: mean elevation (ft), share above 7,500 ft (%), and mean slope (%) from SIR 2016-5099 table 1.
# Both from 10 m elevation data of about 2007. Neither report has Lena Gulch.
PUBLISHED = {"big_arroyo": (5582, 0, 6.14), "rock_creek": (8193, 75.7, 48.2)}


def check(slug: str) -> tuple[dict, str, np.ndarray, np.ndarray]:
    study = load_study(ROOT / "studies" / f"{slug}.yaml")
    terrain = dem.prepare(study)
    found = delineate.trace(study, terrain)
    shape = morph.measure(found, terrain)
    with rasterio.open(terrain.ground) as source:
        ground = source.read(1).astype("float64")
    inside = ground[found.basin]
    # the same slope from cells twice as wide, to show how much it depends on detail
    rows, cols = (n // 2 * 2 for n in ground.shape)
    wide = ground[:rows, :cols].reshape(rows // 2, 2, cols // 2, 2).mean(axis=(1, 3))
    mostly = found.basin[:rows, :cols].reshape(rows // 2, 2, cols // 2, 2).mean(axis=(1, 3)) >= 0.5
    mean_ft, above_7500, slope = PUBLISHED.get(slug, (None, None, None))
    heights, above = morph.hypsometric(inside)
    return (
        {
            "slug": slug,
            "area_sqmi": round(shape.area_sqmi, 2),
            "contributing_sqmi": round(shape.contributing_sqmi, 2),
            "perimeter_mi": round(shape.perimeter_mi, 1),
            "compactness": round(shape.compactness, 2),
            "lowest_ft": round(shape.lowest_ft),
            "mean_ft": round(shape.mean_ft),
            "highest_ft": round(shape.highest_ft),
            "relief_ft": round(shape.relief_ft),
            "hypsometric_integral": round(shape.hypsometric_integral, 2),
            "slope_pct": round(shape.slope_pct, 1),
            "slope_60ft_cells_pct": round(float(morph.slope(wide, 2 * dem.CELL)[mostly].mean()), 1),
            "flow_path_mi": round(shape.flow_path_mi, 2),
            "flow_path_slope_ft_per_mi": round(shape.flow_path_slope_ft_per_mi),
            "above_7500_ft_pct": round(float(100 * (inside > 7500).mean()), 1),
            "published_mean_ft": mean_ft,
            "published_above_7500_ft_pct": above_7500,
            "published_slope_pct": slope,
        },
        study.name,
        heights,
        above,
    )


def draw(curves: list[tuple[str, str, np.ndarray, np.ndarray]]) -> None:
    """Every basin from its lowest point, 0, to its highest, 100%, so that only the shapes differ."""
    fig, ax = plt.subplots(figsize=(7.4, 3.1), dpi=220, layout="constrained")
    for slug, name, heights, above in curves:
        share = 100 * (heights - heights[0]) / (heights[-1] - heights[0])
        label = f"{name}\n{heights[0]:,.0f} to {heights[-1]:,.0f} ft"
        ax.plot(above, share, color=COLORS[slug], lw=2, label=label)
    ax.plot([0, 100], [100, 0], color="#b5b5b5", lw=0.9, ls="--", label="An even slope")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Share of the basin above that height (%)", fontsize=8.5, color="#666666")
    ax.set_ylabel("Height within the basin's range (%)", fontsize=8.5, color="#666666")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), labelspacing=1)
    fig.savefig(FIGURE)
    plt.close(fig)


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        found = list(pool.map(check, COLORS))
    table = pd.DataFrame([row for row, *_ in found])
    table.to_csv(SAVED / "morphometrics.csv", index=False, lineterminator="\n")
    print(table.set_index("slug").T.to_string())
    draw([(row["slug"], *rest) for row, *rest in found])
    print(f"wrote {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
