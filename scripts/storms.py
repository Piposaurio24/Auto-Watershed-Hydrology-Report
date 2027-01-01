"""Build the design storms of the three test basins (step 10).

    python scripts/storms.py

Under a minute. Writes design_rain.csv in data/test_basins/ and docs/figures/storms.png.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydroreport import delineate, dem, rain
from hydroreport.config import Study, load_study

ROOT = Path(__file__).resolve().parent.parent
SAVED = ROOT / "data" / "test_basins"
FIGURE = ROOT / "docs" / "figures" / "storms.png"
SLUGS = ("big_arroyo", "rock_creek", "lena_gulch")
SHADES = {2: "#9dbdf0", 10: "#257de0", 100: "#123a6b"}


def check(slug: str) -> tuple[Study, float, rain.Rainfall, pd.DataFrame]:
    study = load_study(ROOT / "studies" / f"{slug}.yaml")
    terrain = dem.prepare(study)
    found = delineate.trace(study, terrain)
    area = (found.basin & ~found.closed).sum() * dem.CELL**2 / 5280**2
    rainfall = rain.prepare(study, terrain, found)
    rows = []
    for years in study.storms:
        column = rain.RETURN_PERIODS.index(years)
        design = rain.design_depths(study, rainfall, area, years)
        smoothed = rain.smooth(rainfall.depths[:, column])
        for row, hours in enumerate(rain.DURATIONS):
            rows.append(
                {
                    "slug": slug,
                    "years": years,
                    "hours": hours,
                    "atlas14_in": rainfall.depths[row, column],
                    "lower_in": rainfall.lower[row, column],
                    "upper_in": rainfall.upper[row, column],
                    "smoothed_in": smoothed[row],
                    "design_in": design[row],
                }
            )
    return study, area, rainfall, pd.DataFrame(rows)


def draw(results: list[tuple[Study, float, rain.Rainfall, pd.DataFrame]]) -> None:
    hours = np.arange(0, 24.05, 0.1)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), dpi=220, sharey=True, layout="constrained")
    for ax, (study, area, rainfall, _) in zip(axes, results, strict=True):
        for years, color in SHADES.items():
            fallen = rain.design_storm(study, rainfall, area, years, hours)
            ax.plot(hours, fallen, color=color, lw=1.8)
            ax.annotate(
                f"{years}-year", (24, fallen[-1]), (-2, 3), textcoords="offset points", ha="right", fontsize=7.5
            )
        ax.set_title(study.name, fontsize=8.5, color="#191919")
        ax.set_xlim(0, 24)
        ax.set_ylim(0, 6)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_xlabel("Hours", fontsize=8, color="#666666")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#999999")
        ax.tick_params(labelsize=7.5, colors="#666666", length=2)
    axes[0].set_ylabel("Rain so far (in)", fontsize=8, color="#666666")
    fig.savefig(FIGURE)
    plt.close(fig)


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(check, SLUGS))
    table = pd.concat([rows for *_, rows in results])
    table.round(4).to_csv(SAVED / "design_rain.csv", index=False, lineterminator="\n")
    for study, area, rainfall, rows in results:
        change = 100 * (rows.smoothed_in / rows.atlas14_in - 1)
        print(
            f"{study.slug}: {area:.2f} sq mi, {rainfall.source}, "
            f"points within {rainfall.spread_pct:.1f}% of the average; "
            f"smoothing moves depths {change.min():+.1f} to {change.max():+.1f}%"
        )
    print(table[table.hours.isin([1, 6, 24]) & table.years.isin(SHADES)].round(2).to_string(index=False))
    draw(results)
    print(f"wrote {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
