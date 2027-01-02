"""Work out the time of concentration of the three test basins (step 11).

    python scripts/travel_time.py

Under a minute. Writes flow_path_pieces.csv and time_of_concentration.csv in data/test_basins/, and
docs/figures/travel_time.png.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydroreport import cn, cover, delineate, dem, morph, rain, soils, tc
from hydroreport.config import Study, load_study

ROOT = Path(__file__).resolve().parent.parent
SAVED = ROOT / "data" / "test_basins"
FIGURE = ROOT / "docs" / "figures" / "travel_time.png"
SLUGS = ("big_arroyo", "rock_creek", "lena_gulch")
COLORS = {"overland": "#d9a85b", "natural channel": "#257de0", "channel in town": "#123a6b"}


def check(slug: str) -> tuple[Study, tc.TravelTime, dict]:
    study = load_study(ROOT / "studies" / f"{slug}.yaml")
    terrain = dem.prepare(study)
    found = delineate.trace(study, terrain)
    _, cells = delineate.flow(terrain)
    land = cover.prepare(study, terrain)
    reaches = found.basin & ~found.closed
    numbers = cn.combine(study, land, soils.prepare(study, terrain, found), reaches)
    two_year = rain.design_depths(study, rain.prepare(study, terrain, found), found.contributing_sqmi, 2)[-1]
    shape = morph.measure(found, terrain)

    def travel(**options) -> tc.TravelTime:
        other = replace(study, options=replace(study.options, **options))
        return tc.travel(
            other, terrain, found, cells, land, rain=two_year, cn=numbers.composite, land_slope=shape.slope_pct
        )  # fmt: skip

    chosen = travel()
    hours = chosen.parts.groupby("kind").hours.sum()
    length = chosen.parts.length_ft.sum()
    fall = (chosen.parts.slope * chosen.parts.length_ft).sum()
    row = {
        "slug": slug,
        "hours": chosen.hours,
        "sheet_h": hours["sheet"],
        "shallow_h": hours["shallow"],
        "channel_h": hours["channel"],
        "lag_equation_h": chosen.lag_hours,
        "kirpich_h": tc.kirpich(length, fall / length),
        "channel_n_0.03_h": travel(channel_n=0.03).hours,
        "channel_n_0.05_h": travel(channel_n=0.05).hours,
        "channel_from_0.05_sqmi_h": travel(stream_threshold_sqmi=0.05).hours,
        "channel_from_0.25_sqmi_h": travel(stream_threshold_sqmi=0.25).hours,
    }
    return study, chosen, row


def draw(results: list[tuple[Study, tc.TravelTime, dict]]) -> None:
    """Each path's profile from divide to outlet, by kind of flow, with a dot every half hour."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), dpi=220, layout="constrained")
    for ax, (study, travel, _) in zip(axes, results, strict=True):
        parts = travel.parts
        miles = np.r_[0, parts.length_ft.cumsum()] / 5280
        fallen = parts.slope * parts.length_ft
        above = np.r_[fallen.sum(), fallen.sum() - fallen.cumsum()]
        for i, (kind, ground) in enumerate(zip(parts.kind, parts.ground, strict=True)):
            name = "overland" if kind != "channel" else "channel in town" if ground == "town" else "natural channel"
            ax.plot(miles[i : i + 2], above[i : i + 2], color=COLORS[name], lw=2.2, solid_capstyle="round")
        clock = np.r_[0, parts.hours.cumsum()]
        ticks = np.arange(0.5, clock[-1], 0.5)
        at = np.interp(ticks, clock, miles)
        ax.plot(at, np.interp(at, miles, above), "o", color="#ffffff", mec="#191919", mew=0.9, ms=4, zorder=3)
        ax.set_title(f"{study.name}\n{travel.hours:.1f} hours", fontsize=8.5, color="#191919")
        ax.set_xlim(0)
        ax.set_ylim(0)
        ax.set_xlabel("Miles from the divide", fontsize=8, color="#666666")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#999999")
        ax.tick_params(labelsize=7.5, colors="#666666", length=2)
    axes[0].set_ylabel("Feet above the outlet", fontsize=8, color="#666666")
    key = [plt.Line2D([], [], color=c, lw=2.2, label=name) for name, c in COLORS.items()]
    key.append(
        plt.Line2D([], [], marker="o", ls="", color="#ffffff", mec="#191919", mew=0.9, ms=4, label="each half hour")
    )
    fig.legend(handles=key, loc="outside lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.savefig(FIGURE)
    plt.close(fig)


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(check, SLUGS))
    pieces = pd.concat([travel.parts.assign(slug=study.slug) for study, travel, _ in results])
    pieces = pieces[["slug", *(c for c in pieces if c != "slug")]]
    pieces.round(4).to_csv(SAVED / "flow_path_pieces.csv", index=False, lineterminator="\n")
    table = pd.DataFrame([row for *_, row in results])
    table.round(3).to_csv(SAVED / "time_of_concentration.csv", index=False, lineterminator="\n")
    print(table.set_index("slug").round(2).T.to_string())
    draw(results)
    print(f"wrote {FIGURE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
