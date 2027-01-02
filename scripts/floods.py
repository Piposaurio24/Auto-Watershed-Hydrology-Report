"""Work out the design floods of the three test basins, and what moves them most (step 12).

    python scripts/floods.py

Under a minute. Writes floods.csv and flood_choices.csv in data/test_basins/, and docs/figures/floods.png and
flood_choices.png.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from hydroreport import cn, cover, delineate, dem, hydro, morph, rain, soils, tc
from hydroreport.config import Study, load_study

ROOT = Path(__file__).resolve().parent.parent
SAVED = ROOT / "data" / "test_basins"
FIGURES = ROOT / "docs" / "figures"
SLUGS = ("big_arroyo", "rock_creek", "lena_gulch")
SHADES = {2: "#9dbdf0", 10: "#257de0", 100: "#123a6b"}
LESS, MORE = "#d9a85b", "#257de0"
# what each choice is called, and its two other settings
CHOICES = {
    "Ground before the storm: dry or wet": ("dry ground", "wet ground"),
    "Rain: Atlas 14's 90% range": ("low rain", "high rain"),
    "Peak rate factor: 300 or 600": ("factor 300", "factor 600"),
    "Time of concentration: half again or a third less": ("slower", "faster"),
    "Storm pattern: Type II": ("type ii", "type ii"),
    "Curve number: averaged first": ("one number", "one number"),
}


def check(slug: str) -> tuple[Study, list[hydro.Flood], pd.DataFrame]:
    study = load_study(ROOT / "studies" / f"{slug}.yaml")
    terrain = dem.prepare(study)
    found = delineate.trace(study, terrain)
    _, cells = delineate.flow(terrain)
    land = cover.prepare(study, terrain)
    ground = soils.prepare(study, terrain, found)
    reaches = found.basin & ~found.closed
    area = found.contributing_sqmi
    rainfall = rain.prepare(study, terrain, found)
    numbers = cn.combine(study, land, ground, reaches)
    two_year = rain.design_depths(study, rainfall, area, 2)[-1]
    slope = morph.measure(found, terrain).slope_pct
    hours = tc.travel(
        study, terrain, found, cells, land, rain=two_year, cn=numbers.composite, land_slope=slope
    ).hours  # fmt: skip
    chosen = hydro.floods(study, rainfall, numbers, area, hours)

    def option(**changes) -> Study:
        return replace(study, options=replace(study.options, **changes))

    def moisture(amc: str) -> cn.CurveNumbers:
        return cn.combine(option(amc=amc), land, ground, reaches)

    whole = replace(numbers, table=pd.DataFrame({"cn": [numbers.composite], "share": [1.0]}))
    others = {
        "chosen": (study, rainfall, numbers, hours),
        "dry ground": (study, rainfall, moisture("I"), hours),
        "wet ground": (study, rainfall, moisture("III"), hours),
        "low rain": (study, replace(rainfall, depths=rainfall.lower), numbers, hours),
        "high rain": (study, replace(rainfall, depths=rainfall.upper), numbers, hours),
        "factor 300": (option(peak_rate_factor=300), rainfall, numbers, hours),
        "factor 600": (option(peak_rate_factor=600), rainfall, numbers, hours),
        "slower": (study, rainfall, numbers, hours * 1.5),
        "faster": (study, rainfall, numbers, hours / 1.5),
        "type ii": (option(rainfall_distribution="type_ii"), rainfall, numbers, hours),
        "one number": (study, rainfall, whole, hours),
    }
    rows = [
        {"slug": slug, "choice": name, "years": flood.years, "peak_cfs": flood.peak, "runoff_in": flood.runoff}
        for name, (other, fallen, curves, time) in others.items()
        for flood in hydro.floods(other, fallen, curves, area, time)
    ]
    return study, chosen, pd.DataFrame(rows)


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(labelsize=7.5, colors="#666666", length=2)


def draw_floods(results: list[tuple[Study, list[hydro.Flood], pd.DataFrame]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), dpi=220, sharey=True, layout="constrained")
    for ax, (study, floods, _) in zip(axes, results, strict=True):
        for flood in floods:
            if flood.years not in SHADES:
                continue
            ax.plot(flood.hours, flood.flow, color=SHADES[flood.years], lw=1.8)
            ax.annotate(
                f"{flood.peak:,.0f}", (flood.peak_hour, flood.peak), (3, 2),
                textcoords="offset points", ha="center", fontsize=7.5, color="#191919",
            )  # fmt: skip
        ax.set_title(study.name, fontsize=8.5, color="#191919")
        ax.set_xlim(9, 24)
        ax.set_ylim(0)
        ax.set_xticks([9, 12, 15, 18, 21, 24])
        ax.yaxis.set_major_formatter("{x:,.0f}")
        ax.set_xlabel("Hours since the storm began", fontsize=8, color="#666666")
        style(ax)
    axes[0].set_ylabel("Flow (cfs)", fontsize=8, color="#666666")
    key = [plt.Line2D([], [], color=color, lw=1.8, label=f"{years}-year storm") for years, color in SHADES.items()]
    fig.legend(handles=key, loc="outside lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.savefig(FIGURES / "floods.png")
    plt.close(fig)


def draw_choices(table: pd.DataFrame, names: list[str]) -> None:
    """How far each choice moves the 100-year peak."""
    peaks = table[table.years == 100].pivot(index="choice", columns="slug", values="peak_cfs")
    change = 100 * (peaks / peaks.loc["chosen"] - 1)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5), dpi=220, sharex=True, sharey=True, layout="constrained")
    for ax, slug, name in zip(axes, SLUGS, names, strict=True):
        for row, ends in enumerate(CHOICES.values()):
            for end in dict.fromkeys(ends):
                value = change.loc[end, slug]
                ax.barh(row, value, color=MORE if value > 0 else LESS, height=0.6)
                ax.annotate(
                    f"{value:+.0f}%".replace("-", "−"), (value, row), (3 if value > 0 else -3, 0),
                    textcoords="offset points", ha="left" if value > 0 else "right", va="center", fontsize=7,
                    color="#191919",
                )  # fmt: skip
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_title(name.split(" near ")[0].split(" above ")[0].split(" at ")[0], fontsize=8.5, color="#191919")
        ax.set_xlim(-105, 105)
        ax.set_xticks([-50, 0, 50])
        style(ax)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter("{x:.0f}%")
    axes[0].set_yticks(range(len(CHOICES)), CHOICES)
    axes[0].invert_yaxis()
    fig.savefig(FIGURES / "flood_choices.png")
    plt.close(fig)


def main() -> None:
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(check, SLUGS))
    floods = pd.DataFrame(
        {
            "slug": study.slug,
            "years": flood.years,
            "rain_in": round(flood.rain, 3),
            "runoff_in": round(flood.runoff, 3),
            "peak_cfs": round(flood.peak, 1),
            "peak_hour": round(flood.peak_hour, 2),
            "volume_acre_feet": round(flood.acre_feet, 1),
        }
        for study, found, _ in results
        for flood in found
    )
    floods.to_csv(SAVED / "floods.csv", index=False, lineterminator="\n")
    choices = pd.concat([rows for *_, rows in results])
    choices.round({"peak_cfs": 1, "runoff_in": 3}).to_csv(
        SAVED / "flood_choices.csv", index=False, lineterminator="\n"
    )  # fmt: skip
    print(floods.to_string(index=False))
    for years in (2, 100):
        peaks = choices[choices.years == years].pivot(index="choice", columns="slug", values="peak_cfs")
        print(f"\n{years}-year peak, percent from the chosen")
        print((100 * (peaks / peaks.loc["chosen"] - 1)).round(0)[list(SLUGS)].to_string())
    draw_floods(results)
    draw_choices(choices, [study.name for study, *_ in results])


if __name__ == "__main__":
    main()
