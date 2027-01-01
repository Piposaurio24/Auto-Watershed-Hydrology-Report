"""Design rainfall: NOAA Atlas 14 depths and how a 24-hour storm spreads them over time."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date

import geopandas as gpd
import numpy as np
import requests

from hydroreport.config import Study
from hydroreport.delineate import Watershed
from hydroreport.dem import Terrain

PFDS = "https://hdsc.nws.noaa.gov/cgi-bin/new/cgi_readH5.py"
RETURN_PERIODS = (1, 2, 5, 10, 25, 50, 100, 200, 500, 1000)
# hours; the service also returns 2 to 60 days, which a 24-hour storm doesn't need
DURATIONS = (5 / 60, 10 / 60, 0.25, 0.5, 1.0, 2.0, 3.0, 6.0, 12.0, 24.0)

# The NRCS Type II storm: hour, fraction of the 24-hour depth fallen by then. The tests check it against the ratios
# in NEH 630 chapter 4, figure 4-31.
TYPE_II = np.array(
    [
        (0, 0), (2, 0.022), (4, 0.048), (6, 0.080), (7, 0.098), (8, 0.120), (8.5, 0.133), (9, 0.147), (9.5, 0.163),
        (9.75, 0.172), (10, 0.181), (10.5, 0.204), (11, 0.235), (11.1, 0.2427), (11.2, 0.2513), (11.3, 0.2609),
        (11.4, 0.2715), (11.5, 0.2830), (11.6, 0.3068), (11.7, 0.3544), (11.8, 0.4308), (11.9, 0.5679),
        (12, 0.6630), (12.1, 0.6820), (12.2, 0.6986), (12.3, 0.7130), (12.4, 0.7252), (12.5, 0.735), (13, 0.772),
        (13.5, 0.799), (14, 0.820), (15, 0.854), (16, 0.880), (18, 0.921), (20, 0.952), (24, 1.0),
    ]
)  # fmt: skip


@dataclass(frozen=True)
class Rainfall:
    """Atlas 14 over a watershed, inches: a row per duration, a column per return period."""

    depths: np.ndarray  # the average of points spread over the watershed
    lower: np.ndarray  # the 90 percent confidence limits, averaged the same way
    upper: np.ndarray
    spread_pct: float  # the most any point's depth differs from the average
    source: dict


def parse_pfds(text: str, which: str = "quantiles") -> np.ndarray:
    """Depths in inches from the service's reply: a row per duration, a column per return period.

    `which` can also be "lower" or "upper", the limits of the 90 percent confidence interval.
    """
    found = re.search(which + r"\s*=\s*(\[\[.*?\]\])\s*;", text, re.S)
    if not found:
        raise ValueError("NOAA Atlas 14 returned no depths: the point may lie outside the area it covers")
    table = np.array(json.loads(found.group(1).replace("'", '"')), dtype=float)
    if table.shape[0] < len(DURATIONS) or table.shape[1] != len(RETURN_PERIODS):
        raise ValueError(f"NOAA Atlas 14 returned a table of an unexpected shape, {table.shape}")
    return table[: len(DURATIONS)]


def _ask(lat: float, lon: float) -> str:
    query = {
        "lat": f"{lat:.4f}",
        "lon": f"{lon:.4f}",
        "type": "pf",
        "data": "depth",
        "units": "english",
        "series": "pds",
    }
    reply = requests.get(PFDS, params=query, timeout=30)
    reply.raise_for_status()
    return reply.text


def atlas14(lat: float, lon: float) -> np.ndarray:
    """Depths at a point."""
    return parse_pfds(_ask(lat, lon))


def prepare(study: Study, terrain: Terrain, watershed: Watershed) -> Rainfall:
    """Atlas 14 averaged over the watershed, as its manual says to do before reducing for area.

    Kept beside the terrain.
    """
    note = terrain.ground.parent / "atlas14.json"
    west, south, east, north = watershed.outline.bounds
    area = [round(v) for v in (west, south, east, north)]
    saved = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
    if saved.get("area") != area:
        x, y = np.meshgrid(np.linspace(west, east, 7)[1:-1], np.linspace(south, north, 7)[1:-1])
        points = gpd.GeoSeries(gpd.points_from_xy(x.ravel(), y.ravel()), crs=study.crs)
        points = points[points.within(watershed.outline)]
        if points.empty:  # a basin too thin for the grid
            points = gpd.GeoSeries([watershed.outline.representative_point()], crs=study.crs)
        points = points.to_crs(4326)
        with ThreadPoolExecutor(3) as pool:
            replies = list(pool.map(_ask, points.y, points.x))
        found = {
            name: np.array([parse_pfds(text, name) for text in replies]) for name in ("quantiles", "lower", "upper")
        }
        average = found["quantiles"].mean(axis=0)
        saved = {
            "area": area,
            "source": {"dataset": "NOAA Atlas 14", "points": len(points), "retrieved": date.today().isoformat()},
            "spread_pct": float(100 * np.abs(found["quantiles"] / average - 1).max()),
            **{name: table.mean(axis=0).round(4).tolist() for name, table in found.items()},
        }
        note.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
    tables = [np.array(saved[name]) for name in ("quantiles", "lower", "upper")]
    return Rainfall(*tables, saved["spread_pct"], saved["source"])


def areal_factor(hours: np.ndarray | float, area: float) -> np.ndarray:
    """Average rain over an area (sq mi) as a fraction of the rain at a point, for a duration.

    The curves of Weather Bureau Technical Paper 29, which Atlas 14's manual names for this, as Leclerc and Schaake
    (1972) fitted them. The curves start at 30 minutes, so shorter bursts get the 30-minute factor.
    """
    fade = np.exp(-1.1 * np.maximum(hours, 0.5) ** 0.25)
    return 1 - fade * (1 - np.exp(-0.01 * area))


def smooth(depths: np.ndarray) -> np.ndarray:
    """One return period's depths with the kinks between durations taken out (NEH 630 chapter 4, 630.0406).

    Atlas 14 works each duration out by itself, so the rain added from one to the next can jump about. Here the rate at
    which it is added follows a straight line on log paper from 5 minutes to 1 hour, and another from there to 24
    hours. The 1-hour and 24-hour depths don't change.
    """
    depths, t = np.asarray(depths, dtype=float), np.array(DURATIONS)
    span = np.diff(t, prepend=0)
    hour = DURATIONS.index(1.0)
    short, long = slice(0, hour + 1), slice(hour + 1, None)
    slopes = np.linspace(-3, 0, 6001)[:, None]
    lines = t[short] ** slopes
    lines *= depths[hour] / (lines @ span[short])[:, None]
    # the handbook speaks of the rates, but its printed examples come out only by fitting the depths, as here
    best = lines[np.argmin(((np.cumsum(lines * span[short], axis=1) - depths[short]) ** 2).sum(axis=1))]
    rest = (depths[-1] - depths[hour]) / best[-1]
    low, high = -20.0, 5.0
    for _ in range(60):  # the second line starts where the first ends and must add up to the 24-hour depth
        slope = (low + high) / 2
        low, high = (slope, high) if t[long] ** slope @ span[long] < rest else (low, slope)
    return np.cumsum(np.r_[best, best[-1] * t[long] ** slope] * span)


def depth(table: np.ndarray, hours: float, years: int) -> float:
    row = int(np.argmin(np.abs(np.array(DURATIONS) - hours)))
    if abs(DURATIONS[row] - hours) > 1e-6:
        raise ValueError(f"Atlas 14 has no {hours:g}-hour duration")
    return float(table[row, RETURN_PERIODS.index(years)])


def type_ii(hours: np.ndarray) -> np.ndarray:
    """Fraction of the 24-hour depth fallen by each time."""
    return np.interp(hours, TYPE_II[:, 0], TYPE_II[:, 1])


def centred(hours: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """The same for a storm built from one return period's depths, 5 minutes to 24 hours.

    Each shorter duration sits centred inside the longer ones, so one storm holds the right depth for all of them. The
    curves between are those of NEH 630 chapter 4, 630.0407, which WinTR-20 uses, in steps of 0.1 hour.
    """
    ratio = dict(zip(DURATIONS, np.asarray(depths, dtype=float) / depths[-1], strict=True))
    five, ten = ratio[DURATIONS[0]], ratio[DURATIONS[1]]
    at = {12 - hours / 2: 0.5 - share / 2 for hours, share in ratio.items()}  # fallen by each break before noon
    at[11.5], at[11.75] = at[12 - 0.5], at[12 - 0.25]
    t = np.arange(120) / 10
    fallen = np.empty(121)

    a = (2 / 3 * at[9] - at[6]) / 18  # to 9 h: a parabola from zero through 6 and 9 h
    first = a * t**2 + (at[6] - 36 * a) / 6 * t
    a = (9 / 10.5 * at[10.5] - at[9]) / 13.5  # to 10.5 h: the same through 9 and 10.5 h
    second = a * t**2 + (at[9] - 81 * a) / 9 * t
    a = 2 * (at[11.5] - 2 * at[11] + at[10.5])  # to 11.5 h: through 10.5, 11 and 11.5 h
    b = at[11.5] - at[10.5] - 22 * a
    third = a * t**2 + b * t + at[11] - 121 * a - 11 * b
    fallen[:120] = np.select([t <= 9, t <= 10.5, t <= 11.5], [first, second, third], np.nan)

    rate = (fallen[115] - fallen[114]) / 0.1
    quarter = at[11.75] - at[11.5]
    fallen[116] = at[11.5] + min(0.4337 - 0.867 * rate, 0.399) * quarter
    fallen[117] = at[11.5] + min(0.8182 - 0.4917 * rate, 0.799) * quarter
    fallen[118] = at[11.75] + 0.4 * (at[12 - 0.125] - at[11.75])
    fallen[119] = at[12 - 0.125] + 0.6 * (at[12 - DURATIONS[1] / 2] - at[12 - 0.125])
    half = fallen[:120]
    fallen[120] = (1 - half[119]) - (five + 0.2 * (ten - five))  # the steepest 6 minutes come just after noon
    whole = np.r_[fallen, 1 - half[::-1]]
    if (np.diff(whole) < -1e-9).any():
        raise ValueError("these depths make a storm that runs backwards: smooth them first")
    return np.interp(hours, np.arange(241) / 10, whole)


def design_depths(study: Study, rainfall: Rainfall, area: float, years: int) -> np.ndarray:
    """Depths for the study's storm, one for each duration: smoothed, and reduced for the area (sq mi) if asked."""
    depths = smooth(rainfall.depths[:, RETURN_PERIODS.index(years)])
    return depths * areal_factor(np.array(DURATIONS), area) if study.options.areal_reduction else depths


def design_storm(study: Study, rainfall: Rainfall, area: float, years: int, hours: np.ndarray) -> np.ndarray:
    """Rain fallen (inches) by each time in the study's 24-hour storm."""
    depths = design_depths(study, rainfall, area, years)
    spread = type_ii(hours) if study.options.rainfall_distribution == "type_ii" else centred(hours, depths)
    return depths[-1] * spread
