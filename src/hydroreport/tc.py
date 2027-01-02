"""Time of concentration: how long water takes from the farthest point of a watershed to its outlet.

The velocity method of NEH 630 chapter 15 follows the longest flow path: a thin sheet over the ground, then shallow
rills, then the channel, each with its own speed. The chapter's lag equation, made from whole watersheds and blind to
the path, is the cross-check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import rasterio

from hydroreport.config import Study
from hydroreport.cover import CLASSES, Cover
from hydroreport.delineate import SQ_MILE, Watershed
from hydroreport.dem import CELL, Terrain
from hydroreport.morph import SMOOTH

SHEET_LIMIT = 100.0  # feet
REACH = 1000.0  # feet of channel taken at one slope: shorter pieces follow the errors of the terrain
LEAST_SLOPE = 0.001
GRAVITY = 32.2
JARRETT_STEEPEST = 0.04  # the steepest streams behind his equation
DEVELOPED = (21, 22, 23, 24)
BESIDE = round(500 / CELL)  # cells to each side of a channel that say whether it runs through a town

# NEH 630 chapter 15, table 15-1: Manning's n for sheet flow, by land cover class
SHEET_N = {
    11: 0.011, 21: 0.24, 22: 0.011, 23: 0.011, 24: 0.011, 31: 0.05, 41: 0.40, 42: 0.40, 43: 0.40, 52: 0.13,
    71: 0.15, 81: 0.24, 82: 0.17, 90: 0.40, 95: 0.24,
}  # fmt: skip
# Table 15-3: speed of shallow flow (ft/s) over the square root of the slope. Streets carry it in town.
SHALLOW = {
    11: 20.328, 21: 16.135, 22: 20.328, 23: 20.328, 24: 20.328, 31: 9.965, 41: 5.032, 42: 5.032, 43: 5.032, 52: 6.962,
    71: 6.962, 81: 6.962, 82: 8.762, 90: 5.032, 95: 2.516,
}  # fmt: skip
# Bankfull width and depth (metres) from the area drained (km2): a and b of a A^b, Bieger and others (2015)
BANKFULL = {"plains": ((2.56, 0.351), (0.38, 0.191)), "mountains": ((1.24, 0.435), (0.23, 0.225))}


@dataclass(frozen=True)
class TravelTime:
    parts: pd.DataFrame  # one row per piece of the path: kind, length, slope, speed, hours and what they rest on
    lag_hours: float  # the time of concentration by the lag equation instead

    @property
    def hours(self) -> float:
        return float(self.parts.hours.sum())


def sheet_length(n: float, slope: float) -> float:
    """Feet before sheet flow gathers into rills: McCuen and Spiess' limit, and never over 100."""
    return min(SHEET_LIMIT, 100 * slope**0.5 / n)


def sheet_hours(length: float, n: float, slope: float, rain: float) -> float:
    """Travel time of sheet flow. `rain` is the 2-year, 24-hour depth, inches."""
    return 0.007 * (n * length) ** 0.8 / (rain**0.5 * slope**0.4)


def bankfull(area: float, region: str) -> tuple[float, float]:
    """Width and depth (feet) of the channel that drains an area (sq mi)."""
    return tuple(a * (area * 2.58999) ** b / 0.3048 for a, b in BANKFULL[region])


def mountain_n(slope: float, radius: float) -> float:
    """Roughness of a cobble and boulder stream: Jarrett (1985), from Colorado streams of 0.2 to 4 percent slope.

    Steeper ones keep the roughness of 4 percent: the equation is not stretched past its measurements.
    """
    return 0.39 * min(slope, JARRETT_STEEPEST) ** 0.38 * radius**-0.16


def channel_speed(width: float, depth: float, slope: float, n: float | None) -> tuple[float, float]:
    """Speed (ft/s) of a channel flowing full, and the roughness used. No `n`: a mountain stream's is worked out.

    Capped at critical flow, which natural streams seldom pass for long (Jarrett, 1985).
    """
    radius = width * depth / (width + 2 * depth)
    n = mountain_n(slope, radius) if n is None else n
    return min(1.49 / n * radius ** (2 / 3) * slope**0.5, (GRAVITY * depth) ** 0.5), n


def lag_equation(length: float, cn: float, land_slope: float) -> float:
    """Time of concentration (hours) from flow length (feet), curve number and average land slope (percent)."""
    if not 50 <= cn <= 95:
        raise ValueError(f"the lag equation holds for curve numbers from 50 to 95, not {cn:.0f}")
    return length**0.8 * (1000 / cn - 9) ** 0.7 / (1140 * land_slope**0.5)


def kirpich(length: float, slope: float) -> float:
    """Time of concentration (hours) from flow length (feet) and the path's slope (feet per foot): Kirpich (1940).

    Fitted to seven Tennessee farm basins under 112 acres, so on larger ones it is only a curiosity.
    """
    return 0.0078 * length**0.77 * slope**-0.385 / 60


def travel(
    study: Study,
    terrain: Terrain,
    watershed: Watershed,
    cells: np.ndarray,
    cover: Cover,
    *,
    rain: float,
    cn: float,
    land_slope: float,
) -> TravelTime:
    """Travel time down the watershed's longest flow path.

    `cells` is the number of cells draining through each one, `rain` the 2-year, 24-hour depth (inches), `cn` the
    composite curve number and `land_slope` the basin's average (percent). The channel begins where the study's
    streams do.
    """
    options = study.options
    xy = np.array(watershed.flow_path.coords)
    rows, cols = rasterio.transform.rowcol(watershed.transform, xy[:, 0], xy[:, 1])
    with rasterio.open(terrain.drained) as source:
        height = source.read(1)[rows, cols]
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    along *= watershed.flow_path.simplify(SMOOTH).length / along[-1]  # without the zigzag of square cells
    codes = cover.classes[rows, cols]
    area = cells[rows, cols] * CELL**2 / SQ_MILE
    built = np.isin(cover.classes, DEVELOPED)
    parts = []

    def town(at: np.ndarray) -> bool:
        beside = [
            built[max(r - BESIDE, 0) : r + BESIDE + 1, max(c - BESIDE, 0) : c + BESIDE + 1].mean()
            for r, c in zip(np.array(rows)[at], np.array(cols)[at], strict=True)
        ]
        return float(np.mean(beside)) > 0.5

    def drop(start: float, end: float) -> float:
        fall = np.interp(start, along, height) - np.interp(end, along, height)
        return max(float(fall) / (end - start), LEAST_SLOPE)

    def add(kind: str, start: float, end: float, slope: float, hours: float, **rest) -> None:
        speed = (end - start) / hours / 3600
        parts.append({"kind": kind, "start_ft": start, "length_ft": end - start, "slope": slope, "speed_fps": speed}
                     | rest | {"hours": hours})  # fmt: skip

    top = drop(0, SHEET_LIMIT)
    n = SHEET_N[int(codes[0])]
    reached = sheet_length(n, top)
    add("sheet", 0.0, reached, top, sheet_hours(reached, n, top, rain), n=n, ground=CLASSES[int(codes[0])].name)

    is_channel = area >= options.stream_threshold_sqmi
    head = max(float(along[np.argmax(is_channel)]), reached)
    # shallow flow, a stretch of one cover at a time, at the slope of the whole run
    slope = drop(reached, head) if head > reached else LEAST_SLOPE
    edges = [reached, *(along[1:][(np.diff(codes) != 0) & (along[1:] > reached) & (along[1:] < head)]), head]
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        if end > start:
            code = int(codes[np.searchsorted(along, (start + end) / 2, side="right") - 1])
            speed = SHALLOW[code] * slope**0.5
            add("shallow", start, end, slope, (end - start) / speed / 3600, ground=CLASSES[code].name)

    edges = np.linspace(head, along[-1], max(round((along[-1] - head) / REACH), 1) + 1)
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        here = (along >= start) & (along <= end)
        in_town = town(here)
        drained = float(np.interp((start + end) / 2, along, area))
        width, depth = bankfull(drained, options.channel_region)
        slope = drop(start, end)
        rough = None if options.channel_region == "mountains" and not in_town else options.channel_n
        speed, n = channel_speed(width, depth, slope, rough)
        add("channel", start, end, slope, (end - start) / speed / 3600, n=n, ground="town" if in_town else "natural",
            drains_sqmi=drained, width_ft=width, depth_ft=depth)  # fmt: skip
    return TravelTime(pd.DataFrame(parts), lag_equation(float(along[-1]), cn, land_slope))
