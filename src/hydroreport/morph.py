"""Morphometrics: the watershed's size, shape and steepness."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import rasterio
from shapely.geometry import LineString, MultiPolygon, Polygon

from hydroreport.delineate import Watershed
from hydroreport.dem import CELL, Terrain

MILE = 5280.0
# Lines traced along square cells zigzag. Corners nearer than this to a straight line are dropped: on circles and
# rectangles whose perimeter is known that gives it within 1%, where the raw steps are up to 41% too long.
SMOOTH = 1.5 * CELL


@dataclass(frozen=True)
class Shape:
    area_sqmi: float
    contributing_sqmi: float
    perimeter_mi: float
    compactness: float  # the perimeter over that of a circle of the same area: 1 is a circle
    lowest_ft: float
    mean_ft: float
    highest_ft: float
    hypsometric_integral: float  # where the mean height lies between lowest, 0, and highest, 1
    slope_pct: float  # the average steepness of the ground, not of the stream
    flow_path_mi: float
    flow_path_slope_ft_per_mi: float  # between 10% and 85% of its length above the outlet

    @property
    def relief_ft(self) -> float:
        return self.highest_ft - self.lowest_ft


def perimeter(outline: Polygon | MultiPolygon) -> float:
    """Length of the outer edge. Cells that touch the basin only at a corner are left out."""
    largest = max(getattr(outline, "geoms", [outline]), key=lambda part: part.area)
    return largest.exterior.simplify(SMOOTH).length


def compactness(perimeter: float, area: float) -> float:
    """Gravelius' coefficient. Any one unit of length, and its square."""
    return perimeter / (2 * math.sqrt(math.pi * area))


def slope(ground: np.ndarray, cell: float = CELL) -> np.ndarray:
    """Steepness at each cell, in percent, from its neighbours on either side."""
    down, right = np.gradient(ground, cell)
    return 100 * np.hypot(down, right)


def slope_10_85(flow_path: LineString, heights: np.ndarray, transform: rasterio.Affine) -> float:
    """Feet per mile between 10% and 85% of the way from the outlet to the divide. The path runs downstream."""
    top, bottom = (flow_path.interpolate(share, normalized=True) for share in (0.15, 0.90))
    high, low = (heights[rasterio.transform.rowcol(transform, p.x, p.y)] for p in (top, bottom))
    return float(high - low) / (0.75 * flow_path.simplify(SMOOTH).length / MILE)


def hypsometric(heights: np.ndarray, levels: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """Evenly spaced elevations from the lowest to the highest, and the percentage of the basin above each."""
    steps = np.linspace(heights.min(), heights.max(), levels)
    below = np.searchsorted(np.sort(heights), steps, side="right")
    return steps, 100 * (1 - below / heights.size)


def measure(watershed: Watershed, terrain: Terrain) -> Shape:
    """Every measure is of the whole basin, closed hollows included; only the flow path keeps to contributing land."""
    with rasterio.open(terrain.ground) as source:
        ground = source.read(1).astype("float64")
    with rasterio.open(terrain.drained) as source:
        drained = source.read(1)  # along the stream this is the culvert, not the road above it
    inside = ground[watershed.basin]
    edge = perimeter(watershed.outline)
    low, mean, high = inside.min(), inside.mean(), inside.max()
    return Shape(
        area_sqmi=watershed.area_sqmi,
        contributing_sqmi=watershed.contributing_sqmi,
        perimeter_mi=edge / MILE,
        compactness=compactness(edge / MILE, watershed.area_sqmi),
        lowest_ft=float(low),
        mean_ft=float(mean),
        highest_ft=float(high),
        hypsometric_integral=float((mean - low) / (high - low)),
        slope_pct=float(slope(ground)[watershed.basin].mean()),
        flow_path_mi=watershed.flow_path.simplify(SMOOTH).length / MILE,
        flow_path_slope_ft_per_mi=slope_10_85(watershed.flow_path, drained, watershed.transform),
    )
