"""Watershed: move the outlet onto its stream, and trace the land, the streams and the longest flow path above it.

Water leaves each cell toward the steepest of its eight neighbours (D8). WhiteboxTools works out those directions and
how many cells drain through each one; the tracing here follows them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import rasterio
import whitebox_workflows
from affine import Affine
from pyproj import Transformer
from rasterio.features import shapes
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, shape
from shapely.ops import unary_union

from hydroreport.config import Study
from hydroreport.dem import CELL, Terrain

SQ_MILE = 5280.0**2  # square feet
ACRE = 43560.0
# WhiteboxTools' code for each direction: the step in rows and columns to the cell that receives the water
STEPS = {1: (-1, 1), 2: (0, 1), 4: (1, 1), 8: (1, 0), 16: (1, -1), 32: (0, -1), 64: (-1, -1), 128: (-1, 0)}
MATTERS = 0.05  # a nearby stream with this share of the basin's area is worth a warning

Cell = tuple[int, int]


@dataclass(frozen=True)
class Hollow:
    """A real hollow, such as a quarry, that keeps the water reaching it."""

    catchment: np.ndarray  # True for every cell that drains into it, itself included
    depth_ft: float
    volume_acre_ft: float  # what it holds before spilling over its rim


@dataclass(frozen=True)
class Watershed:
    outlet: Cell
    moved_ft: float  # how far the outlet was moved to reach its stream
    distance: np.ndarray  # feet along the flow to the outlet; NaN outside the basin
    closed: np.ndarray  # True for the part of the basin that drains into a hollow and stays there
    streams: list[LineString]
    flow_path: LineString  # from the divide down to the outlet, starting on land that reaches it
    hollows: list[Hollow]
    transform: Affine
    crs: int
    warnings: list[str] = field(default_factory=list)

    @cached_property
    def basin(self) -> np.ndarray:
        return np.isfinite(self.distance)

    @property
    def area_sqmi(self) -> float:
        """All the land that slopes to the outlet, closed hollows included."""
        return self.basin.sum() * CELL**2 / SQ_MILE

    @property
    def contributing_sqmi(self) -> float:
        """The land whose water can reach the outlet."""
        return (self.basin & ~self.closed).sum() * CELL**2 / SQ_MILE

    @property
    def outline(self) -> Polygon | MultiPolygon:
        return outline(self.basin, self.transform)

    @property
    def outlet_point(self) -> Point:
        return Point(rasterio.transform.xy(self.transform, *self.outlet))


def flow(terrain: Terrain) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's direction code, and how many cells drain through it, itself included."""
    wbe = whitebox_workflows.WbEnvironment()
    wbe.verbose = False
    drained = wbe.read_raster(str(terrain.drained))
    with rasterio.open(terrain.drained) as source:
        if not np.array_equal(np.squeeze(drained.to_numpy()), source.read(1)):
            raise RuntimeError("WhiteboxTools did not read the drained terrain as it was written")
    pointer = wbe.hydrology.d8_pointer(dem=drained)
    cells = wbe.hydrology.d8_flow_accum(input=pointer, input_is_pointer=True, out_type="cells")
    return np.squeeze(pointer.to_numpy()).astype("uint8"), np.squeeze(cells.to_numpy()).astype("int64")


def upstream(pointer: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Feet along the flow from every cell down to the cells marked in `start`. NaN where water goes elsewhere."""
    distance = np.full(pointer.shape, np.nan)
    rows, cols = np.nonzero(start)
    distance[rows, cols] = 0
    while rows.size:
        found = []
        for code, (down, right) in STEPS.items():
            r, c = rows - down, cols - right  # the neighbour that would flow here with this code
            on_map = (r >= 0) & (r < pointer.shape[0]) & (c >= 0) & (c < pointer.shape[1])
            r, c, to_r, to_c = r[on_map], c[on_map], rows[on_map], cols[on_map]
            new = (pointer[r, c] == code) & np.isnan(distance[r, c])
            r, c = r[new], c[new]
            distance[r, c] = distance[to_r[new], to_c[new]] + CELL * np.hypot(down, right)
            found.append((r, c))
        rows, cols = (np.concatenate(part) for part in zip(*found, strict=True))
    return distance


def downstream(pointer: np.ndarray, cell: Cell, end: Cell | None = None) -> list[Cell]:
    """The cells water crosses from `cell`, until `end` or the edge of the map."""
    path = [cell]
    while path[-1] != end and (code := int(pointer[path[-1]])):
        (row, col), (down, right) = path[-1], STEPS[code]
        if not (0 <= row + down < pointer.shape[0] and 0 <= col + right < pointer.shape[1]):
            break
        path.append((row + down, col + right))
    return path


def snap(study: Study, cells: np.ndarray, transform: Affine) -> tuple[Cell, float]:
    """The stream cell nearest to the study's outlet, and how far away it is in feet.

    The nearest, not the largest: within reach of the outlet, the largest can be a bigger river next door.
    """
    x, y = Transformer.from_crs(4326, study.crs, always_xy=True).transform(study.lon, study.lat)
    away = _feet_from(x, y, cells.shape, transform)
    is_stream = cells >= _stream_cells(study)
    away = np.where(is_stream, away, np.inf)
    nearest = np.unravel_index(np.argmin(away), away.shape)
    limit = study.options.snap_distance_m * 3937 / 1200
    if away[nearest] > limit:
        raise RuntimeError(
            f"no stream draining {study.options.stream_threshold_sqmi:g} sq mi or more within {limit:.0f} ft of the "
            "outlet; move the outlet, or raise snap_distance_m"
        )
    return (int(nearest[0]), int(nearest[1])), float(away[nearest])


def _feet_from(x: float, y: float, size: tuple[int, int], transform: Affine) -> np.ndarray:
    rows, cols = np.ogrid[: size[0], : size[1]]
    return np.hypot(transform.c + (cols + 0.5) * CELL - x, transform.f - (rows + 0.5) * CELL - y)


def _stream_cells(study: Study) -> float:
    return study.options.stream_threshold_sqmi * SQ_MILE / CELL**2


def neighbours(
    study: Study, pointer: np.ndarray, cells: np.ndarray, outlet: Cell, basin: np.ndarray, transform: Affine
) -> list[str]:
    """Warn of another stream so near the outlet that a small error in either could add it to the basin."""
    x, y = rasterio.transform.xy(transform, *outlet)
    near = _feet_from(x, y, cells.shape, transform) <= study.options.snap_distance_m * 3937 / 1200
    other = near & ~basin & (cells >= max(_stream_cells(study), MATTERS * cells[outlet]))
    for cell in downstream(pointer, outlet):  # the outlet's own stream, farther down, is no neighbour
        other[cell] = False
    if not other.any():
        return []
    row, col = np.unravel_index(np.argmax(np.where(other, cells, 0)), cells.shape)
    area, ours = (cells[c] * CELL**2 / SQ_MILE for c in ((row, col), outlet))
    away = CELL * np.hypot(row - outlet[0], col - outlet[1])
    return [
        f"a stream draining {area:.2f} sq mi passes {away:.0f} ft from the outlet, outside the "
        f"{ours:.2f} sq mi traced: check which side of the outlet it joins"
    ]


def hollow(study: Study, terrain: Terrain, pointer: np.ndarray, lat: float, lon: float) -> Hollow:
    """The hollow at a point, up to the level where it would spill, and all the land that drains into it."""
    wbe = whitebox_workflows.WbEnvironment()
    wbe.verbose = False
    full = np.squeeze(wbe.hydrology.fill_depressions(dem=wbe.read_raster(str(terrain.ground))).to_numpy())
    with rasterio.open(terrain.ground) as source:
        depth = full - source.read(1)
        x, y = Transformer.from_crs(4326, study.crs, always_xy=True).transform(lon, lat)
        here = source.index(x, y)
    wet = depth > 0.1  # feet
    if not wet[here]:
        raise ValueError(f"the ground at {lat}, {lon} is not in a hollow")
    inside = np.zeros(wet.shape, dtype=bool)
    inside[here] = True
    edge = [here]
    while edge:
        row, col = edge.pop()
        for down, right in STEPS.values():
            cell = (row + down, col + right)
            if 0 <= cell[0] < wet.shape[0] and 0 <= cell[1] < wet.shape[1] and wet[cell] and not inside[cell]:
                inside[cell] = True
                edge.append(cell)
    volume = depth[inside].sum() * CELL**2 / ACRE
    return Hollow(np.isfinite(upstream(pointer, inside)), float(depth[inside].max()), float(volume))


def outline(mask: np.ndarray, transform: Affine) -> Polygon | MultiPolygon:
    """The edge of the marked cells, in the map's units."""
    return unary_union([shape(g) for g, _ in shapes(mask.astype("uint8"), mask=mask, transform=transform)])


def stream_lines(pointer: np.ndarray, is_stream: np.ndarray, outlet: Cell, transform: Affine) -> list[LineString]:
    """One line for each reach: from a stream's start or a junction down to the next junction or the outlet."""
    feeders = np.zeros(is_stream.shape, dtype=int)
    for cell in zip(*np.nonzero(is_stream), strict=True):
        if cell != outlet:
            feeders[receiver(pointer, cell)] += 1
    lines = []
    for start in zip(*np.nonzero(is_stream & (feeders != 1)), strict=True):
        path = [start]
        while path[-1] != outlet and (len(path) == 1 or feeders[path[-1]] == 1):
            path.append(receiver(pointer, path[-1]))
        if len(path) > 1:
            lines.append(_line(path, transform))
    return lines


def receiver(pointer: np.ndarray, cell: Cell) -> Cell:
    down, right = STEPS[int(pointer[cell])]
    return cell[0] + down, cell[1] + right


def _line(path: list[Cell], transform: Affine) -> LineString:
    rows, cols = zip(*path, strict=True)
    return LineString(np.column_stack(rasterio.transform.xy(transform, rows, cols)))


def trace(study: Study, terrain: Terrain) -> Watershed:
    """The watershed above the study's outlet."""
    with rasterio.open(terrain.drained) as source:
        transform = source.transform
    pointer, cells = flow(terrain)
    outlet, moved = snap(study, cells, transform)
    start = np.zeros(pointer.shape, dtype=bool)
    start[outlet] = True
    distance = upstream(pointer, start)
    basin = np.isfinite(distance)
    if basin[[0, -1]].any() or basin[:, [0, -1]].any():
        raise RuntimeError(
            f"the watershed reaches the edge of the terrain, so part of it is missing: raise box_km above "
            f"{study.options.box_km:g} in studies/{study.slug}.yaml"
        )
    hollows = [hollow(study, terrain, pointer, lat, lon) for lat, lon in study.hollows]
    closed = np.zeros(basin.shape, dtype=bool)
    for each in hollows:
        if each.catchment[outlet]:
            raise ValueError("the outlet itself lies in one of the study's hollows")
        closed |= each.catchment & basin
    farthest = np.unravel_index(np.nanargmax(np.where(closed, np.nan, distance)), distance.shape)
    return Watershed(
        outlet=outlet,
        moved_ft=moved,
        distance=distance,
        closed=closed,
        streams=stream_lines(pointer, basin & (cells >= _stream_cells(study)), outlet, transform),
        flow_path=_line(downstream(pointer, (int(farthest[0]), int(farthest[1])), outlet), transform),
        hollows=hollows,
        transform=transform,
        crs=study.crs,
        warnings=neighbours(study, pointer, cells, outlet, basin, transform),
    )
