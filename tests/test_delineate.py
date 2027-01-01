"""Tracing a watershed on made-up ground whose basin is known to the cell."""

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from hydroreport import delineate, dem
from hydroreport.config import Options, Study

ROWS, COLS = 130, 121
TOP, LEFT, RIDGE, STREAM, OUTLET = 10, 10, 60, 30, 90
NEXT_STREAM = 91
BASIN = (OUTLET - TOP + 1) * (RIDGE - LEFT + 1)  # cells
TRANSFORM = from_origin(3_000_000, 1_600_000, dem.CELL, dem.CELL)


def study(row: int, col: int, hollows=(), **options) -> Study:
    """A study whose outlet is the middle of a cell."""
    return Study("Test", "test", *degrees(row, col), 2232, (2,), hollows=hollows, options=Options(**options))


def degrees(row: int, col: int) -> tuple[float, float]:
    x, y = rasterio.transform.xy(TRANSFORM, row, col)
    lon, lat = Transformer.from_crs(2232, 4326, always_xy=True).transform(x, y)
    return lat, lon


def terrain(folder, pit=None) -> dem.Terrain:
    """Two valleys side by side, both falling gently south, with a ridge between them and divides above and to the left.

    The sides are four times steeper than the stream, so water crosses them straight, then turns down the valley.
    """
    row, col = np.mgrid[0:ROWS, 0:COLS].astype("float64")
    across = 2 * np.minimum(abs(col - STREAM), abs(col - NEXT_STREAM))
    across = np.where(col < LEFT, 2 * (STREAM - LEFT) - (LEFT - col), across)
    along = np.where(row < TOP, -0.25 * (TOP - row), -0.5 * (row - TOP))
    ground = (5000 + across + along).astype("float32")
    if pit:
        ground[pit] -= 50
    paths = [folder / f"{name}.tif" for name in ("raw", "ground", "drained")]
    dem._write(paths[1], ground, crs=2232, transform=TRANSFORM, nodata=dem.NODATA)
    dem.drain(paths[1], paths[2])
    return dem.Terrain(*paths, source={})


def test_the_basin_is_exact(tmp_path):
    found = delineate.trace(study(OUTLET, STREAM, stream_threshold_sqmi=0.02), terrain(tmp_path))
    expected = np.zeros((ROWS, COLS), dtype=bool)
    expected[TOP : OUTLET + 1, LEFT : RIDGE + 1] = True
    assert np.array_equal(found.basin, expected)
    assert found.area_sqmi == found.contributing_sqmi == pytest.approx(BASIN * 900 / 5280**2)
    assert found.outline.area == pytest.approx(BASIN * 900)
    assert found.warnings == []


def test_the_longest_flow_path_runs_from_the_far_corner(tmp_path):
    found = delineate.trace(study(OUTLET, STREAM, stream_threshold_sqmi=0.02), terrain(tmp_path))
    assert found.flow_path.length == pytest.approx(30 * ((RIDGE - STREAM) + (OUTLET - TOP)))
    assert found.flow_path.coords[0] == pytest.approx(rasterio.transform.xy(TRANSFORM, TOP, RIDGE))
    assert found.flow_path.coords[-1] == pytest.approx(rasterio.transform.xy(TRANSFORM, OUTLET, STREAM))
    assert len(found.streams) == 1


def test_the_outlet_moves_to_the_nearest_stream(tmp_path):
    ground = terrain(tmp_path)
    found = delineate.trace(study(OUTLET, STREAM + 4, stream_threshold_sqmi=0.02), ground)
    assert found.outlet == (OUTLET, STREAM)
    assert found.moved_ft == pytest.approx(120, abs=1)
    with pytest.raises(RuntimeError, match="no stream draining"):
        delineate.trace(study(OUTLET, STREAM + 20, stream_threshold_sqmi=0.02), ground)


def test_another_stream_within_reach_gives_a_warning(tmp_path):
    options = {"stream_threshold_sqmi": 0.02, "snap_distance_m": 600}
    found = delineate.trace(study(OUTLET, STREAM, **options), terrain(tmp_path))
    assert found.outlet == (OUTLET, STREAM)
    assert len(found.warnings) == 1 and "check which side" in found.warnings[0]


def test_a_basin_cut_off_by_the_map_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="raise box_km"):
        delineate.trace(study(ROWS - 1, STREAM, stream_threshold_sqmi=0.02), terrain(tmp_path))


def test_a_quarry_keeps_its_water(tmp_path):
    ground = terrain(tmp_path, pit=np.s_[40:45, 45:50])
    quarry = study(OUTLET, STREAM, hollows=(degrees(42, 47),), stream_threshold_sqmi=0.02)
    found = delineate.trace(quarry, ground)
    assert found.basin.sum() == BASIN  # the land is the same
    assert found.closed[40:45, 45 : RIDGE + 1].all()  # the pit and the slope above it
    assert 80 <= found.closed.sum() < 200
    assert found.contributing_sqmi == pytest.approx((BASIN - found.closed.sum()) * 900 / 5280**2)
    assert found.hollows[0].depth_ft == pytest.approx(47.5)  # floor at 4,963 ft, low point of the rim at 5,010.5
    first = rasterio.transform.rowcol(TRANSFORM, *found.flow_path.coords[0])
    assert not found.closed[first]
    with pytest.raises(ValueError, match="not in a hollow"):
        delineate.trace(study(OUTLET, STREAM, hollows=(degrees(70, 47),), stream_threshold_sqmi=0.02), ground)


def test_streams_are_split_at_junctions():
    pointer = np.array([[4, 0, 16], [0, 8, 0], [0, 8, 0]], dtype="uint8")  # a Y: two arms meet, then flow south
    lines = delineate.stream_lines(pointer, pointer > 0, (2, 1), TRANSFORM)
    assert sorted(round(line.length) for line in lines) == [30, 42, 42]
