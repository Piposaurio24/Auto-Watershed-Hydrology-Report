"""The terrain steps, on a made-up USGS file kept on disk: no downloads."""

import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from hydroreport import dem
from hydroreport.config import Options, Study

STUDY = Study("Test", "test", 39.5, -105.5, 2232, (2,), options=Options(box_km=0.5))


@pytest.fixture
def usgs(tmp_path, monkeypatch):
    """A tilted plain, 2,000 m high at the outlet and falling 0.02 m per metre to the east, with one pit."""
    res = 1 / 10800
    size = 400
    west, north = -105.5 - size / 2 * res, 39.5 + size / 2 * res
    col = np.arange(size) + 0.5
    metres_east = (col - size / 2) * res * 111_320 * np.cos(np.radians(39.5))
    heights = np.tile(2000 - 0.02 * metres_east, (size, 1)).astype("float32")
    heights[200:204, 180:184] -= 5
    path = tmp_path / "usgs_{name}.tif"
    grid = {"height": size, "width": size, "count": 1, "dtype": "float32", "crs": 4269, "nodata": -999999}
    with rasterio.open(
        str(path).format(name="n40w106"), "w", driver="GTiff", transform=from_origin(west, north, res, res), **grid
    ) as out:
        out.write(heights, 1)
    monkeypatch.setattr(dem, "TILES", str(path))
    return tmp_path


def read(path):
    with rasterio.open(path) as source:
        return source.read(1), source


def test_tiles_are_named_for_their_north_west_corner():
    assert dem.tile_names(-105.3, 39.6, -105.1, 39.8) == ["n40w106"]
    # a box over a corner of the grid needs four
    assert sorted(dem.tile_names(-105.1, 38.9, -104.9, 39.1)) == ["n39w105", "n39w106", "n40w105", "n40w106"]


def test_heights_and_distances_are_both_in_feet(usgs):
    ground, source = read(dem.prepare(STUDY, usgs / "cache").ground)
    assert source.res == (30, 30)
    assert source.crs.to_epsg() == 2232
    middle = ground[ground.shape[0] // 2 + 20, ground.shape[1] // 2]
    assert middle == pytest.approx(2000 * 3937 / 1200, abs=2)
    fall = (ground[5, 5] - ground[5, -5]) / (30 * (ground.shape[1] - 10))
    assert fall == pytest.approx(0.02, rel=0.02)  # the same slope as in metres


def test_every_cell_can_drain_afterwards(usgs):
    terrain = dem.prepare(STUDY, usgs / "cache")
    ground, _ = read(terrain.ground)
    drained, _ = read(terrain.drained)
    assert dem.pits(ground).any()
    assert not dem.pits(drained).any()


def test_large_edits_point_to_the_hollow(usgs):
    terrain = dem.prepare(STUDY, usgs / "cache")
    place = dem.large_edits(terrain, feet=10)[0]  # the hollow is 5 m, or 16.4 ft, deep
    assert abs(place["feet"]) > 10
    assert (place["lat"], place["lon"]) == pytest.approx((39.5, -105.5), abs=0.003)
    assert dem.large_edits(terrain, feet=20) == []


def test_a_second_run_downloads_nothing(usgs, monkeypatch):
    first = dem.prepare(STUDY, usgs / "cache")
    monkeypatch.setattr(dem, "download", lambda *_: pytest.fail("downloaded again"))
    assert dem.prepare(STUDY, usgs / "cache") == first
    assert json.loads((first.raw.parent / "source.json").read_text())["tiles"][0]["tile"] == "n40w106"


def test_a_box_past_the_data_is_an_error(usgs):
    wide = Study("Wide", "wide", 39.5, -105.5, 2232, (2,), options=Options(box_km=5))
    with pytest.raises(RuntimeError, match="no elevation for"):
        dem.prepare(wide, usgs / "cache")
    assert not list((usgs / "cache").rglob("raw.tif"))


def test_a_raster_whitebox_misreads_is_refused(usgs):
    ground = dem.prepare(STUDY, usgs / "cache").ground
    with rasterio.open(ground) as source:
        heights, profile = source.read(1), source.profile
    copy = usgs / "predictor.tif"
    with rasterio.open(copy, "w", **(profile | {"predictor": 3})) as out:
        out.write(heights, 1)
    with pytest.raises(RuntimeError, match="did not read"):
        dem.drain(copy, usgs / "never.tif")


def test_a_missing_usgs_file_is_named(usgs):
    elsewhere = Study("Far", "far", 41.5, -105.5, 2232, (2,), options=Options(box_km=0.5))
    with pytest.raises(RuntimeError, match="n42w106"):
        dem.prepare(elsewhere, usgs / "cache")


def test_pits_finds_a_hollow_and_a_flat():
    heights = np.add.outer(np.arange(6.0), np.arange(6.0))
    assert not dem.pits(heights).any()
    heights[3, 3] = 0
    assert np.argwhere(dem.pits(heights)).tolist() == [[3, 3]]
    assert dem.pits(np.ones((4, 4))).sum() == 4
