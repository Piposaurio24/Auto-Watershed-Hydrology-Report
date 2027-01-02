from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from shapely.geometry import LineString

from hydroreport import tc
from hydroreport.config import Options, Study
from hydroreport.cover import CLASSES, Cover
from hydroreport.dem import CELL


def test_sheet_flow_matches_the_handbook():
    # NEH 630 chapter 15: the velocity method's example, and table 15-2
    assert tc.sheet_hours(100, 0.15, 0.08, 3.6) == pytest.approx(0.09, abs=0.005)
    assert tc.sheet_length(0.13, 0.01) == pytest.approx(77, abs=0.5)
    assert tc.sheet_length(0.80, 0.05) == pytest.approx(28, abs=0.5)
    assert tc.sheet_length(0.13, 0.05) == 100  # the formula gives 172


def test_lag_equation_matches_the_handbook():
    # NEH 630 chapter 15, Mawney Brook
    assert tc.lag_equation(3865, 63, 4.79) == pytest.approx(1.14, abs=0.01)
    with pytest.raises(ValueError, match="50 to 95"):
        tc.lag_equation(3865, 97, 4.79)


def test_channel_speed_matches_the_handbook():
    # table 15-5, section A-A: 48 square feet, hydraulic radius 2.18, n 0.040, slope 0.01, 6.3 ft/s
    width, depth = 16.45, 2.9666  # a rectangle of that radius
    assert width * depth / (width + 2 * depth) == pytest.approx(2.18, abs=0.01)
    assert tc.channel_speed(width, depth, 0.01, 0.040)[0] == pytest.approx(6.3, abs=0.1)


def test_mountain_roughness_matches_jarrett():
    assert tc.mountain_n(0.02, 2) == pytest.approx(0.079, abs=0.001)  # WRIR 85-4004's worked example
    assert tc.mountain_n(0.12, 2) == tc.mountain_n(0.04, 2)  # no steeper stream was measured


def test_speed_stops_at_critical_flow():
    assert tc.channel_speed(20, 2, 0.3, 0.04)[0] == pytest.approx((32.2 * 2) ** 0.5)


def test_every_land_cover_has_its_roughness():
    assert set(tc.SHEET_N) == set(tc.SHALLOW) == set(CLASSES)


def valley(tmp_path, **options):
    """A straight path 400 cells long falling 1 foot in 50, grass above and town below, draining more as it goes."""
    size = 401
    transform = rasterio.Affine(CELL, 0, 0, 0, -CELL, 0)
    height = np.tile(1000 - 0.02 * CELL * np.arange(size), (3, 1))
    path = tmp_path / "drained.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=3, width=size, count=1, dtype="float64", transform=transform
    ) as f:
        f.write(height, 1)
    classes = np.full((3, size), 71)
    classes[:, 200:] = 23
    cells = np.tile(np.arange(1, size + 1) * 31, (3, 1))  # 0.1 sq mi after 100 cells
    line = LineString([((col + 0.5) * CELL, -1.5 * CELL) for col in range(size)])
    study = Study("Test", "test", 39.0, -105.0, 2232, (2,), options=Options(**options))
    watershed = SimpleNamespace(flow_path=line, transform=transform)
    place = study, SimpleNamespace(drained=path), watershed, cells, Cover(classes, classes * 0, {})
    return tc.travel(*place, rain=2.0, cn=75, land_slope=5)


def test_the_path_is_covered_once_from_top_to_bottom(tmp_path):
    parts = valley(tmp_path).parts
    assert parts.length_ft.sum() == pytest.approx(400 * CELL)
    assert list(parts.start_ft)[1:] == pytest.approx(list(parts.start_ft + parts.length_ft)[:-1])
    assert list(dict.fromkeys(parts.kind)) == ["sheet", "shallow", "channel"]
    assert parts[parts.kind == "channel"].start_ft.iloc[0] == pytest.approx(100 * CELL, abs=CELL)
    assert parts.slope.to_numpy() == pytest.approx(0.02)
    assert (parts.length_ft / parts.speed_fps / 3600).sum() == pytest.approx(parts.hours.sum())


def test_rough_mountain_streams_are_slower_than_town_channels(tmp_path):
    channel = valley(tmp_path).parts.query("kind == 'channel'").groupby("ground").n.mean()
    assert channel["town"] == 0.04 and channel["natural"] > 0.08
    plains = valley(tmp_path, channel_region="plains", channel_n=0.05).parts.query("kind == 'channel'")
    assert set(plains.n) == {0.05}
