"""Measures of shapes and slopes whose answer is known."""

import math

import numpy as np
import pytest
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely import affinity
from shapely.geometry import LineString, Point, box
from test_delineate import BASIN, OUTLET, RIDGE, STREAM, TOP, study, terrain

from hydroreport import delineate, morph

GRID = from_origin(-13_007, 13_011, 30, 30)


@pytest.mark.parametrize("angle", [0, 10, 22.5, 35, 45])
def test_the_perimeter_of_a_rectangle_at_any_angle(angle):
    shape = affinity.rotate(box(-9000, -5000, 9000, 5000), angle)
    cells = rasterize([shape], (880, 880), transform=GRID).astype(bool)
    assert morph.perimeter(delineate.outline(cells, GRID)) == pytest.approx(56_000, rel=0.01)


def test_a_circle_is_perfectly_compact():
    cells = rasterize([Point(0, 0).buffer(7920, quad_segs=200)], (880, 880), transform=GRID).astype(bool)
    outline = delineate.outline(cells, GRID)
    assert morph.compactness(morph.perimeter(outline), outline.area) == pytest.approx(1, abs=0.01)
    assert morph.compactness(4, 1) == pytest.approx(2 / math.sqrt(math.pi))  # a square


def test_slope_of_a_tilted_plane():
    row, col = np.mgrid[0:20, 0:20] * 30.0
    assert np.allclose(morph.slope(0.03 * row + 0.04 * col), 5)


def test_slope_between_10_and_85_percent():
    """A path 200 cells long falling 1 ft a cell, with a cliff at the top and a flat at the outlet that don't count."""
    fall = np.arange(200, -1, -1.0)
    fall[:20] += 500
    fall[185:] = fall[185]
    path = LineString([(15, -15), (15 + 200 * 30, -15)])
    found = morph.slope_10_85(path, fall[None, :], from_origin(0, 0, 30, 30))
    assert found == pytest.approx(5280 / 30, rel=0.01)


def test_hypsometric_curve_of_an_even_slope_is_straight():
    heights, above = morph.hypsometric(np.linspace(5000, 6000, 10_001), levels=5)
    assert heights == pytest.approx([5000, 5250, 5500, 5750, 6000])
    assert above == pytest.approx([100, 75, 50, 25, 0], abs=0.1)


def test_measuring_the_made_up_valley(tmp_path):
    ground = terrain(tmp_path)
    found = morph.measure(delineate.trace(study(OUTLET, STREAM, stream_threshold_sqmi=0.02), ground), ground)
    assert found.area_sqmi == found.contributing_sqmi == pytest.approx(BASIN * 900 / 5280**2)
    assert found.perimeter_mi == pytest.approx(2 * (81 + 51) * 30 / 5280, rel=0.01)
    assert found.relief_ft == pytest.approx(2 * (RIDGE - STREAM) + 0.5 * (OUTLET - TOP))
    assert found.lowest_ft < found.mean_ft < found.highest_ft
    assert found.flow_path_mi == pytest.approx(110 * 30 / 5280, rel=0.01)
    # the path's lower 80 cells fall 0.5 ft each and its upper 30 fall 2: 10% is cell 11 and 85% cell 93.5 of 110
    assert found.flow_path_slope_ft_per_mi == pytest.approx((69 * 0.5 + 13.5 * 2) / (82.5 * 30 / 5280), rel=0.03)
