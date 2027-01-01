import numpy as np
import pytest

from hydroreport import rain
from hydroreport.config import Options, Study

# NEH 630 chapter 4, figure 4-31: the largest share of the storm in each duration (hours)
NEH_RATIOS = {5 / 60: 0.114, 10 / 60: 0.201, 0.25: 0.270, 0.5: 0.380, 1: 0.454, 2: 0.538, 3: 0.595, 6: 0.707, 12: 0.841}

REPLY = "result = 'values';\nquantiles = [" + ", ".join(
    "[" + ", ".join(f"'{(row + 1) * (col + 1) / 10}'" for col in range(10)) + "]" for row in range(19)
) + "];\n"  # fmt: skip


@pytest.mark.parametrize(("hours", "share"), NEH_RATIOS.items())
def test_type_ii_matches_the_handbook(hours, share):
    start = np.arange(0, 24 - hours, 1 / 60)
    most = np.max(rain.type_ii(start + hours) - rain.type_ii(start))
    assert most == pytest.approx(share, abs=0.004)


# NEH 630 chapter 4, figure 4-63: Columbus, Ohio, 25-year depths, and figures 4-65 to 4-69: the storm made from them
COLUMBUS = np.array([0.65, 1.00, 1.23, 1.74, 2.25, 2.67, 2.84, 3.36, 3.90, 4.44])
COLUMBUS_STORM = {
    0.5: 0.0020, 2: 0.0113, 4.5: 0.0380, 6: 0.0608, 7.5: 0.0887, 9: 0.1216, 9.5: 0.1399, 10: 0.1594, 10.5: 0.1802,
    10.7: 0.1845, 11: 0.1993, 11.3: 0.2243, 11.5: 0.2466, 11.6: 0.2657, 11.7: 0.2903, 11.8: 0.3270, 11.9: 0.3770,
    12: 0.4608, 12.1: 0.6230, 12.2: 0.6730, 13: 0.8007, 15: 0.8784, 18: 0.9392, 21: 0.9797, 24: 1,
}  # fmt: skip


def test_the_storm_matches_the_handbooks_example():
    hours = np.array(list(COLUMBUS_STORM))
    assert rain.centred(hours, COLUMBUS) == pytest.approx(list(COLUMBUS_STORM.values()), abs=0.0002)


def test_smoothing_matches_the_handbooks_example():
    # NEH 630 figure 4-57: Bethlehem Upper Works, U.S. Virgin Islands, 25 and 50 years
    first = rain.smooth([0.76, 1.03, 1.33, 2.13, 3.15, 4.32, 4.85, 7.19, 10.48, 12.84])
    assert first == pytest.approx([0.62, 1.05, 1.40, 2.13, 3.15, 4.45, 5.44, 7.34, 9.76, 12.84], abs=0.011)
    second = rain.smooth([0.82, 1.12, 1.44, 2.31, 3.42, 4.81, 5.38, 8.30, 12.44, 15.54])
    assert second == pytest.approx([0.67, 1.14, 1.52, 2.31, 3.42, 4.90, 6.06, 8.37, 11.45, 15.54], abs=0.011)


def test_the_storm_holds_the_depth_of_every_duration():
    for depths in (COLUMBUS, rain.smooth([0.9, 1.32, 1.61, 2.17, 2.77, 3.26, 3.45, 3.82, 4.19, 4.56])):
        for hours, d in zip(rain.DURATIONS, depths, strict=True):
            if hours >= 1:
                share = np.diff(rain.centred(np.array([12 - hours / 2, 12 + hours / 2]), depths))
                assert share[0] * depths[-1] == pytest.approx(d)


def test_kinked_depths_are_refused_until_smoothed():
    kinked = np.array([0.5, 0.8, 1.0, 1.4, 1.8, 2.8, 2.82, 3.2, 3.6, 4.0])
    with pytest.raises(ValueError, match="smooth"):
        rain.centred(np.array([12.0]), kinked)
    rain.centred(np.array([12.0]), rain.smooth(kinked))


def test_rain_over_an_area_is_less_than_at_a_point():
    assert rain.areal_factor(24, 0) == 1
    assert rain.areal_factor(24, 15.7) == pytest.approx(0.987, abs=0.001)
    assert rain.areal_factor(1, 15.7) == pytest.approx(0.952, abs=0.001)
    assert rain.areal_factor(0.1, 15.7) == rain.areal_factor(0.5, 15.7)
    assert np.all(np.diff(rain.areal_factor(np.array([0.5, 1, 3, 6, 24]), 100)) > 0)


def test_the_study_options_shape_the_storm():
    table = np.tile(COLUMBUS[:, None], (1, 10))
    found = rain.Rainfall(table, table, table, 0.0, {})
    hours = np.array([11.5, 12.5, 24.0])

    def storm(**options):
        study = Study("Test", "test", 39.0, -105.0, 2232, (25,), options=Options(**options))
        return rain.design_storm(study, found, 10.0, 25, hours)

    point = storm(areal_reduction=False)
    assert point[1] - point[0] == pytest.approx(2.25) and point[2] == pytest.approx(4.44)
    assert storm()[2] == pytest.approx(4.44 * rain.areal_factor(24, 10.0))
    assert storm(areal_reduction=False, rainfall_distribution="type_ii") == pytest.approx(4.44 * rain.type_ii(hours))


def test_reading_the_pfds_reply():
    table = rain.parse_pfds(REPLY)
    assert table.shape == (10, 10)
    assert rain.depth(table, 24, 100) == 7.0  # tenth row, seventh column
    with pytest.raises(ValueError, match="no 4-hour"):
        rain.depth(table, 4, 100)


def test_a_point_outside_atlas14_is_an_error():
    with pytest.raises(ValueError, match="no depths"):
        rain.parse_pfds("result = 'none';")
