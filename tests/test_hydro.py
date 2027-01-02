from types import SimpleNamespace

import numpy as np
import pytest

from hydroreport import hydro, rain
from hydroreport.config import Options, Study


def test_runoff_matches_tr55_table_2_1():
    # rain (in), CN, runoff (in) from TR-55 table 2-1
    for p, cn, q in [(5.0, 80, 2.89), (3.0, 70, 0.71), (6.0, 90, 4.85), (2.0, 60, 0.06)]:
        assert float(hydro.runoff(p, cn)) == pytest.approx(q, abs=0.011)


def test_no_runoff_until_the_initial_abstraction_is_met():
    assert float(hydro.runoff(0.85, 70)) == 0  # Ia = 0.2 x 4.29 = 0.857 in
    assert float(hydro.runoff(0.87, 70)) > 0
    assert float(hydro.runoff(2.0, 100)) == pytest.approx(2.0)


def test_unit_hydrograph_holds_one_inch_and_peaks_near_484():
    area, tc = 5.0, 2.0
    step = hydro.STEP
    q = hydro.unit_hydrograph(area, tc, step)
    assert q.sum() * step == pytest.approx(hydro.CFS_HOURS_PER_SQMI_INCH * area)
    assert q.max() == pytest.approx(484 * area / (step / 2 + 0.6 * tc), rel=0.01)


def test_storm_hydrograph_keeps_the_runoff_volume():
    area, cn, tc, p = 15.4, 74, 3.0, 4.56
    step = hydro.STEP
    hours = np.arange(0, 24 + step / 2, step)
    q = hydro.hydrograph(p * rain.type_ii(hours), area, cn, tc, step)
    assert q.sum() * step == pytest.approx(float(hydro.runoff(p, cn)) * area * hydro.CFS_HOURS_PER_SQMI_INCH)


def test_time_step_too_long_is_refused():
    with pytest.raises(ValueError, match="too long"):
        hydro.unit_hydrograph(1, 1, 0.25)


def test_a_minute_is_short_enough():
    hours = np.arange(0, 24.001, hydro.STEP / 2)
    finer = hydro.hydrograph(4.56 * rain.type_ii(hours), 15.4, 74, 3.0, hydro.STEP / 2)
    usual = hydro.hydrograph(4.56 * rain.type_ii(hours[::2]), 15.4, 74, 3.0, hydro.STEP)
    assert usual.max() == pytest.approx(finer.max(), rel=0.004)


def test_whole_flood_matches_the_handbook():
    # NEH 630 chapter 16, example 16-1: 4.6 sq mi, CN 85, Tc 2.3 h, rain read every 0.3 h from a gauge's chart
    fallen = [0, 0.37, 0.87, 1.40, 1.89, 2.24, 2.48, 2.63, 2.70, 2.70, 2.70, 2.71, 2.77, 2.91, 3.20, 3.62, 4.08, 4.43]
    flow = hydro.hydrograph(np.array([*fallen, 4.70, 4.90, 5.00]), 4.6, 85, 2.3, 0.3)
    assert flow.max() == pytest.approx(2356, rel=0.01)
    assert flow.argmax() * 0.3 == pytest.approx(6.3)
    assert flow[9] == pytest.approx(1629, rel=0.01)  # the first of its two peaks
    assert flow.sum() == pytest.approx(33409, rel=0.01)


def test_other_peak_rate_factors_match_the_handbook():
    # table 16-5, and tables 16B-3 and 16B-5 at 0.5, 1.5 and 2 times the time to peak
    assert hydro.gamma_shape(484) == pytest.approx(3.7, abs=0.02)
    assert hydro.gamma_shape(238) == pytest.approx(1, abs=0.01)
    at = np.array([0.5, 1, 1.5, 2])
    assert hydro.dimensionless(at, 500) == pytest.approx([0.4677, 1, 0.6893, 0.2989], abs=0.002)
    assert hydro.dimensionless(at, 400) == pytest.approx([0.6081, 1, 0.7839, 0.4538], abs=0.002)
    with pytest.raises(ValueError, match="between 100 and 600"):
        hydro.gamma_shape(50)


@pytest.mark.parametrize("factor", [150, 300, 484, 600])
def test_every_unit_hydrograph_peaks_at_its_factor(factor):
    q = hydro.unit_hydrograph(5, 3, 0.05, factor)
    assert q.sum() * 0.05 == pytest.approx(5 * hydro.CFS_HOURS_PER_SQMI_INCH)
    assert q.max() == pytest.approx(factor * 5 / (0.025 + 1.8), rel=0.01)


def test_floods_keep_their_water():
    depths = np.outer(np.linspace(0.3, 2, len(rain.DURATIONS)), np.linspace(1, 3, len(rain.RETURN_PERIODS)))
    rainfall = SimpleNamespace(depths=depths)
    numbers = SimpleNamespace(runoff=lambda fallen, ia_ratio: hydro.runoff(fallen, 80, ia_ratio))
    study = Study("Test", "test", 39.0, -105.0, 2232, (2, 100), options=Options(areal_reduction=False))
    small, large = hydro.floods(study, rainfall, numbers, 6.0, 2.0)
    assert small.peak < large.peak and 12 < large.peak_hour < 15
    assert large.rain == pytest.approx(depths[-1, rain.RETURN_PERIODS.index(100)], rel=0.01)
    assert large.runoff == pytest.approx(float(hydro.runoff(large.rain, 80)))
    assert large.acre_feet == pytest.approx(large.runoff / 12 * 6 * 640, rel=0.001)
