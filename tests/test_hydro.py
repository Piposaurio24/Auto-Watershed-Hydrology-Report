import numpy as np
import pytest

from hydroreport import hydro, rain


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
    step = hydro.storm_step(tc)
    q = hydro.unit_hydrograph(area, tc, step)
    assert q.sum() * step == pytest.approx(hydro.CFS_HOURS_PER_SQMI_INCH * area)
    assert q.max() == pytest.approx(484 * area / (step / 2 + 0.6 * tc), rel=0.01)


def test_storm_hydrograph_keeps_the_runoff_volume():
    area, cn, tc, p = 15.4, 74, 3.0, 4.56
    step = hydro.storm_step(tc)
    hours = np.arange(0, 24 + step / 2, step)
    q = hydro.hydrograph(p * rain.type_ii(hours), area, cn, tc, step)
    assert q.sum() * step == pytest.approx(float(hydro.runoff(p, cn)) * area * hydro.CFS_HOURS_PER_SQMI_INCH)


def test_time_step_too_long_is_refused():
    with pytest.raises(ValueError, match="too long"):
        hydro.unit_hydrograph(1, 1, 0.25)


def test_storm_step_follows_the_0_133_tc_rule():
    for tc in (0.5, 1, 2.5, 6):
        assert hydro.storm_step(tc) <= 0.133 * tc
