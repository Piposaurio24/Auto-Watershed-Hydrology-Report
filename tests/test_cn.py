from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from hydroreport import cn, hydro
from hydroreport.config import Options, Study
from hydroreport.cover import Cover
from hydroreport.soils import Soils

STUDY = Study("Test", "test", 39.0, -105.0, 2232, (100,))


def land(classes, impervious, units, shares, dominant):
    table = pd.DataFrame(shares, columns=["A", "B", "C", "D"]).assign(dominant=dominant)
    classes = np.array(classes)
    cover = Cover(classes, np.array(impervious), {})
    return cover, Soils(np.array(units), table, np.zeros(classes.shape, bool), {}), np.ones(classes.shape, bool)


def test_dry_and_wet_numbers_follow_table_10_1():
    assert cn.adjust(70, "I") == 51 and cn.adjust(70, "III") == 85
    assert cn.adjust(98, "I") == 94 and cn.adjust(30, "III") == 50
    assert cn.adjust(72.8, "II") == 72.8
    assert len(cn.AVERAGE) == len(cn.DRY) == len(cn.WET) == 77
    assert all(np.diff(cn.AVERAGE) > 0) and all(np.diff(cn.DRY) >= 0) and all(np.diff(cn.WET) >= 0)
    # Hawkins' formulas were fitted to the same table
    middle = np.arange(40, 96)
    assert np.abs(cn.adjust(middle, "I") - 4.2 * middle / (10 - 0.058 * middle)).max() < 2
    assert np.abs(cn.adjust(middle, "III") - 23 * middle / (10 + 0.13 * middle)).max() < 2


def test_group_a_takes_group_b_where_the_table_has_none():
    assert list(cn.numbers("herbaceous", "good")) == [62, 62, 74, 85]
    assert list(cn.numbers("desert_shrub", "good")) == [49, 68, 79, 84]


def test_measured_cover_reads_between_the_conditions():
    # NEH 630 figure 9-1, herbaceous: the table's rows are the lines at 15, 50 and 85 percent cover
    assert list(cn.numbers("herbaceous", "fair", 50)) == list(cn.numbers("herbaceous", "fair"))
    assert list(cn.numbers("herbaceous", "fair", 85)) == list(cn.numbers("herbaceous", "good"))
    assert cn.numbers("herbaceous", "fair", 67.5)[2] == pytest.approx(77.5)


def test_a_study_can_give_its_measured_cover():
    place = land([[71, 52]], [[0, 0]], [[0, 0]], [[0, 0, 1, 0]], ["C"])
    options = Options(ground_cover={"herbaceous": 67.5}, hydrologic_condition="fair", shrub_cover="pinyon_juniper")
    found = cn.combine(replace(STUDY, options=options), *place)
    assert found.composite == pytest.approx((77.5 + 73) / 2)  # the shrubland has no measurement and stays fair
    assert set(found.table.condition) == {"67.5% cover", "fair"}


def test_pavement_follows_equation_9_1():
    # NEH 630 example 9-1: lawn of 61 on group B soil, 20 percent paved, gives 68.4
    found = cn.combine(STUDY, *land([[22]], [[20]], [[0]], [[0, 1, 0, 0]], ["B"]))
    assert found.composite == pytest.approx(68.4)
    assert found.cells[0, 0] == pytest.approx(68.4)


def test_every_soil_of_a_unit_counts():
    place = land([[42, 42]], [[0, 0]], [[0, 0]], [[0, 0.35, 0, 0.65]], ["D"])
    assert cn.combine(STUDY, *place).composite == pytest.approx(0.35 * 55 + 0.65 * 77)
    assert cn.combine(STUDY, *place, dominant_only=True).composite == 77
    assert cn.combine(STUDY, *place).table.share.sum() == pytest.approx(1)


def test_cells_outside_the_mask_do_not_count():
    cover, soils, inside = land([[42, 11]], [[0, 0]], [[0, 65535]], [[0, 0, 0, 1]], ["D"])
    inside[0, 1] = False
    found = cn.combine(STUDY, cover, soils, inside)
    assert found.composite == 77 and np.isnan(found.cells[0, 1])


def test_moisture_is_applied_to_each_part():
    wet = replace(STUDY, options=Options(amc="III"))
    found = cn.combine(wet, *land([[42]], [[50]], [[0]], [[0, 0, 0, 1]], ["D"]))
    assert found.composite == pytest.approx((89 + 99) / 2)


def test_averaging_runoff_and_averaging_numbers():
    # NEH 630 examples 10-3 and 10-4: 400 acres at 75 and 230 acres at 69, 5.1 inches of rain
    table = pd.DataFrame({"cn": [75.0, 69.0], "share": [400 / 630, 230 / 630]})
    both = cn.CurveNumbers(table, np.empty(0))
    assert both.composite == pytest.approx(72.8, abs=0.02)
    assert float(both.runoff(5.1)) == pytest.approx(2.35, abs=0.01)
    assert float(hydro.runoff(5.1, both.composite)) == pytest.approx(2.34, abs=0.01)
    # averaging the numbers hides the runoff of pavement in a small storm
    town = cn.CurveNumbers(pd.DataFrame({"cn": [98.0, 61.0], "share": [0.2, 0.8]}), np.empty(0))
    assert float(town.runoff(1.0)) > 5 * float(hydro.runoff(1.0, town.composite))
