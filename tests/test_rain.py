import numpy as np
import pytest

from hydroreport import rain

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


def test_nested_storm_holds_every_atlas14_depth():
    depths = np.array([0.6, 0.9, 1.1, 1.6, 2.1, 2.5, 2.7, 3.2, 3.7, 4.2])
    for hours, d in zip(rain.DURATIONS, depths, strict=True):
        share = rain.nested(12 + hours / 2, depths) - rain.nested(12 - hours / 2, depths)
        assert share * depths[-1] == pytest.approx(d)


def test_reading_the_pfds_reply():
    table = rain.parse_pfds(REPLY)
    assert table.shape == (10, 10)
    assert rain.depth(table, 24, 100) == 7.0  # tenth row, seventh column
    with pytest.raises(ValueError, match="no 4-hour"):
        rain.depth(table, 4, 100)


def test_a_point_outside_atlas14_is_an_error():
    with pytest.raises(ValueError, match="no depths"):
        rain.parse_pfds("result = 'none';")
