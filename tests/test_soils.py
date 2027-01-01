"""Soil groups and their gaps, without downloads."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box
from test_delineate import BASIN, OUTLET, RIDGE, STREAM, study, terrain

from hydroreport import delineate, soils

MADE_UP = pd.DataFrame(
    [
        ("1", "Rock outcrop-Deep complex", "CO1", "Rock outcrop", "60", "D"),
        ("1", "Rock outcrop-Deep complex", "CO1", "Deep", "40", "B"),
        ("2", "Wet meadow", "CO1", "Wet", "50", "A/D"),
        ("2", "Wet meadow", "CO1", "Dry", "25", "C"),
        ("2", "Wet meadow", "CO1", "Urban land", "25", None),
        ("3", "Water", "CO1", "Water", "100", None),
    ],
    columns=["mukey", "muname", "areasymbol", "compname", "comppct_r", "hydgrp"],
)


def test_shares_count_every_soil_in_a_unit():
    found = soils.group_shares(MADE_UP)
    assert found.loc["1", soils.GROUPS].tolist() == [0, 0.4, 0, 0.6]
    # A/D is undrained, so D; urban land has no group and drops out: 50 of 75 and 25 of 75
    assert found.loc["2", soils.GROUPS].tolist() == pytest.approx([0, 0, 1 / 3, 2 / 3])
    assert found.dominant.tolist()[:2] == ["D", "D"]
    assert found.loc["3"].isna().all()


def test_equal_groups_count_as_the_slower():
    tie = MADE_UP.head(2).assign(comppct_r=["50", "50"])
    assert soils.group_shares(tie).dominant.tolist() == ["D"]


def test_gaps_take_the_nearest_unit_and_never_wrap_around():
    units = np.array([[1, 9, 9, 9, 9, 2]] * 3)
    assert soils.fill(units, units == 9).tolist() == [[1, 1, 1, 2, 2, 2]] * 3
    alone = np.array([[9, 9, 9, 2]])
    assert soils.fill(alone, alone == 9).tolist() == [[2, 2, 2, 2]]
    with pytest.raises(RuntimeError, match="no soil"):
        soils.fill(units, np.ones_like(units, dtype=bool))


def test_a_basin_split_between_two_soils_and_a_pond(tmp_path, monkeypatch):
    place = study(OUTLET, STREAM, stream_threshold_sqmi=0.02)
    ground = terrain(tmp_path)
    found = delineate.trace(place, ground)
    west, south, east, north = found.outline.bounds
    middle = west + 30 * 30  # 30 of the basin's 51 columns are rocky, 21 wet
    pond = box(west + 300, south + 300, west + 600, south + 600)  # 10 by 10 cells
    calls = []

    def download(study, area):
        calls.append(area)
        left = box(area[0], area[1], middle, area[3]).difference(pond)
        shapes = gpd.GeoDataFrame({"mukey": ["1", "2", "3"]}, geometry=[left, box(middle, *area[1:]), pond], crs=2232)
        return shapes, MADE_UP, {"CO1": "9/1/2026"}

    monkeypatch.setattr(soils, "_download", download)
    for _ in range(2):  # the second time from the saved files
        soil = soils.prepare(place, ground, found)
        by_group = soils.shares(soil, found.basin)
        rocky = 30 / (RIDGE - 9)
        assert by_group.all_soils_pct.sum() == pytest.approx(100)
        assert by_group.all_soils_pct["B"] == pytest.approx(100 * rocky * 0.4)
        assert by_group.dominant_pct["D"] == pytest.approx(100)
        assert soil.filled[found.basin].sum() == 100
        assert found.basin.sum() == BASIN
    assert len(calls) == 1


def test_a_refused_request_says_so(monkeypatch):
    class Reply:
        ok, status_code, text = False, 400, "Invalid query"

    monkeypatch.setattr(soils.requests, "post", lambda *_, **__: Reply())
    with pytest.raises(RuntimeError, match="Invalid query"):
        soils.query("SELECT")
