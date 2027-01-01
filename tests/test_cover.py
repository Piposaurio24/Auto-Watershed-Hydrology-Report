"""TR-55's rows, and the land cover table, without downloads."""

from dataclasses import replace

import numpy as np
import pytest
from rasterio.transform import from_origin

from hydroreport import cover, dem
from hydroreport.config import Options, Study

STUDY = Study("Test", "test", 39.5, -105.5, 2232, (2,), options=Options(box_km=0.5))


def test_curve_numbers_rise_with_tighter_soil_and_worse_condition():
    for row, conditions in cover.TR55.items():
        for values in conditions.values():
            known = [v for v in values if v is not None]
            assert known == sorted(known) and known[0] >= 30, row
        for better, worse in (("good", "fair"), ("fair", "poor")):
            for low, high in zip(conditions.get(better, ()), conditions.get(worse, ()), strict=False):
                assert low is None or low <= high, row


def test_every_class_has_a_row_and_every_row_a_label():
    assert set(cover.LABELS) == set(cover.TR55)
    assert all(cover.tr55_row(STUDY, code)[0] in cover.TR55 for code in cover.CLASSES)


def test_the_study_chooses_what_shrubland_and_evergreens_are():
    juniper = Options(hydrologic_condition="fair", shrub_cover="pinyon_juniper", evergreen_cover="pinyon_juniper")
    arroyo = replace(STUDY, options=juniper)
    assert cover.tr55_row(STUDY, 52) == ("herbaceous", "good")
    assert cover.tr55_row(STUDY, 42) == ("woods", "good")
    assert cover.tr55_row(arroyo, 52) == cover.tr55_row(arroyo, 42) == ("pinyon_juniper", "fair")
    assert cover.tr55_row(arroyo, 23) == ("open_space", "good")  # lawns don't follow the range's condition
    assert cover.tr55_row(arroyo, 82) == ("small_grain", "good")  # the table has no fair row
    assert cover.tr55_row(arroyo, 11) == ("water", "any")
    with pytest.raises(ValueError, match="shrub_cover"):
        Options(shrub_cover="cactus")


def test_the_table_adds_up():
    classes = np.array([[71, 71, 71], [23, 23, 255]], dtype="uint8")
    paved = np.array([[0, 0, 0], [60, 40, 255]], dtype="uint8")
    land = cover.Cover(classes, paved, {})
    inside = np.array([[True, True, True], [True, False, False]])
    found = cover.table(STUDY, land, inside)
    assert list(found.nlcd) == [71, 23]
    assert list(found.share_pct) == [75, 25]
    assert list(found.impervious_pct) == [0, 60]
    assert found.acres.sum() == pytest.approx(4 * 900 / 43560)
    with pytest.raises(RuntimeError, match="no data"):
        cover.table(STUDY, land, np.ones((2, 3), dtype=bool))


def test_cover_lands_on_the_terrain_cells(tmp_path, monkeypatch):
    """A made-up service whose land is water west of the outlet and forest east of it."""
    west, south, east, north = dem.box(STUDY)
    shape = (round((north - south) / 30), round((east - west) / 30))
    ground = tmp_path / "ground.tif"
    dem._write(ground, np.zeros(shape, "float32"), crs=2232, transform=from_origin(west, north, 30, 30))
    calls = []

    def fetch(layer, bounds):
        calls.append(layer)
        x0, y0, x1, y1 = bounds
        cols, rows = int((x1 - x0) // 30) + 1, int((y1 - y0) // 30) + 1
        data = np.full((rows, cols), 42, dtype="uint8")
        data[:, : cols // 2] = 11
        return (data if "Cover" in layer else np.where(data == 42, 5, 0).astype("uint8")), from_origin(x0, y1, 30, 30)

    monkeypatch.setattr(cover, "_fetch", fetch)
    terrain = dem.Terrain(ground, ground, ground, {})
    found = cover.prepare(STUDY, terrain)
    assert found.classes.shape == shape
    assert set(np.unique(found.classes)) == {11, 42}
    assert (found.classes[:, 0] == 11).all() and (found.classes[:, -1] == 42).all()
    assert ((found.impervious == 5) == (found.classes == 42)).all()
    cover.prepare(STUDY, terrain)
    assert len(calls) == 2  # the second time it reads the saved files


def test_an_error_page_from_the_service_is_refused(monkeypatch):
    class Reply:
        content, text = b"<?xml version", "<ows:ExceptionText>no such coverage"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(cover.requests, "get", lambda *_, **__: Reply())
    with pytest.raises(RuntimeError, match="no such coverage"):
        cover._fetch("NLCD", (0, 0, 30, 30))
