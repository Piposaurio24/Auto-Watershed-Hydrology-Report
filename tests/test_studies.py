from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest

from hydroreport import usgs
from hydroreport.config import Options, load_study

ROOT = Path(__file__).resolve().parent.parent
SAVED = ROOT / "data" / "test_basins"
STUDIES = sorted((ROOT / "studies").glob("*.yaml"))


def test_there_are_three_studies():
    assert len(STUDIES) == 3


@pytest.mark.parametrize("path", STUDIES, ids=lambda p: p.stem)
def test_study_matches_its_saved_basin(path):
    study = load_study(path)
    basin = gpd.read_file(SAVED / "basins.geojson").set_index("slug").loc[study.slug]
    assert basin.gauge == study.gauge
    # the plan's limits for v1: under 20 square miles, areas within 5%
    assert basin.streamstats_sqmi < 20
    assert usgs.area_sqmi(basin.geometry) == pytest.approx(basin.streamstats_sqmi, rel=0.001)
    assert basin.streamstats_sqmi == pytest.approx(basin.published_sqmi, rel=0.05)


def test_saved_peaks_and_rain_cover_every_gauge():
    gauges = {load_study(p).gauge for p in STUDIES}
    assert set(pd.read_csv(SAVED / "peaks.csv", dtype={"site": str}).site) == gauges
    rain = pd.read_csv(SAVED / "rain.csv", dtype={"gauge": str})
    assert set(rain.gauge) == gauges
    assert (rain.sort_values("years").groupby(["gauge", "hours"]).depth_in.diff().dropna() >= 0).all()


def test_big_arroyo_uses_its_measured_cover_and_the_rest_keep_the_defaults():
    options = {load_study(p).slug: load_study(p).options for p in STUDIES}
    juniper = {"shrub_cover": "pinyon_juniper", "evergreen_cover": "pinyon_juniper"}
    measured = {"herbaceous": 75.5, "pinyon_juniper": 80.9}
    assert options["big_arroyo"] == Options(
        hydrologic_condition="fair", ground_cover=measured, channel_region="plains", **juniper
    )
    yearly = pd.read_csv(SAVED / "ground_cover.csv")
    assert [yearly.grassland_pct.median(), yearly.shrubland_pct.median()] == list(measured.values())
    assert options["rock_creek"] == Options(shrub_cover="oak_aspen")
    assert options["lena_gulch"] == Options()


def test_a_misspelled_option_is_refused(tmp_path):
    path = tmp_path / "typo.yaml"
    study = "name: x\ncrs: 2232\nstorms: [2]\noutlet: {lat: 39.7, lon: -105.1}\noptions: {snap_distance: 50}\n"
    path.write_text(study, encoding="utf-8")
    with pytest.raises(ValueError, match="snap_distance"):
        load_study(path)


def test_swapped_coordinates_are_refused(tmp_path):
    path = tmp_path / "swapped.yaml"
    path.write_text("name: x\ncrs: 2232\nstorms: [2]\noutlet: {lat: -105.1, lon: 39.7}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside"):
        load_study(path)


def test_options_allow_only_known_values():
    with pytest.raises(ValueError, match="hydrologic_condition"):
        Options(hydrologic_condition="excellent")
    for wrong in ({"woods": 50}, {"herbaceous": 140}):
        with pytest.raises(ValueError, match="ground_cover"):
            Options(ground_cover=wrong)


def test_reading_a_usgs_peak_file():
    text = (
        "# comment\nagency_cd\tsite_no\tpeak_dt\tpeak_va\tpeak_cd\n5s\t15s\t10d\t8s\t33s\n"
        "USGS\t07120620\t1983-08-01\t770\t\nUSGS\t07120620\t1985-00-00\t\tBm\nUSGS\t07120620\t2000-00-00\t0.00\tBm\n"
    )
    peaks = usgs.parse_peaks(text)
    assert [p["cfs"] for p in peaks] == [770, 0]  # a year with no reading is dropped; a dry year is kept
