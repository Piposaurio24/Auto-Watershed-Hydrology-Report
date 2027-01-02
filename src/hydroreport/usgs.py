"""What the USGS already knows about a basin: StreamStats' outline and peak-flow equations, and a gauge's records."""

from __future__ import annotations

import csv

import pandas as pd
import requests
from pyproj import Geod
from shapely.geometry import MultiPolygon, Polygon, shape

STREAMSTATS = "https://streamstats.usgs.gov/"  # asks for at most four requests at once
PEAKS = "https://nwis.waterdata.usgs.gov/nwis/peak"
FLOWS = "https://waterservices.usgs.gov/nwis/iv/"
SQM_PER_SQMI = 2_589_988.11
GEOD = Geod(ellps="GRS80")
# StreamStats names a flood by its yearly chance; the return period in years is one over it
RETURN_PERIODS = {
    "PK50AEP": 2, "PK20AEP": 5, "PK10AEP": 10, "PK4AEP": 25, "PK2AEP": 50, "PK1AEP": 100,
    "PK0_5AEP": 200, "PK0_2AEP": 500,
}  # fmt: skip


def area_sqmi(polygon: Polygon | MultiPolygon) -> float:
    return abs(GEOD.geometry_area_perimeter(polygon)[0]) / SQM_PER_SQMI


def delineate(lat: float, lon: float, state: str = "CO") -> Polygon | MultiPolygon:
    """StreamStats' basin above a point. The point must sit on one of its stream cells: it does not snap."""
    url = f"{STREAMSTATS}ss-delineate/v1/delineate/sshydro/{state}"
    reply = requests.get(url, params={"lat": lat, "lon": lon}, timeout=60)
    reply.raise_for_status()
    for group in reply.json()["bcrequest"]["wsresp"]["featurecollection"]:
        for layer in group:
            if layer["name"] != "globalwatershed":
                continue
            for feature in layer["feature"]["features"]:
                if feature["properties"].get("GlobalWshd") == 1:
                    return shape(feature["geometry"])
    raise ValueError(f"StreamStats returned no basin for ({lat}, {lon})")


def regression_peaks(basin: Polygon | MultiPolygon, inputs: dict[str, float], state: str = "CO") -> list[dict]:
    """Peak flows from the state's regression equations: one row per region the basin touches and return period."""
    base = f"{STREAMSTATS}nssservices/"
    regions = requests.post(f"{base}regressionregions/bylocation", json=basin.__geo_interface__, timeout=60)
    regions.raise_for_status()
    share = {r["code"]: r["percentWeight"] for r in regions.json()}
    query = {"regions": state, "statisticgroups": 2, "regressionregions": ",".join(share)}
    scenarios = requests.get(f"{base}scenarios", params=query, timeout=60)
    scenarios.raise_for_status()
    body = scenarios.json()
    outside: dict[str, list[str]] = {}
    for scenario in body:
        for region in scenario["regressionRegions"]:
            for p in region["parameters"]:
                p["value"] = inputs[p["code"]]
                if not p["limits"]["min"] <= p["value"] <= p["limits"]["max"]:
                    outside.setdefault(region["code"], []).append(p["code"])
    answer = requests.post(f"{base}scenarios/estimate", params={"regions": state}, json=body, timeout=60)
    answer.raise_for_status()
    return [
        {
            "region": region["name"],
            "region_pct": round(share[region["code"]], 1),
            "years": RETURN_PERIODS[result["code"]],
            "cfs": float(f"{result['value']:.3g}"),
            "standard_error_pct": result["errors"][0]["value"],
            "outside_limits": " ".join(outside.get(region["code"], [])),
        }
        for scenario in answer.json()
        for region in scenario["regressionRegions"]
        for result in region["results"]
        if result["code"] in RETURN_PERIODS
    ]


def parse_peaks(text: str) -> list[dict]:
    """The largest flow of each water year from a tab-separated USGS peak file; years without a flow are left out."""
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    if len(lines) < 3 or not lines[0].startswith("agency_cd"):
        raise ValueError("the USGS returned no peak flows")
    rows = list(csv.DictReader([lines[0], *lines[2:]], delimiter="\t"))  # the second line gives column widths
    return [
        {"site": r["site_no"], "date": r["peak_dt"], "cfs": float(r["peak_va"]), "codes": r["peak_cd"] or ""}
        for r in rows
        if r["peak_va"]
    ]


def annual_peaks(site: str) -> list[dict]:
    reply = requests.get(PEAKS, params={"site_no": site, "agency_cd": "USGS", "format": "rdb"}, timeout=60)
    reply.raise_for_status()
    return parse_peaks(reply.text)


def parse_flows(text: str) -> pd.Series:
    """Flow (cfs) by local time from a tab-separated USGS file of readings; the gauge's gaps and codes are left out."""
    rows = [line.split("\t") for line in text.splitlines() if line.startswith("USGS\t")]
    flow = pd.Series([r[4] for r in rows], index=pd.to_datetime([r[2] for r in rows]), dtype=object)
    flow = pd.to_numeric(flow, errors="coerce").dropna()
    return flow[~flow.index.duplicated()]


def flow_readings(site: str, start: str, end: str) -> str:
    """Every flow reading at a gauge between two dates, as the USGS sends it. Slow: a season can take two minutes."""
    query = {"format": "rdb", "sites": site, "parameterCd": "00060", "startDT": start, "endDT": end}
    reply = requests.get(FLOWS, params=query, timeout=180)
    if reply.status_code == 404:  # how the service says it holds nothing for those dates
        return ""
    reply.raise_for_status()
    return reply.text
