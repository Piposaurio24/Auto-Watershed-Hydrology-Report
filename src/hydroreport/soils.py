"""Soils: how fast the ground takes in water, from the USDA's detailed soil survey (SSURGO).

The survey maps "units", and most units are a mixture: so many percent of one soil, so many of another. Each soil has
a hydrologic group, A (takes water in fast) to D (slow). This keeps the share of each group in a unit, because naming
the unit after its largest group can hide a good part of the land.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.features import rasterize
from shapely import from_wkt
from shapely.geometry import box

from hydroreport.config import Study
from hydroreport.delineate import Watershed
from hydroreport.dem import CELL, Terrain, _write

SERVICE = "https://sdmdataaccess.sc.egov.usda.gov/Tabular/post.rest"
GROUPS = ["A", "B", "C", "D"]
NONE = 65535  # no unit on the cell
MARGIN = 20 * CELL  # feet of soil map kept around the basin, so gaps at its edge have neighbours


@dataclass(frozen=True)
class Soils:
    units: np.ndarray  # row of `table` under each cell, or NONE
    table: pd.DataFrame  # one row per map unit: mukey, name, share of each group (0 to 1), dominant group
    filled: np.ndarray  # True where the survey gives no group and the nearest unit's is used instead
    source: dict


def query(sql: str) -> pd.DataFrame:
    """Ask the USDA's Soil Data Access service. Everything comes back as text."""
    reply = requests.post(SERVICE, json={"query": sql, "format": "JSON+COLUMNNAME"}, timeout=90)
    if not reply.ok:
        raise RuntimeError(f"the USDA soil service refused a request ({reply.status_code}): {reply.text[:300]}")
    rows = reply.json().get("Table")
    if not rows:
        raise RuntimeError("the USDA soil service has nothing for this place")
    return pd.DataFrame(rows[1:], columns=rows[0])


def group_shares(components: pd.DataFrame) -> pd.DataFrame:
    """Share of groups A to D in each map unit, from its soils and their percentages.

    Double groups such as B/D, drained and undrained, count as D: nothing says the land is drained. Soils with no
    group, such as "Urban land", are left out and the others scaled up. Units with no group at all get NaN.
    """
    group = components.hydgrp.str.split("/").str[-1]
    parts = components.assign(group=group, pct=components.comppct_r.astype(float)).dropna(subset=["group"])
    shares = parts.pivot_table(index="mukey", columns="group", values="pct", aggfunc="sum", fill_value=0)
    shares = shares.reindex(columns=GROUPS, fill_value=0).astype(float)
    shares = shares.div(shares.sum(axis=1), axis=0)
    dominant = shares.iloc[:, ::-1].idxmax(axis=1)  # of two equal groups, the slower
    return shares.assign(dominant=dominant).reindex(components.mukey.unique())


def fill(units: np.ndarray, missing: np.ndarray) -> np.ndarray:
    """Give each missing cell the unit of its nearest neighbour, one ring of cells at a time."""
    units, missing = units.copy(), missing.copy()
    if missing.all():
        raise RuntimeError("no soil here has a hydrologic group")
    while missing.any():
        before = missing.copy()
        for down, right in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            near, unknown = np.roll(units, (down, right), (0, 1)), np.roll(before, (down, right), (0, 1))
            if down:  # what rolls in from the far side is no neighbour
                unknown[0 if down > 0 else -1] = True
            else:
                unknown[:, 0 if right > 0 else -1] = True
            take = missing & ~unknown
            units[take] = near[take]
            missing &= ~take
    return units


def _download(study: Study, area: tuple[float, float, float, float]) -> tuple[gpd.GeoDataFrame, pd.DataFrame, dict]:
    """The survey's polygons inside a rectangle (feet), the make-up of their units, and the surveys' dates."""
    corners = gpd.GeoSeries([box(*area).segmentize(5000)], crs=study.crs).to_crs(4326).iloc[0]
    where = f"geometry::STGeomFromText('{corners.wkt}', 4326)"
    shapes = query(
        f"SELECT mukey, mupolygongeo.STIntersection({where}).STAsText() AS wkt FROM mupolygon "
        f"WHERE mupolygongeo.STIntersects({where}) = 1"
    )
    keys = ",".join(f"'{key}'" for key in shapes.mukey.unique())
    components = query(
        "SELECT m.mukey, m.muname, l.areasymbol, c.compname, c.comppct_r, c.hydgrp FROM mapunit m "
        "JOIN legend l ON l.lkey = m.lkey LEFT JOIN component c ON c.mukey = m.mukey "
        f"WHERE m.mukey IN ({keys}) ORDER BY m.mukey, c.comppct_r DESC"
    )
    surveys = ",".join(f"'{s}'" for s in components.areasymbol.unique())
    dates = query(f"SELECT areasymbol, saverest FROM sacatalog WHERE areasymbol IN ({surveys})")
    polygons = gpd.GeoDataFrame(shapes[["mukey"]], geometry=from_wkt(shapes.wkt), crs=4326).to_crs(study.crs)
    return polygons, components, dict(zip(dates.areasymbol, dates.saverest, strict=True))


def prepare(study: Study, terrain: Terrain, watershed: Watershed) -> Soils:
    """The soils of a watershed, on the terrain's cells. Kept beside the terrain."""
    with rasterio.open(terrain.ground) as like:
        shape, transform, crs, edges = like.shape, like.transform, like.crs, like.bounds
    west, south, east, north = watershed.outline.bounds
    area = (
        max(west - MARGIN, edges.left),
        max(south - MARGIN, edges.bottom),
        min(east + MARGIN, edges.right),
        min(north + MARGIN, edges.top),
    )
    path, note = (terrain.ground.parent / name for name in ("ssurgo.tif", "ssurgo.json"))
    saved = json.loads(note.read_text(encoding="utf-8")) if note.exists() and path.exists() else {}
    if saved.get("area") != list(area):
        polygons, components, dates = _download(study, area)
        names = components.drop_duplicates("mukey").set_index("mukey").muname
        table = group_shares(components).rename_axis("mukey")
        table.insert(0, "name", names)
        table = table.reset_index()
        number = dict(zip(table.mukey, table.index, strict=True))
        pairs = zip(polygons.geometry, polygons.mukey.map(number), strict=True)
        units = rasterize(pairs, shape, fill=NONE, transform=transform, dtype="uint16")
        _write(path, units, crs=crs, transform=transform, nodata=NONE)
        source = {"dataset": "SSURGO", "surveys": dates, "retrieved": date.today().isoformat()}
        saved = {"area": list(area), "source": source, "table": json.loads(table.to_json(orient="records"))}
        note.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")
    table = pd.DataFrame(saved["table"])
    with rasterio.open(path) as source:
        units = source.read(1)
    top, left = rasterio.transform.rowcol(transform, area[0], area[3] - 1)
    bottom, right = rasterio.transform.rowcol(transform, area[2] - 1, area[1] + 1)
    part = (slice(max(top, 0), bottom + 1), slice(max(left, 0), right + 1))
    known = np.append(table.dominant.notna().to_numpy(), np.zeros(NONE + 1 - len(table), dtype=bool))
    filled = np.zeros(shape, dtype=bool)
    filled[part] = ~known[units[part]]
    units[part] = fill(units[part], filled[part])
    return Soils(units, table, filled, saved["source"])


def shares(soils: Soils, inside: np.ndarray) -> pd.DataFrame:
    """Percent of a mask in each group: counting every soil in a unit, and by the unit's dominant group alone."""
    counts = np.bincount(soils.units[inside], minlength=len(soils.table))[: len(soils.table)]
    weight = 100 * counts / inside.sum()
    return pd.DataFrame(
        {
            "all_soils_pct": [float((soils.table[g].fillna(0) * weight).sum()) for g in GROUPS],
            "dominant_pct": [float(weight[soils.table.dominant == g].sum()) for g in GROUPS],
        },
        index=GROUPS,
    )
