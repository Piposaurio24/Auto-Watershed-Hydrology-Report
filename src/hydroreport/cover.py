"""Land cover: what grows or is built on each cell, and which row of TR-55's curve number tables stands for it."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer
from rasterio.warp import Resampling, reproject

from hydroreport.config import Study
from hydroreport.dem import CELL, Terrain, _write, box

SERVICE = "https://www.mrlc.gov/geoserver/mrlc_download/wcs"
LAYERS = {"cover": "NLCD_2021_Land_Cover_L48", "impervious": "NLCD_2021_Impervious_L48"}
ALBERS, SOURCE_CELL = 5070, 30  # the source's projection and its cells, metres

# Curve numbers for soil groups A, B, C and D, average moisture: TR-55 (1986) tables 2-2a to 2-2d, which NEH 630
# chapter 9 (2004) repeats. None: the tables give no value for that soil.
TR55: dict[str, dict[str, tuple[int | None, int, int, int]]] = {
    "herbaceous": {"poor": (None, 80, 87, 93), "fair": (None, 71, 81, 89), "good": (None, 62, 74, 85)},
    "oak_aspen": {"poor": (None, 66, 74, 79), "fair": (None, 48, 57, 63), "good": (None, 30, 41, 48)},
    "pinyon_juniper": {"poor": (None, 75, 85, 89), "fair": (None, 58, 73, 80), "good": (None, 41, 61, 71)},
    "sagebrush": {"poor": (None, 67, 80, 85), "fair": (None, 51, 63, 70), "good": (None, 35, 47, 55)},
    "desert_shrub": {"poor": (63, 77, 85, 88), "fair": (55, 72, 81, 86), "good": (49, 68, 79, 84)},
    "woods": {"poor": (45, 66, 77, 83), "fair": (36, 60, 73, 79), "good": (30, 55, 70, 77)},
    "pasture": {"poor": (68, 79, 86, 89), "fair": (49, 69, 79, 84), "good": (39, 61, 74, 80)},
    "open_space": {"poor": (68, 79, 86, 89), "fair": (49, 69, 79, 84), "good": (39, 61, 74, 80)},
    "small_grain": {"poor": (65, 76, 84, 88), "good": (63, 75, 83, 87)},  # straight rows
    "meadow": {"any": (30, 58, 71, 78)},
    "bare_soil": {"any": (77, 86, 91, 94)},
    "water": {"any": (98, 98, 98, 98)},
}
LABELS = {
    "herbaceous": "Herbaceous",
    "oak_aspen": "Oak-aspen and mountain brush",
    "pinyon_juniper": "Pinyon-juniper",
    "sagebrush": "Sagebrush with grass",
    "desert_shrub": "Desert shrub",
    "woods": "Woods",
    "pasture": "Pasture",
    "open_space": "Open space (lawns)",
    "small_grain": "Small grain, straight rows",
    "meadow": "Meadow",
    "bare_soil": "Fallow, bare soil",
    "water": "Water",
}


@dataclass(frozen=True)
class Class:
    name: str
    row: str  # a row of TR55, or the study option that names one
    color: str


CLASSES = {
    11: Class("Open water", "water", "#466b9f"),
    21: Class("Developed, open space", "open_space", "#dec5c5"),
    22: Class("Developed, low intensity", "open_space", "#d99282"),
    23: Class("Developed, medium intensity", "open_space", "#eb0000"),
    24: Class("Developed, high intensity", "open_space", "#ab0000"),
    31: Class("Barren land", "bare_soil", "#b3ac9f"),
    41: Class("Deciduous forest", "oak_aspen", "#68ab5f"),
    42: Class("Evergreen forest", "evergreen_cover", "#1c5f2c"),
    43: Class("Mixed forest", "woods", "#b5c58f"),
    52: Class("Shrubland", "shrub_cover", "#ccb879"),
    71: Class("Grassland", "herbaceous", "#dfdfc2"),
    81: Class("Pasture and hay", "pasture", "#dcd939"),
    82: Class("Cultivated crops", "small_grain", "#ab6c28"),
    90: Class("Woody wetlands", "woods", "#b8d9eb"),
    95: Class("Emergent wetlands", "meadow", "#6c9fb8"),
}


@dataclass(frozen=True)
class Cover:
    classes: np.ndarray  # NLCD codes, on the terrain's cells
    impervious: np.ndarray  # percent
    source: dict


def tr55_row(study: Study, code: int) -> tuple[str, str]:
    """The TR-55 row for an NLCD class in this study, and the condition to read it at.

    Lawns are always in good condition, as TR-55's own urban rows assume. The pavement among them is counted apart,
    from the impervious layer, so those urban rows, which already include theirs, must not be used. Where the study
    gives a measured ground cover, that stands in place of the condition.
    """
    row = CLASSES[code].row
    row = getattr(study.options, row, row)
    if "any" in TR55[row]:
        return row, "any"
    if row == "open_space":
        return row, "good"
    if row in study.options.ground_cover:
        return row, f"{study.options.ground_cover[row]:g}% cover"
    condition = study.options.hydrologic_condition
    return row, condition if condition in TR55[row] else "good"


def _fetch(layer: str, bounds: tuple[float, float, float, float]) -> tuple[np.ndarray, rasterio.Affine]:
    west, south, east, north = bounds
    query = [
        ("service", "WCS"),
        ("version", "2.0.1"),
        ("request", "GetCoverage"),
        ("coverageId", f"mrlc_download__{layer}"),
        ("subset", f"X({west},{east})"),
        ("subset", f"Y({south},{north})"),
        ("format", "image/geotiff"),
    ]
    reply = requests.get(SERVICE, params=query, timeout=90)
    reply.raise_for_status()
    if reply.content[:2] not in (b"II", b"MM"):  # not a TIFF: the service reports errors as a page, with code 200
        raise RuntimeError(f"the land cover service did not return {layer}: {reply.text[:300]}")
    with rasterio.open(io.BytesIO(reply.content)) as source:
        return source.read(1), source.transform


def prepare(study: Study, terrain: Terrain) -> Cover:
    """NLCD 2021 cover and pavement over the study's box, on the same cells as its terrain. Kept beside it."""
    folder = terrain.ground.parent
    note = folder / "nlcd2021.json"
    paths = {name: folder / f"nlcd2021_{name}.tif" for name in LAYERS}
    with rasterio.open(terrain.ground) as like:
        shape, transform, crs = like.shape, like.transform, like.crs
    if not (note.exists() and all(path.exists() for path in paths.values())):
        west, south, east, north = Transformer.from_crs(study.crs, ALBERS, always_xy=True).transform_bounds(
            *box(study), densify_pts=21
        )
        bounds = (west - 3 * SOURCE_CELL, south - 3 * SOURCE_CELL, east + 3 * SOURCE_CELL, north + 3 * SOURCE_CELL)
        for name, layer in LAYERS.items():
            data, where = _fetch(layer, bounds)
            out = np.full(shape, 255, dtype="uint8")
            # the nearest cell, for both: classes can't be averaged, and pavement must stay with its class
            reproject(
                data,
                out,
                src_transform=where,
                src_crs=ALBERS,
                dst_transform=transform,
                dst_crs=crs,
                dst_nodata=255,
                resampling=Resampling.nearest,
            )
            _write(paths[name], out, crs=crs, transform=transform, nodata=255)
        source = {"dataset": "NLCD 2021", "layers": list(LAYERS.values()), "retrieved": date.today().isoformat()}
        note.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    layers = {}
    for name, path in paths.items():
        with rasterio.open(path) as source:
            layers[name] = source.read(1)
    return Cover(layers["cover"], layers["impervious"], json.loads(note.read_text(encoding="utf-8")))


def table(study: Study, cover: Cover, inside: np.ndarray) -> pd.DataFrame:
    """Area, share, pavement and TR-55 row of each class inside a mask, largest first."""
    codes, pavement = cover.classes[inside], cover.impervious[inside]
    unknown = set(np.unique(codes)) - set(CLASSES)
    if unknown or (pavement > 100).any():
        raise RuntimeError(f"the land cover has cells with no data or an unknown class: {sorted(map(int, unknown))}")
    rows = []
    for code in np.unique(codes):
        here = codes == code
        row, condition = tr55_row(study, int(code))
        rows.append(
            {
                "nlcd": int(code),
                "name": CLASSES[code].name,
                "acres": here.sum() * CELL**2 / 43560,
                "share_pct": 100 * here.mean(),
                "impervious_pct": float(pavement[here].mean()),
                "tr55_row": row,
                "condition": condition,
            }
        )
    return pd.DataFrame(rows).sort_values("share_pct", ascending=False, ignore_index=True)
