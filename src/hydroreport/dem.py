"""Terrain: download the USGS elevation around an outlet, project it in feet and make it drain.

Each study gets three rasters in data/cache/<study>/<key>/, where the key changes with the settings that shape them:

    raw.tif       elevation as the USGS serves it: metres, in degrees of longitude and latitude
    ground.tif    the same ground in the study's projection, feet across and feet up
    drained.tif   ground.tif with its false pits breached or filled, so that water can leave every cell
    source.json   which USGS files were read, and when
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
import requests
import whitebox_workflows
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.features import geometry_mask, shapes
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from hydroreport.config import Study

CACHE = Path(__file__).resolve().parents[2] / "data" / "cache"
TILES = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/{name}/USGS_13_{name}.tif"
PER_DEGREE = 10800  # the source's cells per degree: 1/3 arc-second each
FEET_PER_METRE = 3937 / 1200  # US survey feet, as in the State Plane systems
CELL = 30.0  # feet; the source's cells are about 27 by 34 ft in Colorado
NODATA = -9999.0
MAX_BREACH = 100  # cells: the longest channel cut through a barrier, 3,000 ft. Deeper in, the pit is filled
VERSION = 1  # raise it when this file changes what it writes, so old cached rasters are not used


@dataclass(frozen=True)
class Terrain:
    raw: Path
    ground: Path
    drained: Path
    source: dict


def tile_names(west: float, south: float, east: float, north: float) -> list[str]:
    """The one-degree USGS files that cover a box. Each is named for its north-west corner."""
    rows = range(math.floor(south) + 1, math.ceil(north) + 1)
    cols = range(math.floor(west), math.ceil(east))
    return [f"n{lat:02d}w{-lon:03d}" for lat in rows for lon in cols]


def box(study: Study) -> tuple[float, float, float, float]:
    """The study's square in its own projection (feet), on whole cells, centred on the outlet."""
    x, y = Transformer.from_crs(4326, study.crs, always_xy=True).transform(study.lon, study.lat)
    half = math.ceil(study.options.box_km * 1000 * FEET_PER_METRE / CELL) * CELL
    x, y = round(x / CELL) * CELL, round(y / CELL) * CELL
    return x - half, y - half, x + half, y + half


def _write(path: Path, data: np.ndarray, **profile) -> None:
    """Write a raster under a temporary name first, so a stopped run never leaves a half-written file behind.

    No compression predictor: WhiteboxTools 2.0.6 reads files that use one as garbage, without an error.
    """
    part = path.with_name(path.stem + ".part.tif")
    shape = {"height": data.shape[0], "width": data.shape[1], "count": 1, "dtype": data.dtype}
    with rasterio.open(part, "w", driver="GTiff", compress="deflate", tiled=True, **shape, **profile) as out:
        out.write(data, 1)
    os.replace(part, path)


def download(study: Study, path: Path) -> list[dict]:
    """Read only the study's part of each USGS file. Returns what was read."""
    to_degrees = Transformer.from_crs(study.crs, 4269, always_xy=True)
    west, south, east, north = to_degrees.transform_bounds(*box(study), densify_pts=21)
    # whole cells of the source's own grid, and 10 to spare for the resampling at the edges
    bounds = (
        (math.floor(west * PER_DEGREE) - 10) / PER_DEGREE,
        (math.floor(south * PER_DEGREE) - 10) / PER_DEGREE,
        (math.ceil(east * PER_DEGREE) + 10) / PER_DEGREE,
        (math.ceil(north * PER_DEGREE) + 10) / PER_DEGREE,
    )
    names = tile_names(*bounds)
    options = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_TIMEOUT": "60", "GDAL_HTTP_MAX_RETRY": "3"}
    with rasterio.Env(**options):
        tiles = []
        try:
            for name in names:
                url = TILES.format(name=name)
                tiles.append(rasterio.open(f"/vsicurl/{url}" if url.startswith("http") else url))
            data, transform = merge(tiles, bounds=bounds)
            missing, crs = tiles[0].nodata, tiles[0].crs
        except rasterio.errors.RasterioIOError as error:
            raise RuntimeError(f"could not read the USGS elevation files {', '.join(names)}: {error}") from error
        finally:
            for tile in tiles:
                tile.close()
    gaps = (data[0] == missing) | ~np.isfinite(data[0])
    if gaps.any():
        raise RuntimeError(f"the USGS has no elevation for {gaps.mean():.1%} of the box around {study.name}")
    _write(path, data[0], crs=crs, transform=transform, nodata=missing)
    return [{"tile": name, "updated": _last_modified(TILES.format(name=name))} for name in names]


def _last_modified(url: str) -> str | None:
    if not url.startswith("http"):
        return None
    reply = requests.head(url, timeout=30)
    return reply.headers.get("Last-Modified") if reply.ok else None


def project(study: Study, raw: Path, path: Path) -> None:
    """Resample to square cells in the study's projection, and turn the heights from metres into feet too."""
    west, south, east, north = box(study)
    transform = from_origin(west, north, CELL, CELL)
    shape = (round((north - south) / CELL), round((east - west) / CELL))
    ground = np.full(shape, np.nan, dtype="float32")
    crs = CRS.from_epsg(study.crs)
    with rasterio.open(raw) as source:
        reproject(
            source.read(1),
            ground,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=transform,
            dst_crs=crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    if np.isnan(ground).any():
        raise RuntimeError("the projected terrain has empty cells: the downloaded box was too small")
    _write(path, ground * FEET_PER_METRE, crs=crs, transform=transform, nodata=NODATA)


def drain(ground: Path, path: Path) -> None:
    """Cut through barriers such as road embankments, and fill only the pits with no way out within MAX_BREACH."""
    wbe = whitebox_workflows.WbEnvironment()
    wbe.verbose = False
    dem = wbe.read_raster(str(ground))
    with rasterio.open(ground) as source:
        before, crs, transform = source.read(1), source.crs, source.transform
    if not np.array_equal(np.squeeze(dem.to_numpy()), before):
        raise RuntimeError(f"WhiteboxTools did not read {ground.name} as it was written")
    whole = wbe.hydrology.breach_depressions_least_cost(dem=dem, max_dist=MAX_BREACH, fill_deps=True)
    after = np.squeeze(whole.to_numpy())
    if not (np.isfinite(after).all() and after.min() > before.min() - 100 and after.max() < before.max() + 100):
        raise RuntimeError("removing the false pits gave impossible elevations")
    # kept in double precision: the slopes it lays across flats are too slight for single
    _write(path, after.astype("float64"), crs=crs, transform=transform, nodata=NODATA)


def pits(heights: np.ndarray) -> np.ndarray:
    """True for each cell, edges left out, that has no lower neighbour: water there has nowhere to go."""
    lowest = np.full(heights.shape, np.inf, dtype=heights.dtype)
    inner = (slice(1, -1), slice(1, -1))
    for down in (-1, 0, 1):
        for right in (-1, 0, 1):
            if down or right:
                near = heights[1 + down : heights.shape[0] - 1 + down, 1 + right : heights.shape[1] - 1 + right]
                lowest[inner] = np.minimum(lowest[inner], near)
    stuck = np.zeros(heights.shape, dtype=bool)
    stuck[inner] = heights[inner] <= lowest[inner]
    return stuck


def large_edits(terrain: Terrain, feet: float = 20.0) -> list[dict]:
    """Places where making the ground drain changed it by more than this, largest first.

    A few feet is a culvert or noise. Far more is often a real hollow, such as a quarry or a dry lake, whose water never
    reaches the outlet: someone has to look at it and decide.
    """
    with rasterio.open(terrain.ground) as source:
        ground, transform, crs = source.read(1).astype("float64"), source.transform, source.crs
    with rasterio.open(terrain.drained) as source:
        change = source.read(1) - ground
    marked = np.abs(change) > feet
    to_degrees = Transformer.from_crs(crs, 4326, always_xy=True)
    found = []
    for outline, _ in shapes(marked.astype("uint8"), mask=marked, connectivity=8, transform=transform):
        here = np.where(geometry_mask([outline], marked.shape, transform, invert=True), change, 0)
        row, col = np.unravel_index(np.argmax(np.abs(here)), here.shape)
        lon, lat = to_degrees.transform(*rasterio.transform.xy(transform, row, col))
        found.append({"lat": round(lat, 5), "lon": round(lon, 5), "feet": round(float(here[row, col]), 1)})
    return sorted(found, key=lambda place: -abs(place["feet"]))


def prepare(study: Study, cache: Path = CACHE) -> Terrain:
    """The study's terrain, ready for tracing water. Work already done with the same settings is reused."""
    settings = [study.lat, study.lon, study.crs, study.options.box_km, CELL, MAX_BREACH, VERSION]
    key = hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:10]
    folder = cache / study.slug / key
    folder.mkdir(parents=True, exist_ok=True)
    raw, ground, drained, note = (folder / n for n in ("raw.tif", "ground.tif", "drained.tif", "source.json"))
    if not (raw.exists() and note.exists()):
        tiles = download(study, raw)
        source = {"dataset": "USGS 3DEP 1/3 arc-second", "retrieved": date.today().isoformat(), "tiles": tiles}
        note.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    if not ground.exists():
        project(study, raw, ground)
    if not drained.exists():
        drain(ground, drained)
    return Terrain(raw, ground, drained, json.loads(note.read_text(encoding="utf-8")))
