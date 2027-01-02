"""Read a study's settings from its YAML file in studies/."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

CHOICES = {
    "hydrologic_condition": ("poor", "fair", "good"),
    "shrub_cover": ("herbaceous", "oak_aspen", "pinyon_juniper", "sagebrush", "desert_shrub"),
    "evergreen_cover": ("woods", "pinyon_juniper"),
    "amc": ("I", "II", "III"),
    "rainfall_distribution": ("type_ii", "atlas14"),
    "channel_region": ("plains", "mountains"),
}
MEASURABLE = ("herbaceous", "oak_aspen", "pinyon_juniper", "sagebrush")  # the covers NEH 630 draws against density


@dataclass(frozen=True)
class Options:
    """Every setting has a default; a study file overrides only what differs."""

    box_km: float = 12.0  # how far the terrain reaches from the outlet, each way
    snap_distance_m: float = 100.0
    stream_threshold_sqmi: float = 0.1
    hydrologic_condition: str = "good"
    shrub_cover: str = "herbaceous"  # the TR-55 row for shrubland, which means something else in each place
    evergreen_cover: str = "woods"  # the TR-55 row for evergreen forest
    # measured ground cover, percent, by TR-55 row; it takes the place of the condition for that row
    ground_cover: dict[str, float] = field(default_factory=dict)
    amc: str = "II"
    ia_ratio: float = 0.2
    rainfall_distribution: str = "atlas14"
    areal_reduction: bool = True  # a storm's average over a basin is less than its depth at a point
    channel_region: str = "mountains"  # which streams the channel's size, and in the wild its roughness, come from
    channel_n: float = 0.04  # roughness of channels on the plains and in town
    peak_rate_factor: float = 484.0

    def __post_init__(self) -> None:
        for name, allowed in CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {', '.join(allowed)}, not {getattr(self, name)!r}")
        for name in ("box_km", "snap_distance_m", "stream_threshold_sqmi", "ia_ratio", "peak_rate_factor", "channel_n"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be above zero")
        for row, percent in self.ground_cover.items():
            if row not in MEASURABLE or not 0 <= percent <= 100:
                raise ValueError(
                    f"ground_cover takes 0 to 100 percent for {', '.join(MEASURABLE)}, not {row}: {percent}"
                )


@dataclass(frozen=True)
class Study:
    name: str
    slug: str
    lat: float
    lon: float
    crs: int  # EPSG code of a projected system in US survey feet
    storms: tuple[int, ...]  # return periods, years
    gauge: str | None = None  # USGS station number, for the test basins
    hollows: tuple[tuple[float, float], ...] = ()  # latitude, longitude of quarries and the like that keep their water
    options: Options = field(default_factory=Options)


def load_study(path: str | Path) -> Study:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    options = raw.get("options") or {}
    unknown = set(options) - {f.name for f in fields(Options)}
    if unknown:
        raise ValueError(f"unknown options in {Path(path).name}: {', '.join(sorted(unknown))}")
    lat, lon = float(raw["outlet"]["lat"]), float(raw["outlet"]["lon"])
    if not (24 <= lat <= 50 and -125 <= lon <= -66):
        raise ValueError(
            f"the outlet ({lat}, {lon}) is outside the contiguous United States; check its signs and order"
        )
    return Study(
        name=raw["name"],
        slug=Path(path).stem,
        lat=lat,
        lon=lon,
        crs=int(raw["crs"]),
        storms=tuple(int(t) for t in raw["storms"]),
        gauge=raw.get("gauge"),
        hollows=tuple((float(h["lat"]), float(h["lon"])) for h in raw.get("hollows") or ()),
        options=Options(**options),
    )
