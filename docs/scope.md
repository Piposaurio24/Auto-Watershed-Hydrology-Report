# Scope of version 1

One outlet point in, one report out, for a small basin treated as a single unit.

| In | Out |
|---|---|
| Rural or mixed basins under 20 sq mi | Larger basins, or ones split into sub-basins |
| One outlet, no routing | Reservoirs, detention ponds, channel routing |
| Rain floods, 2- to 100-year, 24-hour | Snowmelt, probable maximum floods, burned land |
| Colorado, where it is tested | Other states: may run, but unchecked |

The report is an academic exercise, not for design.

## Test basins

Chosen from the 381 Colorado stream gauges with 0.5 to 20 sq mi: long records, no code for regulated flow, one of each kind of land.

| | Big Arroyo near Thatcher | Rock Creek above Fort Carson | Lena Gulch at Lakewood |
|---|---|---|---|
| USGS gauge | 07120620 | 07105945 | 06719560 |
| Why | Plains rangeland | Forested foothills | Foothills above, suburbs below |
| Area, USGS (sq mi) | 15.4 | 6.77 | 9.06 |
| Area, StreamStats (sq mi) | 15.49 | 6.79 | 8.80 |
| Yearly peaks | 37 (1983–2019) | 43 (1979–2025) | 45 (1973–2025) |
| Largest peak (cfs) | 1,780 | 805 | 868 |

`python scripts/test_basins.py` saves the outlines, peaks, rainfall and regression estimates in `data/test_basins/`.

Things to know about them:

- **Big Arroyo changed.** Its median yearly peak was about 317 cfs through 1999 and 1.3 cfs since. One frequency curve through both halves hides that.
- **Rock Creek's** two largest floods, 805 and 770 cfs, are about 25 times its median of 32 cfs. The curve number method knows nothing of such a mix of storms.
- **Lena Gulch** has storm drains that ignore the terrain, so its true boundary may differ from any map. The USGS marks its peaks since 2006 as affected by urban or other land use change. It also contains an open-pit quarry, near 39.7075, -105.2128, that collects the water of about 227 acres (4% of the basin) and probably keeps it.

Considered and not chosen: Kettle Creek (part of its forest burned in 2013), Coal Creek near Plainview (record ends in 1982), Cottonwood Creek (fast-growing suburbs), Goose Creek near Hoyt (only 19 peaks), Weaver Creek (21 peaks, ends in 2003).

## What the report must contain

**Tables**

1. Study summary: outlet, area, composite CN, Tc, 100-year peak
2. Morphometrics: area, perimeter, relief, compactness, flow path length, 10–85% slope, average basin slope
3. Land cover: area and share by class
4. Soils: area and share by hydrologic group, with any gaps filled
5. Curve number: area and CN by cover and soil group, and the composite
6. Rainfall: 24-hour depth by return period
7. Time of concentration: length, slope and time of each segment, with Kirpich beside it
8. Results: peak flow, time to peak and volume by return period
9. Comparison: StreamStats regression, and gauge frequency where there is a gauge

**Figures**

1. Location map
2. Watershed map: terrain, boundary, streams, longest flow path
3. Hypsometric curve
4. Land cover map
5. Soil group map
6. Curve number map
7. Design storm
8. Hydrographs, all return periods

**Text**: method, assumptions, limits, data sources with dates, references.
