# Auto Watershed Hydrology Report

[![tests](https://github.com/Piposaurio24/Auto-Watershed-Hydrology-Report/actions/workflows/tests.yml/badge.svg)](https://github.com/Piposaurio24/Auto-Watershed-Hydrology-Report/actions/workflows/tests.yml)

**Pick a point on a stream and get a hydrology study back:** the watershed above it, its shape and slope, a curve number from its land cover and soils, and the flood it would send down in the 2- to 100-year storms.

> **Status: early.** The program traces and measures the three test watersheds and works out the floods of their 2- to 100-year storms. Checking those floods and writing the report are still to come. This is an academic tool, not for design.

![The three test basins, drawn to the same scale, and each one's yearly peak flows](docs/figures/test_basins.png)

## Test basins

Three Colorado basins with USGS stream gauges, one of each kind of land: rangeland, forest and suburb. The program's areas and peak flows are checked against theirs. [docs/scope.md](docs/scope.md) says why these were chosen.

| Area (sq mi) | Traced | StreamStats | Difference |
|---|---|---|---|
| Big Arroyo | 15.73 | 15.49 | +1.6% |
| Rock Creek | 6.78 | 6.79 | −0.2% |
| Lena Gulch | 8.24 | 8.80 | −6.3% |

Lena Gulch misses the 5% target. The difference lies mostly in its suburbs, where streets and storm drains can carry water across the divides that terrain shows.

![The traced watersheds over StreamStats' outlines, with streams and longest flow paths](docs/figures/watersheds.png)

| | Land | Curve number |
|---|---|---|
| Big Arroyo | Rangeland, 75% of it covered by plants or litter | 76.0 |
| Rock Creek | Pine and fir forest on rocky ground | 70.8 |
| Lena Gulch | Suburb, 27% paved, below foothills | 82.3 |

![Curve number maps of the three test basins](docs/figures/curve_numbers.png)

| 100-year flood (cfs) | Program | USGS estimate from the gauge |
|---|---|---|
| Big Arroyo | 5,590 | 2,560 |
| Rock Creek | 2,750 | 1,430 |
| Lena Gulch | 3,920 | not yet computed |

The program's floods come out about twice the gauges', and smaller floods are further off. Nothing has been adjusted to hide that; finding out why is the next step. How wet the ground is before the storm moves the result most, along with the rain itself.

![The design floods of the three test basins](docs/figures/floods.png)

## Set it up

Python 3.13 or newer:

```bash
git clone https://github.com/Piposaurio24/Auto-Watershed-Hydrology-Report.git
cd Auto-Watershed-Hydrology-Report
python -m venv .venv              # Windows, if python is not found: py -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .

pytest
python scripts/test_basins.py     # fetch the reference data again, under a minute
python scripts/terrain.py         # download and check the terrain, about a minute
python scripts/watersheds.py      # trace the watersheds, under a minute
python scripts/morphometrics.py   # measure their shape and slope, under a minute
python scripts/landcover.py       # map their land cover, under a minute
python scripts/soils.py           # map their soils, under a minute
python scripts/curve_numbers.py   # work out their curve numbers, under a minute
python scripts/storms.py          # build their design storms, under a minute
python scripts/travel_time.py     # work out their travel times, under a minute
python scripts/flood_timing.py    # time real floods as a check, about 10 minutes the first time
python scripts/floods.py          # work out their design floods, under a minute
python docs/build_guide.py        # rebuild the project guide
```

## What is where

| Path | Contents |
|---|---|
| `src/hydroreport/` | The program. So far: settings, terrain, watersheds, shape and slope, land cover, soils, curve numbers, rainfall, time of concentration, runoff and hydrographs, USGS data |
| `studies/` | One settings file per study |
| `scripts/test_basins.py` | Downloads the reference data |
| `scripts/terrain.py` | Downloads the test basins' terrain, checks it and draws it |
| `scripts/watersheds.py` | Traces the test basins and compares them with StreamStats |
| `scripts/morphometrics.py` | Measures the test basins' shape, slope and elevations |
| `scripts/landcover.py` | Maps the test basins' land cover and matches it to TR-55's tables |
| `scripts/soils.py` | Maps the test basins' hydrologic soil groups |
| `scripts/curve_numbers.py` | Combines cover and soil into the test basins' curve numbers |
| `scripts/storms.py` | Builds the test basins' design storms |
| `scripts/travel_time.py` | Works out the test basins' times of concentration |
| `scripts/flood_timing.py` | Measures how fast real floods passed two of the gauges |
| `scripts/floods.py` | Works out the test basins' design floods, and what moves them most |
| `data/test_basins/` | Reference data for the test basins, and the results so far |
| `docs/` | The [project guide (PDF)](docs/Auto_Watershed_Hydrology_Report_project_guide.pdf), the [method notes](docs/method.md) and the [scope](docs/scope.md) |
| `tests/` | pytest; run on every push with ruff |

## Sources

Basin outlines and regression equations: USGS StreamStats. Peak flows: USGS National Water Information System. Flow readings: the same. Flood frequency at the gauges: USGS [SIR 2016-5099](https://pubs.usgs.gov/sir/2016/5099/sir20165099.pdf). Published elevations and slopes: the same report and USGS [SIR 2009-5136](https://pubs.usgs.gov/sir/2009/5136/pdf/SIR09-5136.pdf). Terrain: USGS 3D Elevation Program, 1/3 arc-second. Land cover: NLCD 2021 (MRLC). Vegetation types and ground cover: LANDFIRE 2023 and the Rangeland Analysis Platform. Rainfall: NOAA Atlas 14. Soils: USDA NRCS SSURGO and STATSGO. Methods: NRCS TR-55 and National Engineering Handbook, Part 630. Channel size: Bieger and others (2015). Roughness of mountain streams: Jarrett (USGS [WRIR 85-4004](https://pubs.usgs.gov/wri/1985/4004/report.pdf)).

## License

MIT, for the code. See [LICENSE](LICENSE). The data belongs to its publishers.
