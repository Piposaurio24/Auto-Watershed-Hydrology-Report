# Auto Watershed Hydrology Report

[![tests](https://github.com/Piposaurio24/Auto-Watershed-Hydrology-Report/actions/workflows/tests.yml/badge.svg)](https://github.com/Piposaurio24/Auto-Watershed-Hydrology-Report/actions/workflows/tests.yml)

**Pick a point on a stream and get a hydrology study back:** the watershed above it, its shape and slope, a curve number from its land cover and soils, and the flood it would send down in the 2- to 100-year storms.

> **Status: early.** The test basins, their reference data and their terrain are ready, and the runoff and hydrograph equations are written and tested. Nothing is delineated yet and there is no report. This is an academic tool, not for design.

![The three test basins, drawn to the same scale, and each one's yearly peak flows](docs/figures/test_basins.png)

## Test basins

Three Colorado basins with USGS stream gauges, one of each kind of land: rangeland, forest and suburb. The program's areas and peak flows will be checked against theirs. [docs/scope.md](docs/scope.md) says why these were chosen.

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
python docs/build_guide.py        # rebuild the project guide
```

## What is where

| Path | Contents |
|---|---|
| `src/hydroreport/` | The program. So far: settings, terrain, rainfall, runoff and hydrographs, USGS data |
| `studies/` | One settings file per study |
| `scripts/test_basins.py` | Downloads the reference data |
| `scripts/terrain.py` | Downloads the test basins' terrain, checks it and draws it |
| `data/test_basins/` | Outlines, yearly peaks, rainfall, USGS flood estimates and terrain checks for the test basins |
| `docs/` | The [project guide (PDF)](docs/Auto_Watershed_Hydrology_Report_project_guide.pdf), the [method notes](docs/method.md) and the [scope](docs/scope.md) |
| `tests/` | pytest; run on every push with ruff |

## Sources

Basin outlines and regression equations: USGS StreamStats. Peak flows: USGS National Water Information System. Flood frequency at the gauges: USGS [SIR 2016-5099](https://pubs.usgs.gov/sir/2016/5099/sir20165099.pdf). Terrain: USGS 3D Elevation Program, 1/3 arc-second. Rainfall: NOAA Atlas 14. Soils: USDA NRCS. Methods: NRCS TR-55 and National Engineering Handbook, Part 630.

## License

MIT, for the code. See [LICENSE](LICENSE). The data belongs to its publishers.
