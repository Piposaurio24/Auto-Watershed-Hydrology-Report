"""WhiteboxTools does what the terrain steps need, on a valley whose answer is known."""

import numpy as np
import rasterio
import whitebox_workflows
from rasterio.transform import from_origin

ROWS, COLS, MIDDLE = 60, 41, 20


def test_breaching_and_flow_accumulation_drain_a_valley(tmp_path):
    row, col = np.mgrid[0:ROWS, 0:COLS]
    ground = 500 - row + 2.0 * np.abs(col - MIDDLE)  # a V-shaped valley falling south
    ground[30, MIDDLE] += 5  # a dam across the stream, which leaves a pond behind it
    path = tmp_path / "dem.tif"
    grid = {"height": ROWS, "width": COLS, "count": 1, "dtype": "float32", "nodata": -9999, "crs": 26913}
    with rasterio.open(path, "w", driver="GTiff", transform=from_origin(500000, 4300000, 10, 10), **grid) as out:
        out.write(ground.astype("float32"), 1)

    wbe = whitebox_workflows.WbEnvironment()
    wbe.verbose = False
    tools = wbe.hydrology
    dem = wbe.read_raster(str(path))
    whole = tools.breach_depressions_least_cost(dem=dem, max_dist=20)
    cells = tools.d8_flow_accum(input=whole, out_type="cells").to_numpy()
    assert np.nanargmax(cells[-1]) == MIDDLE
    assert np.nanmax(cells) >= 0.95 * ROWS * COLS
