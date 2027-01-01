"""Curve numbers: how much of the rain runs off each part of a watershed, and off all of it.

A curve number comes from a cell's cover and its soil (TR-55 table 2-2). Two ways lead from there to a whole watershed:
average the curve numbers and work out the runoff once, or work out the runoff of each part and average that. The
second "always gives the correct result", says NEH 630 chapter 10, and the first is what most programs do. Both are
here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hydroreport import hydro
from hydroreport.config import Study
from hydroreport.cover import CLASSES, LABELS, TR55, Cover, tr55_row
from hydroreport.dem import CELL
from hydroreport.soils import GROUPS, Soils

PAVEMENT = 98

# NEH 630 chapter 10, table 10-1: the same ground in average (II), dry (I) and wet (III) condition
# fmt: off
AVERAGE = (
    0, 5, 10, 15, 20, 25, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77,
    78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100,
)
DRY = (
    0, 2, 4, 6, 9, 12, 15, 16, 16, 17, 18, 18, 19, 20, 21, 21, 22, 23, 24, 25, 25, 26, 27, 28, 29, 30, 31, 31,
    32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 50, 51, 52, 53, 54, 55, 57, 58, 59, 60,
    62, 63, 64, 66, 67, 68, 70, 72, 73, 75, 76, 78, 80, 81, 83, 85, 87, 89, 91, 94, 97, 100,
)
WET = (
    0, 13, 22, 30, 37, 43, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70,
    70, 71, 72, 73, 74, 75, 75, 76, 77, 78, 78, 79, 80, 81, 82, 82, 83, 84, 84, 85, 86, 86, 87, 88, 88, 89, 89,
    90, 91, 91, 92, 92, 93, 93, 94, 94, 95, 95, 96, 96, 97, 97, 98, 98, 98, 99, 99, 99, 100, 100,
)
# fmt: on
# Ground cover, percent, at which NEH 630 figures 9-1 and 9-2 give the poor, fair and good rows of table 2-2d
DENSITY = {"poor": 15.0, "fair": 50.0, "good": 85.0}


@dataclass(frozen=True)
class CurveNumbers:
    table: pd.DataFrame  # one row per cover and soil group: cover, tr55_row, condition, group, cn, acres, share
    cells: np.ndarray  # average curve number of each cell, NaN outside the watershed

    @property
    def composite(self) -> float:
        return float((self.table.cn * self.table.share).sum())

    def runoff(self, rain: np.ndarray | float, ia_ratio: float = 0.2) -> np.ndarray:
        """Runoff (inches) averaged over the parts of the watershed, from rain counted from the storm's start."""
        parts = self.table.groupby("cn").share.sum()
        return sum(share * hydro.runoff(rain, cn, ia_ratio) for cn, share in parts.items())


def adjust(cn: np.ndarray | float, amc: str) -> np.ndarray:
    """A curve number for average ground, turned into the one for dry (I) or wet (III) ground."""
    if amc == "II":
        return np.asarray(cn, dtype=float)
    return np.interp(cn, AVERAGE, {"I": DRY, "III": WET}[amc])


def numbers(row: str, condition: str, density: float | None = None) -> np.ndarray:
    """Curve numbers of a TR-55 row for soil groups A to D.

    Table 2-2d has no value for group A, except under desert shrub: group B's is used, which errs toward more runoff.
    With a measured ground cover (percent) the value is read between the table's conditions instead of at one of them.
    Beyond the good row's 85 percent it stays at good.
    """
    rows = TR55[row]
    if density is None:
        found = rows[condition]
    else:
        levels = [[np.nan if n is None else n for n in rows[name]] for name in DENSITY]
        found = [np.interp(density, list(DENSITY.values()), column) for column in zip(*levels, strict=True)]
    found = np.array([np.nan if n is None else n for n in found], dtype=float)
    if np.isnan(found[0]):
        found[0] = found[1]
    return found


def combine(
    study: Study,
    cover: Cover,
    soils: Soils,
    inside: np.ndarray,
    *,
    dominant_only: bool = False,
) -> CurveNumbers:
    """Curve numbers of the land inside a mask, which should be the land that reaches the outlet.

    `dominant_only` gives each soil unit its largest group alone, for comparison. All pavement counts as
    connected to the streams, at 98.
    """
    if dominant_only:
        mix = np.array([[float(group == g) for g in GROUPS] for group in soils.table.dominant])
    else:
        mix = soils.table[GROUPS].fillna(0).to_numpy(dtype=float)
    codes, units = cover.classes[inside], soils.units[inside]
    paved = cover.impervious[inside] / 100
    cells = np.empty(codes.shape)
    rows = []
    for code in np.unique(codes):
        here = codes == code
        row, condition = tr55_row(study, int(code))
        values = adjust(numbers(row, condition, study.options.ground_cover.get(row)), study.options.amc)
        cells[here] = mix[units[here]] @ values
        area = np.bincount(units[here], weights=1 - paved[here], minlength=len(mix)) @ mix
        for group, cn, count in zip(GROUPS, values, area, strict=True):
            rows.append((CLASSES[int(code)].name, LABELS[row], condition, group, cn, count))
    pavement = float(adjust(PAVEMENT, study.options.amc))
    cells = cells * (1 - paved) + pavement * paved
    rows.append(("Pavement and roofs", "Impervious", "any", "any", pavement, paved.sum()))
    table = pd.DataFrame(rows, columns=["cover", "tr55_row", "condition", "group", "cn", "count"])
    table = table[table["count"] > 0].reset_index(drop=True)
    count = table.pop("count")
    table["acres"], table["share"] = count * CELL**2 / 43560, count / inside.sum()
    image = np.full(inside.shape, np.nan, dtype="float32")
    image[inside] = cells
    return CurveNumbers(table, image)
