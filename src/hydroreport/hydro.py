"""Runoff by the NRCS curve number and hydrographs by the SCS dimensionless unit hydrograph.

Units: inches, hours, square miles, cubic feet per second (cfs).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, lgamma, log
from typing import TYPE_CHECKING

import numpy as np

from hydroreport import rain as storms
from hydroreport.config import Study

if TYPE_CHECKING:
    from hydroreport.cn import CurveNumbers

CFS_HOURS_PER_SQMI_INCH = 5280**2 / 12 / 3600  # one inch over a square mile, about 645.33
CFS_HOURS_PER_ACRE_FOOT = 43560 / 3600
# One minute, in hours. The handbook's longest good step, 0.133 Tc, lowers the test basins' peaks by 4 to 5 percent.
STEP = 1 / 60

# NEH 630 chapter 16, table 16-1: time / time to peak, flow / peak flow
UNIT_HYDROGRAPH = np.array(
    [
        (0, 0), (0.1, 0.03), (0.2, 0.1), (0.3, 0.19), (0.4, 0.31), (0.5, 0.47), (0.6, 0.66), (0.7, 0.82), (0.8, 0.93),
        (0.9, 0.99), (1, 1), (1.1, 0.99), (1.2, 0.93), (1.3, 0.86), (1.4, 0.78), (1.5, 0.68), (1.6, 0.56),
        (1.7, 0.46), (1.8, 0.39), (1.9, 0.33), (2, 0.28), (2.2, 0.207), (2.4, 0.147), (2.6, 0.107), (2.8, 0.077),
        (3, 0.055), (3.2, 0.04), (3.4, 0.029), (3.6, 0.021), (3.8, 0.015), (4, 0.011), (4.5, 0.005), (5, 0),
    ]
)  # fmt: skip


def runoff(rain: np.ndarray | float, cn: float, ia_ratio: float = 0.2) -> np.ndarray:
    """Runoff depth from rainfall depth, both counted from the start of the storm."""
    if not 0 < cn <= 100:
        raise ValueError(f"a curve number lies between 0 and 100, not {cn}")
    s = 1000 / cn - 10
    excess = np.maximum(np.asarray(rain, dtype=float) - ia_ratio * s, 0)
    return np.divide(excess**2, excess + s, out=np.zeros_like(excess), where=excess > 0)


def gamma_shape(factor: float) -> float:
    """The exponent m that gives the gamma unit hydrograph a peak rate factor (NEH 630 chapter 16, equation 16-1)."""
    if not 100 <= factor <= 600:
        raise ValueError(f"a peak rate factor lies between 100 and 600, not {factor:g}")
    low, high = 0.1, 10.0
    while high - low > 1e-9:
        m = (low + high) / 2
        # the area under the curve is e^m gamma(m + 1) / m^(m + 1)
        found = CFS_HOURS_PER_SQMI_INCH * exp((m + 1) * log(m) - m - lgamma(m + 1))
        low, high = (m, high) if found < factor else (low, m)
    return low


def dimensionless(ratio: np.ndarray, factor: float = 484.0) -> np.ndarray:
    """Flow over peak flow, from time over time to peak: table 16-1 for a factor of 484, the gamma curve for others."""
    if factor == 484:
        return np.interp(ratio, *UNIT_HYDROGRAPH.T, right=0)
    return (ratio * np.exp(1 - ratio)) ** gamma_shape(factor)


def unit_hydrograph(area: float, tc: float, step: float, factor: float = 484.0) -> np.ndarray:
    """Flow at each time step from one inch of runoff falling in one step."""
    if step > 0.17 * tc:
        raise ValueError("the time step is too long: NEH 630 chapter 16 asks for about 0.133 Tc and at most 0.17 Tc")
    time_to_peak = step / 2 + 0.6 * tc
    longest = 5 if factor == 484 else 5 * (484 / factor) ** 2  # a low factor spreads the water over a longer time
    t = np.arange(0, longest * time_to_peak + step, step) / time_to_peak
    q = dimensionless(t, factor)
    return q * (CFS_HOURS_PER_SQMI_INCH * area / (q.sum() * step))  # hold exactly one inch


def flood_flow(ran_off: np.ndarray, area: float, tc: float, step: float, factor: float = 484.0) -> np.ndarray:
    """Flow (cfs) at each step from the cumulative runoff (inches) at each step, which starts from none.

    A step's unit hydrograph starts when the step does, not when it ends.
    """
    return np.convolve(np.diff(ran_off), unit_hydrograph(area, tc, step, factor))


def hydrograph(rain: np.ndarray, area: float, cn: float, tc: float, step: float, ia_ratio: float = 0.2) -> np.ndarray:
    """Flow (cfs) at each step from the cumulative rain (inches) at each step, with one curve number."""
    return flood_flow(runoff(rain, cn, ia_ratio), area, tc, step)


@dataclass(frozen=True)
class Flood:
    years: int  # return period of the storm
    rain: float  # inches in 24 hours, averaged over the basin
    runoff: float  # inches
    step: float  # hours
    flow: np.ndarray  # cfs at each step from the storm's start, without any base flow

    @property
    def hours(self) -> np.ndarray:
        return np.arange(len(self.flow)) * self.step

    @property
    def peak(self) -> float:
        return float(self.flow.max())

    @property
    def peak_hour(self) -> float:
        return float(self.flow.argmax() * self.step)

    @property
    def acre_feet(self) -> float:
        return float(self.flow.sum() * self.step / CFS_HOURS_PER_ACRE_FOOT)


def floods(study: Study, rainfall: storms.Rainfall, numbers: CurveNumbers, area: float, tc: float) -> list[Flood]:
    """The flood each of the study's storms sends past the outlet. Area in square miles, time of concentration hours."""
    hours = np.arange(24 * 60 + 1) * STEP
    found = []
    for years in study.storms:
        fallen = storms.design_storm(study, rainfall, area, years, hours)
        ran_off = numbers.runoff(fallen, study.options.ia_ratio)
        flow = flood_flow(ran_off, area, tc, STEP, study.options.peak_rate_factor)
        found.append(Flood(years, float(fallen[-1]), float(ran_off[-1]), STEP, flow))
    return found
