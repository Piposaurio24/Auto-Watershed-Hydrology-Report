"""Runoff by the NRCS curve number and hydrographs by the SCS dimensionless unit hydrograph.

Units: inches, hours, square miles, cubic feet per second (cfs).
"""

from __future__ import annotations

import numpy as np

CFS_HOURS_PER_SQMI_INCH = 5280**2 / 12 / 3600  # one inch over a square mile, about 645.33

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


def unit_hydrograph(area: float, tc: float, step: float, factor: float = 484.0) -> np.ndarray:
    """Flow at each time step from one inch of runoff falling in one step."""
    if factor != 484:
        raise NotImplementedError("table 16-1 has a peak rate factor of 484; others need their own table")
    if step > 0.17 * tc:
        raise ValueError("the time step is too long: NEH 630 chapter 16 asks for about 0.133 Tc and at most 0.17 Tc")
    time_to_peak = step / 2 + 0.6 * tc
    t = np.arange(0, 5 * time_to_peak + step, step) / time_to_peak
    q = factor * area / time_to_peak * np.interp(t, *UNIT_HYDROGRAPH.T, right=0)
    return q * (CFS_HOURS_PER_SQMI_INCH * area / (q.sum() * step))  # hold exactly one inch


def storm_step(tc: float) -> float:
    """A time step in hours that divides a minute-based clock evenly and is no longer than 0.133 Tc."""
    minutes = [m for m in (1, 2, 3, 5, 6, 10, 12, 15) if m <= 0.133 * tc * 60]
    return (minutes[-1] if minutes else 1) / 60


def hydrograph(rain: np.ndarray, area: float, cn: float, tc: float, step: float, ia_ratio: float = 0.2) -> np.ndarray:
    """Flow (cfs) at each step from the cumulative rain (inches) at each step."""
    increments = np.diff(runoff(rain, cn, ia_ratio), prepend=0)
    return np.convolve(increments, unit_hydrograph(area, tc, step))
