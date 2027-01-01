"""Design rainfall: NOAA Atlas 14 depths and how a 24-hour storm spreads them over time."""

from __future__ import annotations

import json
import re

import numpy as np
import requests

PFDS = "https://hdsc.nws.noaa.gov/cgi-bin/new/cgi_readH5.py"
RETURN_PERIODS = (1, 2, 5, 10, 25, 50, 100, 200, 500, 1000)
# hours; the service also returns 2 to 60 days, which a 24-hour storm doesn't need
DURATIONS = (5 / 60, 10 / 60, 0.25, 0.5, 1.0, 2.0, 3.0, 6.0, 12.0, 24.0)

# The NRCS Type II storm: hour, fraction of the 24-hour depth fallen by then. The tests check it against the ratios
# in NEH 630 chapter 4, figure 4-31.
TYPE_II = np.array(
    [
        (0, 0), (2, 0.022), (4, 0.048), (6, 0.080), (7, 0.098), (8, 0.120), (8.5, 0.133), (9, 0.147), (9.5, 0.163),
        (9.75, 0.172), (10, 0.181), (10.5, 0.204), (11, 0.235), (11.1, 0.2427), (11.2, 0.2513), (11.3, 0.2609),
        (11.4, 0.2715), (11.5, 0.2830), (11.6, 0.3068), (11.7, 0.3544), (11.8, 0.4308), (11.9, 0.5679),
        (12, 0.6630), (12.1, 0.6820), (12.2, 0.6986), (12.3, 0.7130), (12.4, 0.7252), (12.5, 0.735), (13, 0.772),
        (13.5, 0.799), (14, 0.820), (15, 0.854), (16, 0.880), (18, 0.921), (20, 0.952), (24, 1.0),
    ]
)  # fmt: skip


def parse_pfds(text: str) -> np.ndarray:
    """Depths in inches from the service's reply: a row per duration, a column per return period."""
    found = re.search(r"quantiles\s*=\s*(\[\[.*?\]\])\s*;", text, re.S)
    if not found:
        raise ValueError("NOAA Atlas 14 returned no depths: the point may lie outside the area it covers")
    table = np.array(json.loads(found.group(1).replace("'", '"')), dtype=float)
    if table.shape[0] < len(DURATIONS) or table.shape[1] != len(RETURN_PERIODS):
        raise ValueError(f"NOAA Atlas 14 returned a table of an unexpected shape, {table.shape}")
    return table[: len(DURATIONS)]


def atlas14(lat: float, lon: float) -> np.ndarray:
    query = {
        "lat": f"{lat:.4f}",
        "lon": f"{lon:.4f}",
        "type": "pf",
        "data": "depth",
        "units": "english",
        "series": "pds",
    }
    reply = requests.get(PFDS, params=query, timeout=30)
    reply.raise_for_status()
    return parse_pfds(reply.text)


def depth(table: np.ndarray, hours: float, years: int) -> float:
    row = int(np.argmin(np.abs(np.array(DURATIONS) - hours)))
    if abs(DURATIONS[row] - hours) > 1e-6:
        raise ValueError(f"Atlas 14 has no {hours:g}-hour duration")
    return float(table[row, RETURN_PERIODS.index(years)])


def type_ii(hours: np.ndarray) -> np.ndarray:
    """Fraction of the 24-hour depth fallen by each time."""
    return np.interp(hours, TYPE_II[:, 0], TYPE_II[:, 1])


def nested(hours: np.ndarray, depths: np.ndarray) -> np.ndarray:
    """The same for a storm built from one return period's Atlas 14 depths (a column of the table).

    Each shorter duration sits centred inside the longer ones, so the storm holds the right depth for every duration
    from 5 minutes to 24 hours. This is the idea behind the NRCS storms that replace Type II, without their smoothing.
    """
    ratio = np.asarray(depths, dtype=float) / depths[-1]
    half = np.array(DURATIONS) / 2
    t = np.r_[12 - half[::-1], 12 + half]
    return np.interp(hours, t, np.r_[0.5 - ratio[::-1] / 2, 0.5 + ratio / 2])
