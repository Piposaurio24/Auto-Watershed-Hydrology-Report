"""See how quickly real floods pass the gauges, as a check on the time of concentration (step 11).

    python scripts/flood_timing.py

Downloads the May to September flows of Rock Creek and Lena Gulch from 2013 on, which takes some ten minutes the first
time and seconds after that. Writes data/test_basins/flood_timing.csv. Big Arroyo's gauge kept only daily flows.

A flood's width is the time it stays above half its peak. The unit hydrograph of NEH 630 chapter 16 is 0.76 Tc wide, and
rain that lasts only widens a flood, so a flood that rose from the whole basin puts a ceiling of 1.3 widths on Tc.
A storm over the lower part alone gives a narrower flood, and too low a ceiling.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from hydroreport import usgs

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache" / "flows"
OUT = ROOT / "data" / "test_basins" / "flood_timing.csv"
GAUGES = {"rock_creek": ("07105945", 15), "lena_gulch": ("06719560", 60)}  # site, smallest flood looked at (cfs)
YEARS = range(2013, 2026)
CEILING = 1.3  # Tc over the width at half the peak
BEFORE, AFTER = pd.Timedelta("10h"), pd.Timedelta("14h")


def season(site: str, year: int) -> pd.Series:
    path = CACHE / f"{site}_{year}.rdb"
    if not path.exists():
        text = usgs.flow_readings(site, f"{year}-05-01", f"{year}-09-30")
        path.write_text(text, encoding="utf-8")
    return usgs.parse_flows(path.read_text(encoding="utf-8"))


def floods(flow: pd.Series, smallest: float) -> list[dict]:
    """Separate floods, largest first: when each peaked and how long it took to rise from and fall to half."""
    flow = flow.resample("5min").interpolate(limit=6)
    found = []
    while flow.max() >= smallest:
        at = flow.idxmax()
        peak = flow[at]
        rising, falling = flow[at - BEFORE : at].dropna(), flow[at : at + AFTER].dropna()
        half = (peak + rising.min()) / 2
        low, after = rising.index[rising <= half], falling.index[falling <= half]
        if rising.min() < 0.35 * peak and len(after):  # not a second peak on the back of a first
            rise, fall = ((t.total_seconds() / 3600) for t in (at - low[-1], after[0] - at))
            found.append({"peaked": at, "cfs": peak, "rise_h": rise, "fall_h": fall, "width_h": rise + fall})
        flow[at - BEFORE : at + AFTER] = None
    return found


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(slug, *gauge, year) for slug, gauge in GAUGES.items() for year in YEARS]
    with ThreadPoolExecutor(3) as pool:
        flows = list(pool.map(lambda job: season(job[1], job[3]), jobs))
    rows = [
        {"slug": slug} | flood
        for (slug, _, smallest, _), flow in zip(jobs, flows, strict=True)
        if len(flow)
        for flood in floods(flow, smallest)
    ]
    table = pd.DataFrame(rows).sort_values(["slug", "cfs"], ascending=[True, False])
    table["tc_ceiling_h"] = CEILING * table.width_h
    hours = [c for c in table if c.endswith("_h")]
    table[hours] = table[hours].round(2)
    table.to_csv(OUT, index=False, lineterminator="\n")
    for slug, group in table.groupby("slug"):
        print(f"{slug}: {len(group)} floods, the largest:")
        print(group.head(8).drop(columns="slug").to_string(index=False))


if __name__ == "__main__":
    main()
