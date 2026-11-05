from typing import TypedDict

import numpy as np
import pandas as pd

import examples.climate.anomalies as anomalies_

MARGIN = 15  # the fewest years on either side of a change point


class Trend(TypedDict):
    annual: pd.Series
    summary: pd.DataFrame


def _fit(t, y, columns):
    design = np.column_stack([np.ones_like(t)] + columns)
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ coefficients
    return coefficients, fitted, float(((y - fitted) ** 2).sum())


def handle(anomalies: pd.Series, baseline_start: int = 1951, baseline_end: int = 1980,
           start_year: int = 1880) -> Trend:
    '''
    How fast the world has warmed: each whole year's mean temperature anomaly against a
    baseline, with one straight trend through the years and two trends that meet at a change
    point, for a line chart, and a table of the warming per decade before and after it. The
    change point is the year where two straight lines that join there fit the years best, by
    least squares, at least 15 years from either end.

    Args:
        anomalies: monthly anomalies indexed by (timestamp, id), such as
            apis.global_temp.monthly_ts gives; the first id's when there are several.
        baseline_start, baseline_end: the years whose mean is 0, both included; 1951 to 1980,
            GISTEMP's own, when left empty.
        start_year: the first year to fit; 1880 when left empty.

    Returns:
        annual: a timeseries indexed by (timestamp, id), each year's January 1 at 00:00 UTC,
            with the ids "Each year", "One trend" and "Two trends", in °C.
        summary: a table of measures and their values: the change point's year, the warming
            per decade before and after it and with one trend, each fit's R², the warmest year
            and the last year against the baseline.
    '''
    name = 'climate.trend'
    s = anomalies_.rebased(anomalies_.monthly(anomalies, name), baseline_start, baseline_end, name)
    years = anomalies_.annual(s)
    years = years[years.index >= start_year]
    if len(years) < 2 * MARGIN + 1:
        raise ValueError(f'{name}: {len(years)} whole years from {start_year}; give at least {2 * MARGIN + 1}.')
    t = years.index.to_numpy(float)
    y = years.to_numpy(float)
    total = float(((y - y.mean()) ** 2).sum())
    (_, slope), one, one_error = _fit(t - t[0], y, [t - t[0]])
    best = None
    for k in range(int(t[0]) + MARGIN, int(t[-1]) - MARGIN + 1):
        coefficients, fitted, error = _fit(t - t[0], y, [t - t[0], np.maximum(0.0, t - k)])
        if best is None or error < best[2]:
            best = (k, coefficients, error, fitted)
    k, (_, before, change), two_error, two = best
    stamps = [anomalies_.year_start(year) for year in years.index] * 3
    ids = ['Each year'] * len(t) + ['One trend'] * len(t) + ['Two trends'] * len(t)
    annual = anomalies_.series(np.concatenate([y, one, two]), stamps, ids)
    warmest = int(years.idxmax())
    rows = [
        ('Change point (year)', float(k)),
        (f'Warming from {int(t[0])} to {k} (°C a decade)', round(before * 10, 3)),
        (f'Warming from {k} to {int(t[-1])} (°C a decade)', round((before + change) * 10, 3)),
        (f'Warming from {int(t[0])} with one trend (°C a decade)', round(slope * 10, 3)),
        ('R² of one trend', round(1 - one_error / total, 3)),
        ('R² of two trends', round(1 - two_error / total, 3)),
        (f'Warmest year, {warmest} (°C)', round(float(years.max()), 3)),
        (f'{int(t[-1])}, the last whole year (°C)', round(float(y[-1]), 3)),
    ]
    return Trend(annual=annual, summary=anomalies_.summary(rows))


input_fixtures = dict(anomalies=anomalies_.sample(), start_year=1940)
