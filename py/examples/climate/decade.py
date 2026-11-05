import datetime
from typing import TypedDict

import numpy as np
import pandas as pd

import examples.climate.anomalies as anomalies_


class Decade(TypedDict):
    months: pd.Series
    summary: pd.DataFrame


def handle(anomalies: pd.Series, decade: datetime.datetime = None, baseline_start: int = 1951,
           baseline_end: int = 1980) -> Decade:
    '''
    One decade's months against a baseline, such as for the decade a viewer clicked on
    climate.decades' chart: each month's temperature anomaly, for a line chart with the
    baseline's spread, two standard deviations of its months either side of its mean, and a
    table of how far the decade is from the baseline.

    Args:
        anomalies: monthly anomalies indexed by (timestamp, id), such as
            apis.global_temp.monthly_ts gives; the first id's when there are several.
        decade: any moment in the decade, such as a chart's Selected Timestamp; the last decade
            when left empty, as when nothing is selected, or outside the anomalies' years.
        baseline_start, baseline_end: the years whose mean is 0, both included; 1951 to 1980,
            GISTEMP's own, when left empty.

    Returns:
        months: a timeseries indexed by (timestamp, id), each month's first day at 00:00 UTC,
            with the ids "Each month", "Baseline + 2 s.d." and "Baseline − 2 s.d.", in °C.
        summary: a table of measures and their values: the decade's mean, its warmest month,
            and its months warmer than the baseline's warmest and above its spread.
    '''
    name = 'climate.decade'
    s = anomalies_.rebased(anomalies_.monthly(anomalies, name), baseline_start, baseline_end, name)
    decades = s.index.year // 10 * 10
    picked = None
    if decade is not None:
        when = pd.Timestamp(decade)
        when = when.tz_localize('UTC') if when.tzinfo is None else when.tz_convert('UTC')
        if (decades == anomalies_.decade_of(when.year)).any():
            picked = anomalies_.decade_of(when.year)
    if picked is None:
        picked = int(decades.max())
    months = s[decades == picked]
    base = anomalies_.baseline(s, baseline_start, baseline_end)
    spread = 2 * float(base.std(ddof=1))
    n = len(months)
    values = np.concatenate([months.to_numpy(), np.full(n, spread), np.full(n, -spread)])
    ids = ['Each month'] * n + ['Baseline + 2 s.d.'] * n + ['Baseline − 2 s.d.'] * n
    warmest = months.idxmax()
    rows = [
        (f'Mean of the {picked}s (°C)', round(float(months.mean()), 3)),
        (f'Warmest month, {anomalies_.MONTHS[warmest.month - 1]} {warmest.year} (°C)', round(float(months.max()), 3)),
        ("Months warmer than the baseline's warmest", float((months > base.max()).sum())),
        ('Months above the baseline + 2 s.d.', float((months > spread).sum())),
        ('Months with an anomaly', float(n)),
    ]
    return Decade(months=anomalies_.series(values, list(months.index) * 3, ids), summary=anomalies_.summary(rows))


input_fixtures = dict(anomalies=anomalies_.sample(), decade=datetime.datetime(1990, 6, 1))
