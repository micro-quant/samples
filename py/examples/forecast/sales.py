'''Shared code for the forecast bricks: the sample shop's monthly sales, as its till exports them,
cleaned into a series a model takes, and the forecasts' error metrics. This module has no handle,
so the worker doesn't list it as a brick.

The sample shop is made up: a garden centre's monthly sales, in thousands of euros, from January
2016 to December 2024, which grow about 6% a year and peak each spring, with a smaller peak in
December. The till's export has each month as text, such as 2019-04, and lacks March 2020, when the
shop shut, which cleaning fills from the months beside it. It's generated in code from a fixed
seed, using only random.Random's random(), whose sequence Python keeps the same across versions,
so every run gives the same sales and no file ships.
'''
import math
import random

import numpy as np
import pandas as pd

SEED = 2509
FIRST = (2016, 1)
MONTHS = 108
MISSING = '2020-03'
# Each calendar month's share of an average month's sales, January first
SEASON = [0.62, 0.70, 1.18, 1.52, 1.46, 1.21, 1.05, 0.92, 0.88, 0.80, 0.74, 0.92]


def export() -> pd.DataFrame:
    '''The till's export: a row a month, with the month as text, such as 2016-01, and its sales in
    thousands of euros, to a tenth, without MISSING.'''
    rng = random.Random(SEED)
    rows = []
    level = 50.0
    for at in range(MONTHS):
        year, month = FIRST[0] + (FIRST[1] - 1 + at) // 12, (FIRST[1] - 1 + at) % 12 + 1
        level *= 1.06 ** (1 / 12)
        noise = math.exp(0.05 * (rng.random() + rng.random() + rng.random() - 1.5))
        label = f'{year:04d}-{month:02d}'
        if label != MISSING:
            rows.append({'month': label, 'sales': round(level * SEASON[month - 1] * noise, 1)})
    return pd.DataFrame(rows)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    '''A till's export as a monthly series: each month's first day at midnight UTC, a row for
    every month from the first to the last, a missing month filled by the line between the months
    beside it, as floats.'''
    months = pd.to_datetime(raw['month'], format='%Y-%m', utc=True)
    series = pd.Series(raw['sales'].to_numpy(dtype=float), index=months).sort_index()
    every = pd.date_range(series.index.min(), series.index.max(), freq='MS', tz='UTC')
    filled = series.reindex(every).interpolate(method='linear')
    return pd.DataFrame({'month': every, 'sales': filled.to_numpy()})


def frame(table: pd.DataFrame, column: str, brick: str) -> pd.Series:
    '''A table's monthly column as a series indexed by its months, UTC, from its first column of
    times; a ValueError naming `brick` when it has none.'''
    times = [name for name in table.columns if pd.api.types.is_datetime64_any_dtype(table[name])]
    if not times:
        raise ValueError(f'{brick}: the table has no column of months; its columns are {list(table.columns)}.')
    if column not in table.columns:
        raise ValueError(f'{brick}: the table has no column {column!r}; its columns are {list(table.columns)}.')
    index = pd.DatetimeIndex(pd.to_datetime(table[times[0]], utc=True))
    return pd.Series(table[column].to_numpy(dtype=float), index=index).sort_index()


def metrics(actual: np.ndarray, forecast: np.ndarray) -> tuple[float, float]:
    '''The mean absolute error and the mean absolute percentage error, in %, of a forecast.'''
    errors = np.abs(np.asarray(forecast, dtype=float) - np.asarray(actual, dtype=float))
    return float(errors.mean()), float((errors / np.abs(actual)).mean() * 100)
