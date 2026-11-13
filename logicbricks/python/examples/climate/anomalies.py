import numpy as np
import pandas as pd

# What the climate bricks share: a source's monthly temperature anomalies, such as
# apis.global_temp.monthly_ts gives, against a baseline of the years picked, and their means by
# year and decade.

MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
DEFAULT_BASELINE = (1951, 1980)


def monthly(anomalies: pd.Series, name: str) -> pd.Series:
    '''The monthly anomalies of anomalies' first id, or of a series with a plain time index, in
    time order and without the months that have none.'''
    if not isinstance(anomalies, pd.Series) or anomalies.empty:
        raise ValueError(f'{name}: anomalies is empty; give monthly anomalies, such as apis.global_temp.monthly_ts gives.')
    s = anomalies
    if isinstance(s.index, pd.MultiIndex):
        s = s.xs(s.index.get_level_values(1)[0], level=1)
    index = pd.DatetimeIndex(s.index)
    index = index.tz_localize('UTC') if index.tz is None else index.tz_convert('UTC')
    return pd.Series(pd.to_numeric(s, errors='coerce').to_numpy(float), index=index).dropna().sort_index()


def rebased(s: pd.Series, baseline_start: int, baseline_end: int, name: str) -> pd.Series:
    '''s against the baseline's mean of each calendar month, so the baseline's months average 0.'''
    if baseline_start > baseline_end:
        raise ValueError(f'{name}: baseline_start {baseline_start} is after baseline_end {baseline_end}.')
    base = s[(s.index.year >= baseline_start) & (s.index.year <= baseline_end)]
    climatology = base.groupby(base.index.month).mean()
    if len(climatology) < 12:
        raise ValueError(f'{name}: the anomalies have no value for every month from {baseline_start} to {baseline_end}; '
                         f'they run from {s.index[0].year} to {s.index[-1].year}.')
    return s - climatology.reindex(s.index.month).to_numpy()


def baseline(s: pd.Series, baseline_start: int, baseline_end: int) -> pd.Series:
    '''The rebased anomalies of the baseline's years.'''
    return s[(s.index.year >= baseline_start) & (s.index.year <= baseline_end)]


def annual(s: pd.Series) -> pd.Series:
    '''Each whole year's mean, indexed by the year.'''
    years = s.groupby(s.index.year)
    return years.mean()[years.size() == 12]


def decade_of(year: int) -> int:
    return int(year) // 10 * 10


def year_start(year) -> pd.Timestamp:
    return pd.Timestamp(int(year), 1, 1, tz='UTC')


def series(values, stamps, ids) -> pd.Series:
    '''A (timestamp, id) series, the values to three decimal places.'''
    index = pd.MultiIndex.from_arrays([pd.DatetimeIndex(stamps), list(ids)], names=['timestamp', 'id'])
    return pd.Series(np.round(np.asarray(values, dtype=float), 3), index=index)


def summary(rows) -> pd.DataFrame:
    '''A table of (measure, value) rows.'''
    return pd.DataFrame(rows, columns=['measure', 'value'])


def sample(first_year: int = 1940, last_year: int = 2000) -> pd.Series:
    '''Made-up monthly anomalies, flat then warming from 1970 with a seasonal wobble, for the
    bricks' fixtures.'''
    stamps = pd.date_range(f'{first_year}-01-01', f'{last_year}-12-01', freq='MS', tz='UTC')
    t = (stamps.year - 1970).to_numpy() + (stamps.month.to_numpy() - 1) / 12
    values = 0.02 * np.maximum(t, 0) + 0.1 * np.sin(np.arange(len(stamps)) * 2.1)
    return series(values, stamps, ['Made up'] * len(stamps))
