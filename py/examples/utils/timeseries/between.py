import datetime

import numpy as np
import pandas as pd


def handle(ts: pd.Series, start_date: datetime.date = None, end_date: datetime.date = None) -> pd.Series:
    '''
    The rows of a timeseries from one day to another, both included, such as a period that a
    Date Range picks.

    Args:
        ts: a timeseries indexed by (timestamp, id, ...).
        start_date: the first day; from the first row when left empty.
        end_date: the last day, whole; to the last row when left empty.

    Returns:
        The rows of ts whose timestamp falls on those days, in UTC. ts is not changed.
    '''
    if not isinstance(ts, pd.Series) or not isinstance(ts.index, pd.MultiIndex):
        raise ValueError('between: ts must be a timeseries, a pd.Series indexed by (timestamp, id).')
    level = 'timestamp' if 'timestamp' in ts.index.names else 0
    if start_date is not None and end_date is not None and _day(start_date) > _day(end_date):
        raise ValueError(f'between: start_date ({start_date}) is after end_date ({end_date}).')
    days = pd.DatetimeIndex(pd.to_datetime(ts.index.get_level_values(level), utc=True)).normalize()
    keep = np.ones(len(ts), dtype=bool)
    if start_date is not None:
        keep &= days >= _day(start_date)
    if end_date is not None:
        keep &= days <= _day(end_date)
    return ts[keep]


def _day(value) -> pd.Timestamp:
    day = pd.Timestamp(value)
    day = day.tz_localize('UTC') if day.tz is None else day.tz_convert('UTC')
    return day.normalize()


input_fixtures = dict(
    ts=pd.Series(
        [185.6, 418.6, 184.2, 423.4, 186.0, 427.9],
        index=pd.MultiIndex.from_product(
            [pd.to_datetime(['2025-01-02', '2025-01-03', '2025-01-06'], utc=True), ['AAPL', 'MSFT']],
            names=['timestamp', 'id'],
        ),
    ),
    start_date=datetime.date(2025, 1, 3),
    end_date=datetime.date(2025, 1, 6),
)
