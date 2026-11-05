import datetime
import re

import pandas as pd

# What the API bricks share: the start of a statistical period, such as 2024-Q1, as a timestamp,
# and a table of values by time and id as the (timestamp, id) series the dagboard's charts take.

PERIOD = re.compile(r'^(\d{4})(?:[-]?(?:(\d{2})(?:-(\d{2}))?|M(\d{1,2})|-?Q([1-4])|-?[SH]([12])|-?W(\d{1,2})))?$')


def period_start(text) -> pd.Timestamp:
    '''The first moment, in UTC, of a period as statistics agencies write it: 2024, 2024-03,
    2024M03, 2024-03-15, 2024-Q1, 2024Q1, 2024-S2, 2024-H2 or 2024-W05 (an ISO week, from its
    Monday). Raises ValueError for anything else.'''
    text = str(text).strip()
    match = PERIOD.match(text)
    if not match:
        raise ValueError(f"'{text}' isn't a period such as 2024, 2024-03, 2024-Q1 or 2024-03-15.")
    year, month, day, m, quarter, half, week = match.groups()
    year = int(year)
    if week:
        return pd.Timestamp(datetime.date.fromisocalendar(year, int(week), 1), tz='UTC')
    if quarter:
        return pd.Timestamp(year, 3 * int(quarter) - 2, 1, tz='UTC')
    if half:
        return pd.Timestamp(year, 6 * int(half) - 5, 1, tz='UTC')
    return pd.Timestamp(year, int(month or m or 1), int(day or 1), tz='UTC')


def stacked(df: pd.DataFrame) -> pd.Series:
    '''A table with one row a time and one column an id as a series indexed by (timestamp, id),
    sorted by time, with NaN where an id has no value at a time, as the dagboard's charts take it.'''
    df = df.sort_index()
    df.index = pd.DatetimeIndex(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    df.index.name = 'timestamp'
    df.columns = [str(c) for c in df.columns]
    df.columns.name = 'id'
    try:
        s = df.stack(future_stack=True)
    except TypeError:  # pandas < 2.1 has no future_stack
        s = df.stack(dropna=False)
    return s.astype(float)


def from_records(records, empty_message) -> pd.Series:
    '''A (timestamp, id) series from (timestamp, id, value) triples; raises LookupError with
    empty_message when there are none.'''
    records = [r for r in records if r[2] is not None]
    if not records:
        raise LookupError(empty_message)
    df = pd.DataFrame(records, columns=['timestamp', 'id', 'value'])
    df = df.drop_duplicates(['timestamp', 'id'], keep='last')
    ids = list(dict.fromkeys(df['id']))
    table = df.pivot(index='timestamp', columns='id', values='value')[ids]
    return stacked(table)
