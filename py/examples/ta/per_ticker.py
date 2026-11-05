"""Shared code for the ta bricks: run an indicator on each ticker of a price timeseries.

This module has no handle, so the worker doesn't list it as a brick.

The ta bricks accept both timeseries shapes that reach them:
- two index levels, (timestamp, "id.field"), as the yfinance and mock feeds emit, for example "VOD.L.close";
- three index levels, (timestamp, id, field), the worker's timeseries shape.

Field names are case-sensitive: the yfinance feeds emit lowercase close, high, low and open, and capitalised Volume.
"""
import numpy as np
import pandas as pd


def check_window(brick, name, value, least=1):
    """Raises ValueError, naming the brick and the parameter, when a window of `value` bars is below `least`.

    `brick` is the brick's name, such as "ta.macd", and `name` the parameter's, such as "window_fast".
    """
    if value is None or value < least:
        raise ValueError(f'{brick}: {name} is {value}; give {least} or more bars.')


def split_label(label):
    """Splits an "id.field" label at its last dot: "VOD.L.close" gives ("VOD.L", "close").

    A label without a dot, as the mock feeds emit when their id is empty, is a field with an empty id.
    """
    ident, _, field = str(label).rpartition('.')
    return ident, field


def ticker_frames(ts, fields=()):
    """Yields (ticker, frame) for each ticker in a price timeseries, in order of first appearance.

    Each frame has one row per timestamp, in time order, and one column per field, sorted by name. Rows and columns
    where the ticker has no value at all, such as the NaN padding the worker adds to ragged tickers, are dropped,
    so each ticker gets the frame it would get on its own. A ticker with no values is skipped.
    It raises ValueError when a ticker lacks one of `fields`. `ts` is not changed.
    """
    index = ts.index
    if not isinstance(index, pd.MultiIndex) or index.nlevels not in (2, 3):
        raise ValueError('expected a timeseries indexed by (timestamp, "id.field") or (timestamp, id, field), '
                         f'not one with {index.nlevels} index level(s)')
    if index.nlevels == 3:
        ids, names = index.get_level_values(1), index.get_level_values(2)
    else:
        labels = index.get_level_values(1)
        parts = {label: split_label(label) for label in labels.unique()}
        ids = [parts[label][0] for label in labels]
        names = [parts[label][1] for label in labels]
    rows = pd.DataFrame({'timestamp': index.get_level_values(0), 'id': ids, 'field': names,
                         'value': ts.to_numpy()})
    for ticker, group in rows.groupby('id', sort=False):
        if group.duplicated(['timestamp', 'field']).any():
            raise ValueError(f'ticker {ticker!r} has more than one value for the same timestamp and field')
        frame = group.pivot(index='timestamp', columns='field', values='value')
        frame = frame.dropna(how='all').dropna(axis=1, how='all')
        if frame.empty:
            continue
        missing = [field for field in fields if field not in frame.columns]
        if missing:
            raise ValueError(f'ticker {ticker!r} has no {_names(missing)} field. This indicator needs the fields '
                             f'{_names(fields)}, and the ticker has {_names(frame.columns)}.')
        yield ticker, frame


def indicator(ts, compute, fields, name=''):
    """Runs `compute(frame)` on each ticker's frame (see ticker_frames) and returns the results as one series.

    `compute` returns a series indexed by timestamp. The result is indexed by (timestamp, id), one block of rows
    per ticker, and named `name`.
    """
    parts = []
    for ticker, frame in ticker_frames(ts, fields):
        values = compute(frame)
        index = pd.MultiIndex.from_arrays([values.index, [ticker] * len(values)], names=['timestamp', 'id'])
        parts.append(pd.Series(values.to_numpy(), index=index, name=name))
    return _concat(parts, name)


def with_fields(ts, compute, fields):
    """Adds the columns `compute(frame)` returns to each ticker's frame, and returns every column as one series.

    `compute` returns a dict of new columns, each a series indexed by timestamp. The result is indexed by
    (timestamp, "id.field"), one block of rows per ticker and field, input fields first, and named "value".
    """
    parts = []
    for ticker, frame in ticker_frames(ts, fields):
        frame = frame.assign(**compute(frame))
        for field in frame.columns:
            label = f'{ticker}.{field}' if ticker != '' else str(field)
            index = pd.MultiIndex.from_arrays([frame.index, [label] * len(frame)], names=['timestamp', 'id'])
            parts.append(pd.Series(frame[field].to_numpy(), index=index, name='value'))
    return _concat(parts, 'value')


def nan_warm_up(compute, bars):
    """Wraps `compute(frame)` so that the first `bars` values of its result are NaN.

    ta's ATR and ADX fill their warm-up bars with zeros instead of NaN, and raise on a ticker too short for the window.
    The wrapped function gives such a ticker, one with `bars` rows or fewer, NaN on every row instead.
    """
    def wrapped(frame):
        if len(frame) <= bars:
            return pd.Series(np.nan, index=frame.index)
        values = compute(frame)
        return values.mask(np.arange(len(values)) < bars)
    return wrapped


def sample_prices(tickers=('AAPL', 'VOD.L'), bars=60):
    """A small daily price timeseries shaped like the yfinance feeds' output, for the ta bricks' input_fixtures.

    It is indexed by (timestamp, "id.field") and has the fields open, high, low, close and Volume for each ticker.
    """
    timestamps = pd.date_range('2024-01-01', periods=bars, freq='B', tz='UTC')
    step = np.arange(bars)
    columns = {}
    for i, ticker in enumerate(tickers):
        close = 100.0 * (i + 1) + 5 * np.sin(step / 4 + i) + 0.2 * step
        columns[f'{ticker}.open'] = close - np.cos(step / 3 + i)
        columns[f'{ticker}.high'] = close + 1.5 + np.abs(np.sin(step + i))
        columns[f'{ticker}.low'] = close - 1.5 - np.abs(np.cos(step + i))
        columns[f'{ticker}.close'] = close
        columns[f'{ticker}.Volume'] = 1e6 * (2 + np.sin(step / 2 + i))
    frame = pd.DataFrame(columns, index=pd.Index(timestamps, name='timestamp'))
    return frame.rename_axis(columns='id').stack()


def _names(names):
    return ', '.join(repr(str(name)) for name in names)


def _concat(parts, name):
    if not parts:
        index = pd.MultiIndex.from_arrays([[], []], names=['timestamp', 'id'])
        return pd.Series([], index=index, name=name, dtype=float)
    return pd.concat(parts)
