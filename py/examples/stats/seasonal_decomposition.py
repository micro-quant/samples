import numpy as np
import pandas as pd
from typing import TypedDict

import examples.utils.selected as selected_
from examples.stats.series_helpers import single_series


class Decomposition(TypedDict):
    trend: pd.Series
    cycle: pd.Series


def handle(ts: pd.Series, selected: pd.Series = None, period: int = 12, years: int = 10) -> Decomposition:
    '''
    Splits a seasonal series into its trend, its seasonal cycle and what's left, over a window:
    the range a viewer selected on a time chart, or the last `years` years.

    It's the classical additive decomposition: the trend is a centered moving average over one
    period (a 2×12 average for monthly data), the seasonal cycle each position's mean distance
    from the trend, such as every January's, set to add up to 0 over a period, and the residual
    the value minus both.

    Args:
        ts: one series indexed by (timestamp, id), such as a monthly mean, with one value per
            period step, such as one a month on any day, or one a day at local midnight. A step
            with no value, such as a missing month, keeps the steps after it in their place: the
            trend is left out over the half periods around it.
        selected: a time chart's Selected Range, whose first and last timestamps bound the
            window; None or empty to use the last `years` years.
        period: how many steps the cycle repeats over; 12 for monthly data.
        years: the window when nothing is selected, in years of 365.25 days up to the last
            value; 10 when left empty.

    Returns:
        trend: the window's values and its trend, indexed by (timestamp, id) with the ids
            observed and trend. The trend is missing for the first and last half period.
        cycle: the window's seasonal cycle and residual, indexed by (timestamp, id) with the ids
            seasonal and residual, in the series' units.
    '''
    if period < 2:
        raise ValueError(f'seasonal_decomposition: period is {period}; it must be 2 or more.')
    _, series = single_series(ts, 'ts')
    series.index = pd.to_datetime(series.index, utc=True)
    bounds = selected_.span(selected)
    if bounds is None:
        last = series.index.max()
        bounds = (last - pd.Timedelta(days=365.25 * years) + pd.Timedelta(days=1), last)
    window = series[(series.index >= bounds[0]) & (series.index <= bounds[1])]
    if len(window) < 2 * period:
        raise ValueError(f'seasonal_decomposition: the window from {bounds[0].date()} to {bounds[1].date()} has '
                         f'{len(window)} values; it needs two periods, {2 * period}, or more. Select a longer range.')
    # Count positions and the trend by time step, not by row, so a missing step keeps the ones after it in place
    steps = _steps(window.index)
    values = np.full(steps[-1] + 1, np.nan)
    values[steps] = window.to_numpy(dtype=float)
    if period % 2 == 0:
        weights = np.r_[0.5, np.ones(period - 1), 0.5] / period
    else:
        weights = np.ones(period) / period
    half = len(weights) // 2
    trend = np.full(len(values), np.nan)
    trend[half:len(values) - half] = np.convolve(values, weights, mode='valid')
    detrended = values - trend
    position = np.arange(len(values)) % period
    known = [detrended[position == p] for p in range(period)]
    if any(np.isnan(part).all() for part in known):
        raise ValueError(f'seasonal_decomposition: the window from {bounds[0].date()} to {bounds[1].date()} has '
                         f'too many missing steps to give every position of the period a trend; select a longer '
                         f'range, or fill the missing values first.')
    means = np.array([np.nanmean(part) for part in known])
    means -= means.mean()
    seasonal = means[position]
    residual = values - trend - seasonal
    stamps = list(window.index)
    return Decomposition(
        trend=_ts(stamps, {'observed': values[steps], 'trend': trend[steps]}),
        cycle=_ts(stamps, {'seasonal': seasonal[steps], 'residual': residual[steps]}),
    )


def _steps(stamps: pd.DatetimeIndex) -> np.ndarray:
    '''The step of each stamp, counted from 0 at the first, on the regular grid that fits the stamps best.

    The grids are calendar years, quarters, months, weeks, business days and days, read 12 hours
    after each stamp so that a local midnight seen in UTC counts on its own day, and the smallest gap
    between two stamps. A grid fits when no two stamps share a step and half its steps or more have
    a value; the one with the fewest steps wins, so yearly values aren't put on a monthly grid.
    '''
    best = None
    for numbers in _grids(stamps):
        numbers = np.asarray(numbers, dtype=np.int64)
        count = numbers[-1] - numbers[0] + 1
        if (np.diff(numbers) > 0).all() and count <= 2 * len(numbers) and (best is None or count < best[0]):
            best = (count, numbers - numbers[0])
    if best is None:
        raise ValueError('seasonal_decomposition: ts isn\'t on a regular grid of time steps, or has more steps '
                         'missing than not, so its values can\'t be given their place in the period. Give one '
                         'value per step, such as one a month or one a day.')
    return best[1]


def _grids(stamps: pd.DatetimeIndex):
    '''Each candidate grid's step number for every stamp, coarsest first.'''
    near = stamps + pd.Timedelta(hours=12)
    yield near.year
    yield near.year * 4 + (near.month - 1) // 3
    yield near.year * 12 + near.month - 1
    days = (near - pd.Timestamp('1970-01-01', tz='UTC')) // pd.Timedelta(days=1)
    yield (days - 4) // 7  # weeks from Monday 5 January 1970
    if (near.dayofweek < 5).all():
        yield np.busday_count(np.datetime64('1970-01-01'), near.tz_localize(None).to_numpy().astype('datetime64[D]'))
    yield days
    step = pd.Series(stamps).diff().min()
    if step > pd.Timedelta(0):
        offsets = np.asarray((stamps - stamps[0]) / step, dtype=float)
        if np.allclose(offsets, np.round(offsets)):
            yield np.round(offsets)


def _ts(stamps, columns):
    frame = pd.DataFrame(columns, index=pd.Index(stamps, name='timestamp')).rename_axis(columns='id')
    return frame.stack().dropna().astype(float)


input_fixtures = dict(
    ts=pd.Series(
        [400 + 0.2 * i + 3 * np.sin(2 * np.pi * i / 12) for i in range(36)],
        index=pd.MultiIndex.from_arrays(
            [pd.date_range('2020-01-01', periods=36, freq='MS', tz='UTC'), ['average'] * 36], names=['timestamp', 'id']),
    ),
)
