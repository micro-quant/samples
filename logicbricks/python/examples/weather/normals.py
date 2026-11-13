'''Shared code for the weather bricks: the days around a day, and the climate normals a day's
weather is compared with. This module has no handle, so the worker doesn't list it as a brick.

The bricks ask Open-Meteo through examples.apis.openmeteo (CC BY 4.0, no key for non-commercial
use, and browsers may call it), so they run in both editions.
'''
from datetime import date, timedelta

import numpy as np
import pandas as pd

import examples.apis.openmeteo.client as openmeteo

# The WMO's standard reference period for climate normals
NORMALS_START = date(1991, 1, 1)
NORMALS_END = date(2020, 12, 31)
SMOOTHING_DAYS = 15  # the normal of a day is the mean of this many days of the year around it


def window(day, days, ahead):
    '''(first, last) days: the `days` days up to `day`, and `ahead` after it, cut to what
    Open-Meteo forecasts.'''
    if days < 1:
        raise ValueError(f'weather: days is {days}; it must be 1 or more.')
    if ahead < 0:
        raise ValueError(f'weather: ahead is {ahead}; it must be 0 or more.')
    day = as_date(day)
    last = min(day + timedelta(days=int(ahead)), openmeteo._today() + timedelta(days=openmeteo.FORECAST_DAYS - 1))
    return day - timedelta(days=int(days) - 1), max(last, day)


def as_date(day):
    '''A date from a date, a datetime or a Timestamp, in UTC; today when day is None.'''
    if day is None:
        return openmeteo._today()
    if isinstance(day, pd.Timestamp):
        day = day.tz_convert('UTC') if day.tzinfo else day
        return day.date()
    if hasattr(day, 'date') and callable(day.date):
        return day.date()
    return day


def mean_temperature_normals(place) -> pd.Series:
    '''The 1991-2020 normal of the daily mean temperature at place, in °C, by day of the year (1
    to 366): each day's mean over the 30 years, smoothed over the 15 days around it. One request
    to Open-Meteo's archive, kept for an hour.'''
    history = openmeteo.weather_ts(place, ['temperature_2m_mean'], NORMALS_START, NORMALS_END, hourly=False)
    values = history.xs('temperature_2m_mean', level='id')
    stamps = pd.to_datetime(values.index, utc=True)
    by_day = pd.Series(values.to_numpy(dtype=float), index=day_of_year(stamps)).groupby(level=0).mean()
    by_day = by_day.reindex(range(1, 367)).interpolate(limit_direction='both')
    padded = np.concatenate([by_day.to_numpy()[-SMOOTHING_DAYS:], by_day.to_numpy(), by_day.to_numpy()[:SMOOTHING_DAYS]])
    smooth = pd.Series(padded).rolling(SMOOTHING_DAYS, center=True).mean().to_numpy()[SMOOTHING_DAYS:-SMOOTHING_DAYS]
    return pd.Series(smooth, index=pd.RangeIndex(1, 367, name='day_of_year'))


def day_of_year(stamps):
    '''Each timestamp's day of the year, on a 366-day calendar, so a date is the same day in
    every year: after February, a common year's days count one more.'''
    stamps = pd.DatetimeIndex(stamps)
    after_february = (stamps.month > 2) & ~stamps.is_leap_year
    return stamps.dayofyear.to_numpy() + np.asarray(after_february, dtype=int)
