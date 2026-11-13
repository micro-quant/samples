import math

import numpy as np
import pandas as pd

# What the grid bricks share: Great Britain's carbon intensity each half hour, forecast and
# actual, such as apis.carbon_intensity.intensity_ts gives, by day, and a load of so many hours
# run at a usual time, at the time the forecast says is cleanest, or at the one that was.
# Times are UTC, which is Great Britain's own in winter.

SLOTS = 48  # half hours a day
WEEKDAYS = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']


def table(intensity: pd.Series, name: str) -> pd.DataFrame:
    '''The half hours of intensity as a table indexed by their UTC start, with the columns
    forecast, actual and used, the actual or, where there's none, the forecast; only the days
    with all 48 half hours.'''
    if not isinstance(intensity, pd.Series) or intensity.empty or intensity.index.nlevels < 2:
        raise ValueError(f'{name}: intensity is empty; give the half hours of carbon intensity indexed by (timestamp, id), '
                         f'such as apis.carbon_intensity.intensity_ts gives.')
    wide = intensity.unstack(level=1)
    wide.columns = [str(c).lower() for c in wide.columns]
    if 'actual' not in wide.columns and 'forecast' not in wide.columns:
        raise ValueError(f'{name}: intensity has no id Forecast or Actual; its ids are {list(wide.columns)}.')
    index = pd.DatetimeIndex(wide.index)
    wide.index = index.tz_localize('UTC') if index.tz is None else index.tz_convert('UTC')
    df = pd.DataFrame({'forecast': wide.get('forecast', np.nan), 'actual': wide.get('actual', np.nan)}, index=wide.index).astype(float)
    df['used'] = df['actual'].fillna(df['forecast'])
    df = df.dropna(subset=['used']).sort_index()
    days = df.index.normalize()
    whole = pd.Series(1, index=days).groupby(level=0).size()
    df = df[days.isin(whole[whole == SLOTS].index)]
    if df.empty:
        raise ValueError(f'{name}: intensity has no day with all 48 half hours.')
    return df


def check(hours, power_kw, usual_start, name):
    if hours is None or not 0.5 <= float(hours) <= 12:
        raise ValueError(f'{name}: hours {hours} should be from 0.5 to 12, in half hours.')
    if power_kw is None or float(power_kw) <= 0:
        raise ValueError(f'{name}: power_kw {power_kw} should be more than 0.')
    if usual_start is None or not 0 <= float(usual_start) < 24:
        raise ValueError(f'{name}: usual_start {usual_start} should be an hour of the day from 0 to 23.5.')
    slots = int(round(float(hours) * 2))
    start = int(round(float(usual_start) * 2))
    if start + slots > SLOTS:
        raise ValueError(f'{name}: a run of {hours} hours from {clock(start)} goes past midnight; start it earlier.')
    return slots, start


def clock(slot) -> str:
    '''A half hour of the day as a time, such as 18:30.'''
    return f'{int(slot) // 2:02d}:{30 * (int(slot) % 2):02d}'


def plan(df: pd.DataFrame, hours, power_kw, usual_start, name):
    '''Each day's run of a load: at the usual start, at the start whose forecast is lowest, and at
    the start whose actual was, each with its kg of CO2 on the actual (or used) intensity.'''
    slots, usual = check(hours, power_kw, usual_start, name)
    kg = float(power_kw) * 0.5 / 1000  # kWh in a half hour, and g to kg
    rows = []
    for day, group in df.groupby(df.index.normalize()):
        forecast = group['forecast'].fillna(group['used']).to_numpy()
        used = group['used'].to_numpy()
        sums = lambda values: np.convolve(values, np.ones(slots), 'valid')
        planned, best = int(np.argmin(sums(forecast))), int(np.argmin(sums(used)))
        actual = sums(used)
        rows.append({'day': day, 'usual': usual, 'planned': planned, 'best': best,
                     'usual_kg': actual[usual] * kg, 'planned_kg': actual[planned] * kg, 'best_kg': actual[best] * kg,
                     'mean': float(used.mean())})
    return pd.DataFrame(rows)


def mean_absolute_error(df: pd.DataFrame) -> float:
    both = df.dropna(subset=['forecast', 'actual'])
    return float((both['forecast'] - both['actual']).abs().mean()) if len(both) else math.nan


def sample(seed: int = 11, days: int = 14) -> pd.Series:
    '''Made-up half hours from Monday, January 6, 2025: a daily peak at 17:00, windy days, and a
    forecast off by a little, for the bricks' fixtures.'''
    rng = np.random.default_rng(seed)
    stamps = pd.date_range('2025-01-06', periods=days * SLOTS, freq='30min', tz='UTC')
    hour = stamps.hour.to_numpy() + stamps.minute.to_numpy() / 60
    wind = np.repeat(rng.uniform(0, 1, days), SLOTS)
    actual = np.round(120 + 90 * (1 - wind) + 60 * np.exp(-((hour - 17.5) / 2.5) ** 2) - 20 * np.exp(-((hour - 3) / 2) ** 2))
    forecast = np.round(actual + rng.normal(0, 12, len(actual)))
    index = pd.MultiIndex.from_arrays([stamps.repeat(2), ['Forecast', 'Actual'] * len(stamps)], names=['timestamp', 'id'])
    return pd.Series(np.column_stack([forecast, actual]).ravel().astype(float), index=index)
