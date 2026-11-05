import math

import numpy as np
import pandas as pd

import examples.utils.selected as selected_

# What the earthquake bricks share: a catalog of earthquakes, such as apis.usgs.earthquakes
# gives, cut to the weeks a viewer selected on a chart of them, and the Gutenberg-Richter law,
# log10 N(>= M) = a - b M, fitted to its magnitudes by maximum likelihood.

BIN = 0.1  # the magnitudes' bin, as catalogs give them to a tenth
MAXC_CORRECTION = 0.2  # added to the maximum curvature's estimate of completeness (Woessner and Wiemer, 2005)
MIN_EVENTS = 50  # the fewest earthquakes above completeness a b-value is given for
EPOCH = pd.Timestamp('2000-01-01', tz='UTC')  # the pairing timestamps of a Regression Chart's X and Y


def table(events: pd.DataFrame, name: str) -> pd.DataFrame:
    '''events with its time as UTC timestamps and its magnitudes as floats, without the rows that
    lack either, in time order.'''
    if not isinstance(events, pd.DataFrame) or events.empty:
        raise ValueError(f'{name}: events is empty; give a catalog of earthquakes, such as apis.usgs.earthquakes gives.')
    missing = [c for c in ('time', 'magnitude') if c not in events.columns]
    if missing:
        raise ValueError(f"{name}: events has no column {', '.join(missing)}; its columns are {list(events.columns)}.")
    df = events.copy()
    df['time'] = pd.to_datetime(df['time'], utc=True)
    df['magnitude'] = pd.to_numeric(df['magnitude'], errors='coerce')
    if 'region' not in df.columns:
        df['region'] = 'Unknown'
    return df.dropna(subset=['time', 'magnitude']).sort_values('time', kind='stable').reset_index(drop=True)


def week_start(times) -> pd.DatetimeIndex:
    '''The Monday 00:00 UTC that starts each time's week.'''
    days = pd.DatetimeIndex(times).tz_convert('UTC').normalize()
    return days - pd.to_timedelta(days.weekday, unit='D')


def within(df: pd.DataFrame, selected) -> pd.DataFrame:
    '''The earthquakes in the weeks a chart's Selected Range bounds, its last week whole; all of
    them when nothing is selected.'''
    bounds = selected_.span(selected)
    if bounds is None:
        return df
    start, end = week_start([bounds[0]])[0], week_start([bounds[1]])[0] + pd.Timedelta(days=7)
    return df[(df['time'] >= start) & (df['time'] < end)]


def binned(magnitudes) -> np.ndarray:
    '''Magnitudes rounded to BIN.'''
    return np.round(np.asarray(magnitudes, dtype=float) / BIN) * BIN


def bands(magnitudes) -> np.ndarray:
    '''Each magnitude's band, whole units wide, as a chart names it: such as "M5 to 5.9", "M-1
    to -0.1" for -1.0 to -0.1, and "M7 or more" for the largest.'''
    floors = np.minimum(np.floor(binned(magnitudes) + 1e-9), 7).astype(int)
    return np.array([band_name(k) for k in floors], dtype=object)


def band_name(k: int) -> str:
    '''The name of the band from magnitude k, a whole number, to under k + 1.'''
    if k >= 7:
        return f'M{k} or more'
    return f'M{k} to {k}.9' if k >= 0 else f'M{k} to -{-k - 1}.1'


def completeness(magnitudes) -> float:
    '''The magnitude from which a catalog is complete, by the maximum curvature method: the most
    frequent magnitude bin, plus MAXC_CORRECTION.'''
    m = binned(magnitudes)
    values, counts = np.unique(np.round(m, 1), return_counts=True)
    return round(float(values[np.argmax(counts)]) + MAXC_CORRECTION, 1)


def b_value(magnitudes, mc: float):
    '''The Gutenberg-Richter b-value of the magnitudes from mc, by Aki's maximum likelihood with
    Utsu's correction for binning, its standard error by Shi and Bolt (1982), and the a-value, so
    that 10 ** (a - b M) earthquakes are M or more; (nan, nan, nan) for fewer than 2 earthquakes.'''
    m = binned(magnitudes)
    m = m[m >= mc - BIN / 2]
    n = len(m)
    if n < 2 or m.mean() <= mc - BIN / 2:
        return math.nan, math.nan, math.nan
    b = math.log10(math.e) / (m.mean() - (mc - BIN / 2))
    se = 2.3 * b * b * math.sqrt(((m - m.mean()) ** 2).sum() / (n * (n - 1)))
    a = math.log10(n) + b * mc
    return b, se, a


def pairs(values, ids) -> pd.Series:
    '''A Regression Chart's series: values indexed by (timestamp, id), the timestamps a day apart
    from EPOCH, which only pair X with Y.'''
    stamps = EPOCH + pd.to_timedelta(np.arange(len(values)), unit='D')
    index = pd.MultiIndex.from_arrays([stamps, list(ids)], names=['timestamp', 'id'])
    return pd.Series(np.asarray(values, dtype=float), index=index)


def sample(seed: int = 7, n: int = 600, b: float = 1.0, mc: float = 5.0) -> pd.DataFrame:
    '''Made-up earthquakes in 2025 whose magnitudes follow Gutenberg-Richter with the b-value
    given, in three regions, for the bricks' fixtures.'''
    rng = np.random.default_rng(seed)
    magnitudes = np.round(mc - BIN / 2 + rng.exponential(math.log10(math.e) / b, n), 1)
    seconds = np.sort(rng.uniform(0, 365 * 86400, n))
    regions = rng.choice(['Japan', 'Indonesia', 'Chile'], n, p=[0.5, 0.3, 0.2])
    return pd.DataFrame({
        'id': [f'sample{i:04d}' for i in range(n)],
        'time': pd.Timestamp('2025-01-01', tz='UTC') + pd.to_timedelta(seconds, unit='s'),
        'latitude': rng.uniform(-40, 45, n).round(3), 'longitude': rng.uniform(120, 160, n).round(3),
        'depth_km': rng.uniform(5, 300, n).round(1), 'magnitude': magnitudes, 'magnitude_type': 'mww',
        'place': [f'Somewhere, {r}' for r in regions], 'region': regions,
    })
