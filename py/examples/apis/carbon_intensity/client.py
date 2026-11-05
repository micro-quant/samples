import datetime
import logging

import pandas as pd

from examples.apis.series import stacked
from examples.utils import web

log = logging.getLogger(__name__)

# The Carbon Intensity API of National Energy System Operator (NESO), with Environmental Defense
# Fund Europe, Oxford University and WWF: the carbon intensity of Great Britain's electricity,
# each half hour, forecast and actual. No account or key, and any site may read it. Its data is
# under CC BY 4.0. It refuses a range of 31 days or more (HTTP 400), so each request asks for
# at most 30 whole days, and each answer starts with the half hour that ends at its start.
BASE_URL = 'https://api.carbonintensity.org.uk'
MAX_DAYS = 30
FIRST_DAY = datetime.date(2017, 9, 26)  # its first half hour with an actual

_web = web.Client('The Carbon Intensity API', BASE_URL, ttl=3600)


def intensity_ts(start, end) -> pd.Series:
    start, end = _date(start, 'start'), _date(end, 'end')
    if start > end:
        raise ValueError(f'start {start} is after end {end}.')
    if start < FIRST_DAY:
        raise ValueError(f'The Carbon Intensity API starts on {FIRST_DAY}; give a start from then.')
    rows, day = [], start
    while day <= end:
        last = min(end, day + datetime.timedelta(days=MAX_DAYS - 1))
        path = f'/intensity/{day.isoformat()}T00:00Z/{(last + datetime.timedelta(days=1)).isoformat()}T00:00Z'
        payload = _web.get_json(path, f"Great Britain's carbon intensity from {day} to {last}")
        items = payload.get('data') if isinstance(payload, dict) else None
        for item in items or []:
            intensity = item.get('intensity') or {}
            rows.append((item.get('from'), intensity.get('forecast'), intensity.get('actual')))
        day = last + datetime.timedelta(days=1)
    df = pd.DataFrame(rows, columns=['timestamp', 'Forecast', 'Actual'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, format='%Y-%m-%dT%H:%MZ', errors='coerce')
    first, after = pd.Timestamp(start, tz='UTC'), pd.Timestamp(end + datetime.timedelta(days=1), tz='UTC')
    df = df.dropna(subset=['timestamp'])
    df = df[(df['timestamp'] >= first) & (df['timestamp'] < after)].drop_duplicates('timestamp', keep='last')
    if df.empty or df[['Forecast', 'Actual']].isna().all().all():
        raise LookupError(f"The Carbon Intensity API has no half hours from {start} to {end}.")
    return stacked(df.set_index('timestamp')[['Forecast', 'Actual']].astype(float))


def _date(value, name) -> datetime.date:
    if value is None or value == '':
        raise ValueError(f'Give {name}, a date such as 2025-01-06.')
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert('UTC')
    return stamp.date()
