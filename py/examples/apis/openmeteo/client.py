import logging
import re
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from examples.apis.series import from_records, period_start
from examples.utils import web
from examples.utils.frames import encodable

log = logging.getLogger(__name__)

# Open-Meteo's weather APIs: no account or key for non-commercial use, and browsers may call them.
# The archive (ERA5 reanalysis, from 1940) lags by about five days, so the last RECENT_DAYS days
# and the days ahead come from the forecast API, which serves up to FORECAST_DAYS ahead.
FORECAST_URL = 'https://api.open-meteo.com/v1/forecast'
ARCHIVE_URL = 'https://archive-api.open-meteo.com/v1/archive'
GEOCODING_URL = 'https://geocoding-api.open-meteo.com/v1/search'
RECENT_DAYS = 7
FORECAST_DAYS = 16
FIRST_DAY = date(1940, 1, 1)
COORDINATES = re.compile(r'^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$')

_web = web.Client('Open-Meteo', ttl=3600)


def places(name, count=10, country='') -> pd.DataFrame:
    name = (name or '').strip()
    if len(name) < 2:
        raise ValueError('Give at least two letters of a place\'s name, such as Berlin.')
    params = {'name': name, 'count': max(1, min(int(count), 100)), 'language': 'en', 'format': 'json'}
    if country and country.strip():
        params['countryCode'] = country.strip().upper()
    payload = _web.get_json(GEOCODING_URL, f'places named {name}', params=params)
    rows = [{'name': r.get('name'), 'admin1': r.get('admin1') or '', 'country': r.get('country') or '',
             'country_code': r.get('country_code') or '', 'latitude': r.get('latitude'), 'longitude': r.get('longitude'),
             'elevation': r.get('elevation'), 'timezone': r.get('timezone') or '',
             'population': float(r['population']) if r.get('population') is not None else float('nan')}
            for r in payload.get('results') or []]
    if not rows:
        raise LookupError(f"Open-Meteo knows no place named {name}{' in ' + params['countryCode'] if 'countryCode' in params else ''}.")
    return encodable(pd.DataFrame(rows, columns=list(rows[0])))


def location(place):
    '''The (latitude, longitude, name) of place: a name, which Open-Meteo's geocoding finds, or
    coordinates such as 52.52,13.41.'''
    place = (place or '').strip()
    if not place:
        raise ValueError('Give a place: a name, such as Berlin or Paris, France, or coordinates, such as 52.52,13.41.')
    match = COORDINATES.match(place)
    if match:
        latitude, longitude = float(match.group(1)), float(match.group(2))
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ValueError(f'{place} are not coordinates: latitude is from -90 to 90 and longitude from -180 to 180.')
        return latitude, longitude, place
    name, _, country = place.partition(',')
    found = places(name, count=10)
    if country.strip():
        wanted = country.strip().lower()
        matches = found[(found['country'].str.lower() == wanted) | (found['country_code'].str.lower() == wanted) |
                        (found['admin1'].str.lower() == wanted)]
        if matches.empty:
            raise LookupError(f'Open-Meteo knows no place named {name.strip()} in {country.strip()}.')
        found = matches
    first = found.iloc[0]
    return float(first['latitude']), float(first['longitude']), ', '.join(
        p for p in (first['name'], first['admin1'], first['country']) if p)


def _today():
    return datetime.now(timezone.utc).date()


def _spans(start_date, end_date):
    '''The (url, start, end) requests that cover the days: the archive up to RECENT_DAYS ago, the
    forecast after.'''
    if start_date > end_date:
        raise ValueError(f'start_date {start_date} is after end_date {end_date}.')
    today = _today()
    if start_date < FIRST_DAY:
        raise ValueError(f'Open-Meteo has weather from {FIRST_DAY} on.')
    if end_date > today + timedelta(days=FORECAST_DAYS - 1):
        raise ValueError(f'Open-Meteo forecasts {FORECAST_DAYS} days ahead: end_date can be {today + timedelta(days=FORECAST_DAYS - 1)} '
                         'at the latest.')
    split = today - timedelta(days=RECENT_DAYS)
    spans = []
    if start_date < split:
        spans.append((ARCHIVE_URL, start_date, min(end_date, split - timedelta(days=1))))
    if end_date >= split:
        spans.append((FORECAST_URL, max(start_date, split), end_date))
    return spans


def variable_names(variables, defaults):
    '''variables, without blanks or repeats, or defaults when there are none.'''
    names = [v.strip() for v in variables or [] if v and v.strip()] or list(defaults)
    return list(dict.fromkeys(names))


def weather_ts(place, variables, start_date, end_date, hourly) -> pd.Series:
    latitude, longitude, name = location(place)
    kind = 'hourly' if hourly else 'daily'
    records = []
    for url, start, end in _spans(start_date, end_date):
        params = {'latitude': latitude, 'longitude': longitude, kind: ','.join(variables),
                  'start_date': start.isoformat(), 'end_date': end.isoformat()}
        # Hours in UTC; days as the place lives them, from its local midnight
        params.update({'timezone': 'UTC', 'timeformat': 'unixtime'} if hourly else {'timezone': 'auto'})
        payload = _web.get_json(url, f'{kind} weather at {name}', params=params)
        values = payload.get(kind) or {}
        times = values.get('time') or []
        for variable in variables:
            column = values.get(variable)
            if column is None:
                raise LookupError(f'Open-Meteo has no {kind} variable {variable}; see open-meteo.com/en/docs for their names.')
            for when, value in zip(times, column):
                timestamp = pd.Timestamp(when, unit='s', tz='UTC') if hourly else period_start(when)
                records.append((timestamp, variable, None if value is None else float(value)))
    return from_records(records, f'Open-Meteo has no {kind} weather at {name} from {start_date} to {end_date}.')
