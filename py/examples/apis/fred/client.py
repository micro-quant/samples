import logging
import os
from datetime import date
from typing import List

import pandas as pd

from examples.apis.series import from_records, period_start
from examples.utils import web
from examples.utils.frames import encodable

log = logging.getLogger(__name__)

# The FRED API of the Federal Reserve Bank of St. Louis, with the user's own key in a declared
# secret. FRED puts the key in the URL and doesn't answer a browser's cross-origin requests, so the
# single-user app leaves these bricks out.
BASE_URL = 'https://api.stlouisfed.org/fred'
API_KEY_VARIABLE = 'FRED_API_KEY'
KEY_URL = 'https://fred.stlouisfed.org/docs/api/api_key.html'
MAX_OBSERVATIONS = 100000


def _key():
    return os.getenv(API_KEY_VARIABLE, '')


_web = web.Client('FRED', BASE_URL, ttl=3600, secrets=lambda: [_key()])


def _get(path, what, params):
    key = _key()
    if not key:
        raise ConnectionError(f'FRED needs an API key: set the {API_KEY_VARIABLE} secret to your own. A free one is at '
                              f'{KEY_URL}.')
    # The answers depend on the key only in whether FRED gives them, so the cache keeps them by
    # their parameters without it
    cache_key = ('fred', path, tuple(sorted(params.items())))
    if cache_key in _web.cache:
        return _web.cache[cache_key]
    payload = _web.get_json(path, what, params={**params, 'api_key': key, 'file_type': 'json'}, cache=False)
    _web.cache[cache_key] = payload
    return payload


def series_ts(series_ids: List[str], start_date: date, end_date: date) -> pd.Series:
    ids = list(dict.fromkeys(s.strip().upper() for s in series_ids or [] if s and s.strip()))
    if not ids:
        raise ValueError('Give at least one series id, such as GDP, UNRATE or DGS10; the search brick finds them.')
    if start_date > end_date:
        raise ValueError(f'start_date {start_date} is after end_date {end_date}.')
    records = []
    for series in ids:
        payload = _get('/series/observations', f'series {series}', {
            'series_id': series, 'observation_start': start_date.isoformat(), 'observation_end': end_date.isoformat(),
            'limit': MAX_OBSERVATIONS})
        for o in payload.get('observations') or []:
            value = o.get('value')
            records.append((period_start(o['date']), series, None if value in (None, '', '.') else float(value)))
    return from_records(records, f"FRED has no observations of {', '.join(ids)} from {start_date} to {end_date}.")


def search(text, count=20) -> pd.DataFrame:
    text = (text or '').strip()
    if not text:
        raise ValueError('Give words to search for, such as unemployment rate.')
    payload = _get('/series/search', f'series about {text}', {'search_text': text, 'limit': max(1, min(int(count), 1000)),
                                                               'order_by': 'popularity', 'sort_order': 'desc'})
    rows = [{'series_id': s.get('id'), 'title': s.get('title'), 'frequency': s.get('frequency'), 'units': s.get('units'),
             'seasonal_adjustment': s.get('seasonal_adjustment'), 'observation_start': s.get('observation_start'),
             'observation_end': s.get('observation_end'), 'last_updated': s.get('last_updated'),
             'popularity': s.get('popularity')} for s in payload.get('seriess') or []]
    df = pd.DataFrame(rows, columns=['series_id', 'title', 'frequency', 'units', 'seasonal_adjustment', 'observation_start',
                                     'observation_end', 'last_updated', 'popularity'])
    return encodable(df.set_index('series_id'))
