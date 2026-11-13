import logging
import re
from typing import Dict
from urllib.parse import quote

import pandas as pd

from examples.apis.series import from_records, period_start
from examples.utils import web

log = logging.getLogger(__name__)

# Eurostat's dissemination API, in JSON-stat 2.0: no account or key. Its host hasn't been checked
# for the cross-origin reads a browser needs, so the single-user app leaves these bricks out.
BASE_URL = 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0'
DATASET = re.compile(r'^[A-Za-z0-9_$]+$')
EUROSTAT_PERIOD = re.compile(r'^(\d{4})([MQSW])(\d{1,2})$')

_web = web.Client('Eurostat', BASE_URL, ttl=3600)


def _period(code):
    '''A period as Eurostat writes it, 2024-01, 2024-Q1 or 2024M01, as a timestamp.'''
    match = EUROSTAT_PERIOD.match(code)
    if match:
        code = f'{match[1]}{match[2]}{match[3]}' if match[2] in 'MW' else f'{match[1]}-{match[2]}{match[3]}'
        if match[2] == 'W':
            code = f'{match[1]}-W{int(match[3]):02d}'
    return period_start(code)


def _categories(dimension):
    '''A dimension's codes, in their order.'''
    index = (dimension.get('category') or {}).get('index') or {}
    if isinstance(index, list):
        return index
    return [code for code, _ in sorted(index.items(), key=lambda kv: kv[1])]


def dataset_ts(dataset: str, filters: Dict[str, str] = None, start_period: str = '', end_period: str = '') -> pd.Series:
    dataset = (dataset or '').strip()
    if not DATASET.match(dataset):
        raise ValueError(f"'{dataset}' isn't a dataset's code, such as prc_hicp_manr or nama_10_gdp.")
    params = [('format', 'JSON'), ('lang', 'EN')]
    for name, values in (filters or {}).items():
        for value in str(values).split(','):
            if value.strip():
                params.append((name.strip(), value.strip()))
    if start_period:
        params.append(('sinceTimePeriod', start_period.strip()))
    if end_period:
        params.append(('untilTimePeriod', end_period.strip()))
    payload = _web.get_json(f'/data/{quote(dataset)}', f'dataset {dataset}', params=params)
    ids, sizes = payload.get('id') or [], payload.get('size') or []
    dimensions = payload.get('dimension') or {}
    time = ((payload.get('role') or {}).get('time') or ['time'])[0]
    if time not in ids:
        raise RuntimeError(f'Eurostat answered dataset {dataset} without a time dimension.')
    codes = [_categories(dimensions.get(d) or {}) for d in ids]
    varying = [i for i, (d, size) in enumerate(zip(ids, sizes)) if size > 1 and d != time]
    at = ids.index(time)
    values = payload.get('value') or {}
    items = values.items() if isinstance(values, dict) else enumerate(values)
    records = []
    for flat, value in items:
        flat = int(flat)
        position = []
        for size in reversed(sizes):  # row-major, the last dimension fastest
            position.append(flat % size)
            flat //= size
        position.reverse()
        series = '.'.join(codes[i][position[i]] for i in varying) or dataset
        records.append((_period(codes[at][position[at]]), series, None if value is None else float(value)))
    return from_records(records, f'Eurostat has no values of {dataset} for these filters and periods.')
