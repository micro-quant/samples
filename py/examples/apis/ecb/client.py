import io
import logging
import re
from datetime import date
from typing import List
from urllib.parse import quote

import pandas as pd

from examples.apis.series import from_records, period_start
from examples.utils import web

log = logging.getLogger(__name__)

# The ECB Data Portal's SDMX API: no account or key. Its host hasn't been checked for the
# cross-origin reads a browser needs, so the single-user app leaves these bricks out.
BASE_URL = 'https://data-api.ecb.europa.eu/service'
KEY = re.compile(r'^([A-Za-z0-9_]+)\.([A-Za-z0-9_+.]+)$')
CURRENCY = re.compile(r'^[A-Z]{3}$')
FREQUENCIES = {'D': 'daily', 'M': 'monthly', 'Q': 'quarterly', 'A': 'yearly'}

_web = web.Client('The ECB Data Portal', BASE_URL, ttl=3600)


def _csv(flow, key, start_date, end_date, what):
    params = {'format': 'csvdata', 'startPeriod': start_date.isoformat(), 'endPeriod': end_date.isoformat()}
    try:
        data = _web.get_bytes(f'/data/{quote(flow)}/{quote(key, safe="+.")}', what, params=params,
                              headers={'Accept': 'text/csv'})
    except web.NotFound:
        return pd.DataFrame(columns=['KEY', 'TIME_PERIOD', 'OBS_VALUE'])
    return pd.read_csv(io.BytesIO(data), dtype={'KEY': str, 'TIME_PERIOD': str})


def series_ts(keys: List[str], start_date: date, end_date: date) -> pd.Series:
    keys = list(dict.fromkeys(k.strip() for k in keys or [] if k and k.strip()))
    if not keys:
        raise ValueError('Give at least one series key, such as EXR.D.USD.EUR.SP00.A.')
    if start_date > end_date:
        raise ValueError(f'start_date {start_date} is after end_date {end_date}.')
    records = []
    for key in keys:
        match = KEY.match(key)
        if not match:
            raise ValueError(f"'{key}' isn't a series key: write the dataflow and the key, such as EXR.D.USD.EUR.SP00.A.")
        df = _csv(match[1], match[2], start_date, end_date, f'series {key}')
        # A key with + for several values, or an empty dimension as a wildcard, such as
        # EXR.M..EUR.SP00.A, gives one series each, by the ECB's own key
        several = '+' in key or '' in match[2].split('.')
        for _, row in df.iterrows():
            series = str(row['KEY']) if several and 'KEY' in df.columns else key
            value = row.get('OBS_VALUE')
            records.append((period_start(row['TIME_PERIOD']), series, None if pd.isna(value) else float(value)))
    return from_records(records, f"The ECB has no observations of {', '.join(keys)} from {start_date} to {end_date}.")


def exchange_rates_ts(currencies: List[str], start_date: date, end_date: date, frequency: str = 'D') -> pd.Series:
    codes = list(dict.fromkeys(c.strip().upper() for c in currencies or [] if c and c.strip()))
    if not codes:
        raise ValueError('Give at least one currency code, such as USD.')
    bad = [c for c in codes if not CURRENCY.match(c) or c == 'EUR']
    if bad:
        raise ValueError(f"{', '.join(bad)} isn't a currency the ECB sets a euro rate for: give 3-letter codes other than EUR.")
    frequency = (frequency or 'D').strip().upper()
    if frequency not in FREQUENCIES:
        raise ValueError(f"frequency should be one of {', '.join(FREQUENCIES)}, not '{frequency}'.")
    # SP00: the spot rate; A: the day's rate, or the average over a longer period
    key = f"{frequency}.{'+'.join(codes)}.EUR.SP00.A"
    df = _csv('EXR', key, start_date, end_date, f'euro rates for {", ".join(codes)}')
    records = []
    for _, row in df.iterrows():
        currency = str(row.get('CURRENCY') or row['KEY'].split('.')[2])
        value = row.get('OBS_VALUE')
        records.append((period_start(row['TIME_PERIOD']), currency, None if pd.isna(value) else float(value)))
    return from_records(records, f"The ECB has no {FREQUENCIES[frequency]} euro rates for {', '.join(codes)} from "
                                 f'{start_date} to {end_date}.')
