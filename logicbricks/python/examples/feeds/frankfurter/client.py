import json
import logging
import re
import pandas as pd
import requests

from datetime import date, datetime, timezone
from typing import List
from cachetools import LRUCache

log = logging.getLogger(__name__)

# The ECB's reference rates through the Frankfurter API: no account or key, and browsers may call it.
# v1 serves the ECB's rates only and is frozen.
BASE_URL = 'https://api.frankfurter.dev/v1'
TIMEOUT_SECONDS = 10  # per request to Frankfurter
PAIR = re.compile(r'^([A-Z]{3})/?([A-Z]{3})$')


def _stack(df):
    '''DataFrame.stack of the last column level without pandas' FutureWarning; NaN values are kept.'''
    try:
        return df.stack(future_stack=True)
    except TypeError:  # pandas < 2.1 has no future_stack
        return df.stack(dropna=False)


def _message(response):
    '''The message of a Frankfurter error, or the start of the response.'''
    try:
        message = json.loads(response.text).get('message')
    except (ValueError, AttributeError):
        message = None
    return message or response.text[:300]


def _get(path, what, params=None, not_found=''):
    '''The JSON Frankfurter returns for path. Raises LookupError on HTTP 404, ending with not_found, and RuntimeError on other failures.'''
    try:
        response = requests.get(BASE_URL + path, params=params, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as err:
        raise RuntimeError(f"Frankfurter could not be reached for {what}: {err}") from err
    if response.status_code == 404:
        raise LookupError(f"Frankfurter has no {what}: {_message(response)}.{not_found}")
    if response.status_code != 200:
        raise RuntimeError(f"Frankfurter returned HTTP {response.status_code} for {what}: {_message(response)}")
    try:
        return json.loads(response.text)
    except ValueError as err:
        raise RuntimeError(f"Frankfurter returned a response that isn't JSON for {what}: {response.text[:300]}") from err


def _parse_pair(pair: str):
    '''('EUR', 'USD') from 'EURUSD', 'EUR/USD' or 'eurusd'.'''
    match = PAIR.match(pair.strip().upper())
    if not match:
        raise ValueError(f"'{pair}' is not a currency pair: write it as two currency codes, such as EURUSD or EUR/USD.")
    if match[1] == match[2]:
        raise ValueError(f"'{pair}' has the same currency twice.")
    return match[1], match[2]


class _FxClient:
    def __init__(self):
        log.debug('Creating Frankfurter FxClient')
        self.cache = LRUCache(28)

    def _euro_rates(self, currencies: List[str], start_date: date, end_date: date) -> pd.DataFrame:
        '''Units of each currency per euro, one row per business day from start_date to end_date.'''
        rates = {}
        end_date = min(end_date, datetime.now(timezone.utc).date())  # no rates later
        if start_date <= end_date:
            # One request for any range: Frankfurter returns daily rates even for decades
            payload = _get(f'/{start_date.isoformat()}..{end_date.isoformat()}',
                           f"rates for {', '.join(currencies)} from {start_date} to {end_date}",
                           dict(base='EUR', symbols=','.join(currencies)),
                           not_found=" The currencies brick lists the currency codes; the ECB's rates start on 1999-01-04.")
            for day, day_rates in (payload.get('rates') or {}).items():
                day = date.fromisoformat(day)
                # Frankfurter starts on the last business day before a weekend or holiday
                if start_date <= day <= end_date:
                    rates[day] = day_rates
        df = pd.DataFrame.from_dict(rates, orient='index', columns=currencies, dtype=float).sort_index()
        df['EUR'] = 1.0
        return df

    def get_fx_ts(self, pairs: List[str], start_date: date, end_date: date) -> pd.Series:
        '''Daily rates indexed by (timestamp, pair); raises LookupError when there are none.

        Results are cached for the rest of the hour. Failures and empty results are not cached.
        '''
        pairs = list(dict.fromkeys(pairs))  # a pair given twice
        if not pairs:
            raise ValueError("pairs is empty: give at least one currency pair, such as EURUSD.")
        if start_date > end_date:
            raise ValueError(f"start_date {start_date} is after end_date {end_date}.")
        parsed = [_parse_pair(pair) for pair in pairs]
        currencies = sorted({c for pair in parsed for c in pair} - {'EUR'})
        date_hour_string = datetime.now().strftime("%Y-%m-%d_%H")  # this is needed to make sure we get new data every hour
        cache_key = (tuple(currencies), start_date, end_date, date_hour_string)
        euro_rates = self.cache.get(cache_key)
        if euro_rates is None:
            log.debug(f'Cache miss for {cache_key}')
            euro_rates = self._euro_rates(currencies, start_date, end_date)
            if euro_rates.empty:
                raise LookupError(f"Frankfurter returned no rates for {', '.join(pairs)} from {start_date} to "
                                  f"{end_date}: the ECB publishes them on business days only.")
            self.cache[cache_key] = euro_rates
        # Units of the second currency per unit of the first, crossed through the euro
        df = pd.DataFrame({pair: euro_rates[quote] / euro_rates[base] for pair, (base, quote) in zip(pairs, parsed)})
        df.index = pd.to_datetime(df.index).tz_localize('UTC')
        df.index.name = 'timestamp'
        df.columns.name = 'id'
        return _stack(df)

    def get_currencies(self) -> pd.DataFrame:
        date_hour_string = datetime.now().strftime("%Y-%m-%d_%H")
        currencies = self.cache.get(('currencies', date_hour_string))
        if currencies is None:
            currencies = _get('/currencies', 'the currency list')
            self.cache[('currencies', date_hour_string)] = currencies
        df = pd.DataFrame({'name': [str(name) for name in currencies.values()]}, index=list(currencies.keys()))
        df.index.name = 'currency'
        return df.sort_index()

_client = None

def instance() -> _FxClient:
    global _client
    if _client is None:
        _client = _FxClient()
    return _client
