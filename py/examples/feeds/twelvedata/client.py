import json
import logging
import math
import os
import pandas as pd
import requests

from datetime import date, datetime, timedelta
from typing import List
from cachetools import LRUCache

log = logging.getLogger(__name__)

# Twelve Data's REST API, which browsers may call. Its free plan needs the user's own key and gives
# 8 credits a minute and 800 a day; a time_series request costs a credit per ticker.
BASE_URL = 'https://api.twelvedata.com'
TIMEOUT_SECONDS = 10  # per request to Twelve Data
API_KEY_VARIABLE = 'TWELVEDATA_API_KEY'  # the workspace variable that holds the user's key
KEY_URL = 'https://twelvedata.com/pricing'
MAX_BARS = 5000  # per ticker and request, as Twelve Data allows
DAILY, HOURLY = '1day', '1h'

# The fields the price bricks return, in this order, as in the yfinance feeds; the ta bricks read 'Volume' with a capital V
PRICE_FIELDS = ['open', 'high', 'low', 'close', 'Volume']
VALUE_FIELDS = {'open': 'open', 'high': 'high', 'low': 'low', 'close': 'close', 'volume': 'Volume'}


def _stack(df):
    '''DataFrame.stack of the last column level without pandas' FutureWarning; NaN values are kept.'''
    try:
        return df.stack(future_stack=True)
    except TypeError:  # pandas < 2.1 has no future_stack
        return df.stack(dropna=False)


def _redact(text, secret):
    return text.replace(secret, '***') if secret else text


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _time_series(symbols: List[str], start: str, end: str, interval: str) -> dict:
    '''{symbol: Twelve Data's answer for it} from one time_series request for every symbol.

    The key goes in a header, so that it stays out of URLs and error messages. Without a key the
    request still goes out, and Twelve Data's refusal says which variable to set.
    '''
    key = os.getenv(API_KEY_VARIABLE, '')
    params = dict(symbol=','.join(symbols), interval=interval, start_date=start, end_date=end,
                  outputsize=MAX_BARS, adjust='none')
    if interval == HOURLY:
        params['timezone'] = 'UTC'
    try:
        response = requests.get(BASE_URL + '/time_series', params=params, timeout=TIMEOUT_SECONDS,
                                headers={'Authorization': f'apikey {key}'} if key else None)
    except requests.RequestException as err:
        raise RuntimeError(f"Twelve Data could not be reached: {_redact(str(err), key)}") from err
    try:
        payload = json.loads(response.text)
    except ValueError as err:
        raise RuntimeError(f"Twelve Data returned HTTP {response.status_code} and a response that isn't JSON: "
                           f"{_redact(response.text[:300], key)}") from err
    if not isinstance(payload, dict):
        raise RuntimeError(f"Twelve Data returned an unexpected response: {_redact(response.text[:300], key)}")
    # An error for the whole request, or for the only symbol; a batch reports each symbol's error inside
    if payload.get('status') == 'error':
        code = payload.get('code') or response.status_code
        message = _redact(str(payload.get('message') or response.text[:300]), key)
        if code == 401:
            if not key:
                raise RuntimeError(f"Twelve Data needs an API key: set the {API_KEY_VARIABLE} workspace variable to "
                                   f"your own key. A free one is at {KEY_URL}.")
            raise RuntimeError(f"Twelve Data rejected the API key in {API_KEY_VARIABLE}: {message}")
        if code == 429:
            raise RuntimeError(f"Twelve Data's rate limit was reached: {message}")
        if len(symbols) > 1 or code not in (400, 403, 404):
            raise RuntimeError(f"Twelve Data returned error {code}: {message}")
        return {symbols[0]: payload}
    if response.status_code != 200:
        raise RuntimeError(f"Twelve Data returned HTTP {response.status_code}: {_redact(response.text[:300], key)}")
    return {symbols[0]: payload} if len(symbols) == 1 else payload


class _MarketDataClient:
    def __init__(self):
        log.debug('Creating Twelve Data MarketDataClient')
        self.cache = LRUCache(64)

    def _bars(self, symbol: str, answer, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        '''The bars of one symbol from start to end (excluded), indexed by timestamp; empty when it has none.'''
        if not isinstance(answer, dict):
            raise LookupError(f"Twelve Data returned nothing for '{symbol}'.")
        if answer.get('status') == 'error':
            message = str(answer.get('message', ''))
            if 'No data is available' in message:
                return pd.DataFrame(columns=PRICE_FIELDS, dtype=float)
            raise LookupError(f"Twelve Data has no prices for '{symbol}': {message}")
        values = answer.get('values') or []
        if len(values) >= MAX_BARS:
            raise ValueError(f"Twelve Data returns at most {MAX_BARS} bars per ticker and request: ask for a "
                             f"shorter range for '{symbol}'.")
        df = pd.DataFrame([{field: _number(v.get(name)) for name, field in VALUE_FIELDS.items()} for v in values],
                          columns=PRICE_FIELDS, dtype=float)
        df.index = pd.to_datetime([v.get('datetime') for v in values]).tz_localize('UTC')
        df = df[(df.index >= start) & (df.index < end)]
        return df[~df.index.duplicated()].sort_index()

    def _get_prices(self, ids: List[str], start_date: date, end_date: date, interval: str) -> pd.DataFrame:
        '''Prices indexed by every (timestamp, id) pair, with the PRICE_FIELDS columns and NaN where a ticker has no bar.

        Raises LookupError when there are none. One request fetches every ticker that isn't cached.
        Each ticker's bars are cached for the rest of the hour; failures and empty results are not cached.
        '''
        ids = list(dict.fromkeys(ids))  # an id given twice
        if not ids:
            raise ValueError("ids is empty: give at least one Twelve Data symbol, such as AAPL.")
        if start_date > end_date:
            raise ValueError(f"start_date {start_date} is after end_date {end_date}.")
        start, end = start_date.isoformat(), (end_date + timedelta(days=1)).isoformat()  # Twelve Data's end is excluded
        date_hour_string = datetime.now().strftime("%Y-%m-%d_%H")  # this is needed to make sure we get new data every hour
        keys = {id: (id.upper(), interval, start, end, date_hour_string) for id in ids}
        bars = {id: self.cache[keys[id]] for id in ids if keys[id] in self.cache}
        missing = [id for id in ids if id not in bars]
        if missing:
            log.debug(f'Cache miss for {missing}')
            answers = _time_series(list(dict.fromkeys(id.upper() for id in missing)), start, end, interval)
            answers = {str(symbol).upper(): answer for symbol, answer in answers.items()}
            for id in missing:
                df = self._bars(id, answers.get(id.upper()), pd.Timestamp(start, tz='UTC'), pd.Timestamp(end, tz='UTC'))
                if not df.empty:
                    self.cache[keys[id]] = df
                bars[id] = df
        frames = [df.assign(id=id) for id, df in bars.items() if not df.empty]
        if not frames:
            raise LookupError(f"Twelve Data returned no {'daily' if interval == DAILY else 'hourly'} prices for "
                              f"{', '.join(ids)} from {start_date} to {end_date}: no trading on those dates.")
        df = pd.concat(frames).rename_axis('timestamp').set_index('id', append=True)[PRICE_FIELDS]
        timestamps = df.index.get_level_values('timestamp').unique().sort_values()
        return df.reindex(pd.MultiIndex.from_product((timestamps, ids), names=['timestamp', 'id']))

    def _flatten(self, df: pd.DataFrame) -> pd.Series:
        '''One series indexed by (timestamp, '<id>.<field>') from prices indexed by (timestamp, id).'''
        ts = _stack(df).dropna()
        ts.index = pd.MultiIndex.from_arrays(
            (ts.index.get_level_values(0), [f'{id}.{field}' for _, id, field in ts.index]), names=['timestamp', 'id'])
        return ts

    def get_close_ts(self, ids: List[str], start_date: date, end_date: date) -> pd.Series:
        return self._get_prices(ids, start_date, end_date, DAILY)['close']

    def get_hloc_ts(self, ids: List[str], start_date: date, end_date: date) -> pd.Series:
        return self._flatten(self._get_prices(ids, start_date, end_date, DAILY))

    def get_hloc_hourly_ts(self, ids: List[str], start_date: date, end_date: date) -> pd.Series:
        return self._flatten(self._get_prices(ids, start_date, end_date, HOURLY))

_client = None

def instance() -> _MarketDataClient:
    global _client
    if _client is None:
        _client = _MarketDataClient()
    return _client
