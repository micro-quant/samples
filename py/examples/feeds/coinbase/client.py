import json
import logging
import math
import pandas as pd
import requests

from datetime import date, datetime, time, timezone
from typing import List
from urllib.parse import quote
from cachetools import LRUCache

log = logging.getLogger(__name__)

# The public market data of the Coinbase Exchange: no account or key, and browsers may call it
BASE_URL = 'https://api.exchange.coinbase.com'
TIMEOUT_SECONDS = 10  # per request to Coinbase
DAY, HOUR = 86400, 3600  # candle sizes, in seconds
MAX_CANDLES = 300  # per request, as Coinbase allows
MAX_PAGES = 50  # requests per product: about 41 years of daily candles or 625 days of hourly ones

# The fields the price bricks return, in this order, as in the yfinance feeds; the ta bricks read 'Volume' with a capital V
PRICE_FIELDS = ['open', 'high', 'low', 'close', 'Volume']
# The order of the values in a Coinbase candle, after its start time
CANDLE_FIELDS = ['low', 'high', 'open', 'close', 'Volume']


def _stack(df):
    '''DataFrame.stack of the last column level without pandas' FutureWarning; NaN values are kept.'''
    try:
        return df.stack(future_stack=True)
    except TypeError:  # pandas < 2.1 has no future_stack
        return df.stack(dropna=False)


def _message(response):
    '''The message of a Coinbase error, or the start of the response.'''
    try:
        message = json.loads(response.text).get('message')
    except (ValueError, AttributeError):
        message = None
    return message or response.text[:300]


def _get(path, what, params=None, not_found=None):
    '''The JSON Coinbase returns for path. Raises LookupError with not_found on HTTP 404, and RuntimeError on other failures.'''
    try:
        response = requests.get(BASE_URL + path, params=params, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as err:
        raise RuntimeError(f"Coinbase could not be reached for {what}: {err}") from err
    if response.status_code == 404:
        raise LookupError(not_found or f"Coinbase has no {what}.")
    if response.status_code == 429:
        raise RuntimeError(f"Coinbase's rate limit was reached while getting {what}; try again in a few seconds.")
    if response.status_code != 200:
        raise RuntimeError(f"Coinbase returned HTTP {response.status_code} for {what}: {_message(response)}")
    try:
        return json.loads(response.text)
    except ValueError as err:
        raise RuntimeError(f"Coinbase returned a response that isn't JSON for {what}: {response.text[:300]}") from err


def _seconds(day: date, at: time = time()) -> int:
    return int(datetime.combine(day, at, tzinfo=timezone.utc).timestamp())


def _iso(seconds: int) -> str:
    return datetime.fromtimestamp(seconds, tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


class _MarketDataClient:
    def __init__(self):
        log.debug('Creating Coinbase MarketDataClient')
        self.cache = LRUCache(64)

    def _candles(self, id: str, start: int, end: int, granularity: int) -> dict:
        '''The candles of one product that start from start to end, both included, by start time.

        Coinbase returns at most MAX_CANDLES candles a request, newest first, and none for a period
        without trades, so the range is fetched in pages.
        '''
        candles = {}
        page_start = start
        while page_start <= end:
            page_end = min(end, page_start + (MAX_CANDLES - 1) * granularity)
            params = dict(granularity=granularity, start=_iso(page_start), end=_iso(page_end))
            for candle in _get(f'/products/{quote(id.upper(), safe="")}/candles', f"the candles of {id}", params,
                               not_found=f"Coinbase has no product '{id}'. The products brick lists them, such as BTC-USD."):
                if start <= candle[0] <= end:
                    candles[candle[0]] = candle[1:6]
            page_start = page_end + granularity
        return candles

    def _get_prices(self, ids: List[str], start_date: date, end_date: date, granularity: int) -> pd.DataFrame:
        '''Prices indexed by every (timestamp, id) pair, with the PRICE_FIELDS columns and NaN where a product has no candle.

        Raises LookupError when there are none. Each product's candles are cached for the rest of the
        hour; failures and empty results are not cached.
        '''
        ids = list(dict.fromkeys(ids))  # an id given twice
        if not ids:
            raise ValueError("ids is empty: give at least one Coinbase product id, such as BTC-USD.")
        if start_date > end_date:
            raise ValueError(f"start_date {start_date} is after end_date {end_date}.")
        start = _seconds(start_date)
        end = _seconds(end_date) if granularity == DAY else _seconds(end_date, time(23))
        end = min(end, int(datetime.now(timezone.utc).timestamp()) // granularity * granularity)  # no candles start later
        pages = math.ceil(((end - start) // granularity + 1) / MAX_CANDLES)
        if pages > MAX_PAGES:
            days = MAX_PAGES * MAX_CANDLES * granularity // DAY
            raise ValueError(f"The range from {start_date} to {end_date} is too long: ask for at most {days} days of "
                             f"{'daily' if granularity == DAY else 'hourly'} prices at a time.")
        date_hour_string = datetime.now().strftime("%Y-%m-%d_%H")  # this is needed to make sure we get new data every hour
        frames = []
        for id in ids:
            cache_key = (id.upper(), granularity, start, end, date_hour_string)
            candles = self.cache.get(cache_key)
            if candles is None:
                log.debug(f'Cache miss for {cache_key}')
                candles = self._candles(id, start, end, granularity)
                if candles:
                    self.cache[cache_key] = candles
            if candles:
                df = pd.DataFrame.from_dict(candles, orient='index', columns=CANDLE_FIELDS)
                df.index = pd.to_datetime(df.index, unit='s', utc=True)
                frames.append(df.assign(id=id))
        if not frames:
            interval = 'daily' if granularity == DAY else 'hourly'
            raise LookupError(f"Coinbase returned no {interval} prices for {', '.join(ids)} from {start_date} to "
                              f"{end_date}: the products had no trades then.")
        df = pd.concat(frames).rename_axis('timestamp').set_index('id', append=True)[PRICE_FIELDS].astype(float)
        timestamps = df.index.get_level_values('timestamp').unique().sort_values()
        return df.reindex(pd.MultiIndex.from_product((timestamps, ids), names=['timestamp', 'id']))

    def _flatten(self, df: pd.DataFrame) -> pd.Series:
        '''One series indexed by (timestamp, '<id>.<field>') from prices indexed by (timestamp, id).'''
        ts = _stack(df).dropna()
        ts.index = pd.MultiIndex.from_arrays(
            (ts.index.get_level_values(0), [f'{id}.{field}' for _, id, field in ts.index]), names=['timestamp', 'id'])
        return ts

    def get_close_ts(self, ids: List[str], start_date: date, end_date: date) -> pd.Series:
        return self._get_prices(ids, start_date, end_date, DAY)['close']

    def get_hloc_ts(self, ids: List[str], start_date: date, end_date: date) -> pd.Series:
        return self._flatten(self._get_prices(ids, start_date, end_date, DAY))

    def get_hloc_hourly_ts(self, ids: List[str], start_date: date, end_date: date) -> pd.Series:
        return self._flatten(self._get_prices(ids, start_date, end_date, HOUR))

    def get_products(self, quote_currency: str) -> pd.DataFrame:
        '''The products that trade now, indexed by id; only those quoted in quote_currency unless it is empty.'''
        date_hour_string = datetime.now().strftime("%Y-%m-%d_%H")
        products = self.cache.get(('products', date_hour_string))
        if products is None:
            products = _get('/products', 'the product list')
            self.cache[('products', date_hour_string)] = products
        rows = [dict(id=p.get('id') or '', base_currency=p.get('base_currency') or '',
                     quote_currency=p.get('quote_currency') or '', display_name=p.get('display_name') or '')
                for p in products
                if p.get('status') == 'online' and not p.get('trading_disabled')
                and (not quote_currency or (p.get('quote_currency') or '').upper() == quote_currency.upper())]
        if not rows:
            raise LookupError(f"Coinbase trades no products quoted in '{quote_currency}', such as USD, EUR or BTC.")
        return pd.DataFrame(rows).set_index('id').sort_index()

_client = None

def instance() -> _MarketDataClient:
    global _client
    if _client is None:
        _client = _MarketDataClient()
    return _client
