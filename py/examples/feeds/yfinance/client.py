import pandas as pd
import yfinance as _yf
import logging
import math
from examples.utils.df.complete_multiindex import complete_multiindex

from datetime import datetime, timedelta, date
from typing import List
from cachetools import LRUCache

log = logging.getLogger(__name__)

FIELDS = {
    'Date': 'timestamp', # this is needed for daily data
    'Datetime': 'timestamp', # this is needed for hourly data
    'Open': 'open',
    'High': 'high',
    'Low': 'low',
    'Close': 'close',
    'Ticker': 'id'
}

# The fields the price bricks return, in this order; the ta bricks read 'Volume' with a capital V
PRICE_FIELDS = ['open', 'high', 'low', 'close', 'Volume']
TIMEOUT_SECONDS = 10  # per request to Yahoo Finance


def _stack(df):
    '''DataFrame.stack of the last column level without pandas' FutureWarning; NaN values are kept.'''
    try:
        return df.stack(future_stack=True)
    except TypeError:  # pandas < 2.1 has no future_stack
        return df.stack(dropna=False)


def _utc_timestamps(timestamps, interval):
    '''The bars' timestamps in UTC: daily bars at midnight UTC of their trading date, other bars at their instant.

    yfinance stamps one ticker's daily bars at midnight in the exchange's time zone, and drops the time
    zone of several tickers' daily bars (yfinance 1.7.0). Both carry the trading date in the exchange's
    time zone, which is kept here, so the same ticker lines up whether it is asked alone or in a list.
    Intraday bars keep their time zone in both cases.
    '''
    ts = pd.DatetimeIndex(timestamps)
    if interval[-1] in ('m', 'h'):
        return ts.tz_localize('UTC') if ts.tz is None else ts.tz_convert('UTC')
    if ts.tz is not None:
        ts = ts.tz_localize(None)  # the wall-clock time in the exchange's time zone
    # normalize: a midnight that doesn't exist on a DST change is shifted to 01:00 by yfinance
    return ts.normalize().tz_localize('UTC')


def _yf_errors(ids):
    '''The reasons yfinance recorded for the tickers it failed to download, if any.'''
    shared = getattr(_yf, 'shared', None)
    errors = getattr(shared, '_ERRORS', None)
    if not isinstance(errors, dict):
        return ''
    reasons = [f'{id}: {errors[id.upper()]}' for id in ids if id.upper() in errors]
    return '; '.join(reasons)


def _fill_missing(df):
    '''Fills NaN so that each column holds one type the worker can encode.

    Text columns get '', bool columns False; numeric columns keep NaN. A column that mixes text
    with other values becomes text.
    '''
    df = df.copy()
    for col in df.columns:
        # Text is object in pandas 2, and pandas 3's str
        if df[col].dtype != object and not isinstance(df[col].dtype, pd.StringDtype):
            continue
        values = df[col].dropna()
        if values.empty:
            df[col] = ''
        elif all(isinstance(v, bool) for v in values):
            df[col] = df[col].fillna(False).astype(bool)
        elif all(isinstance(v, str) for v in values):
            df[col] = df[col].fillna('')
        elif all(isinstance(v, (int, float)) for v in values):
            df[col] = df[col].astype(float)
        else:
            df[col] = [v if isinstance(v, str) else '' if pd.isna(v) else str(v) for v in df[col]]
    return df


class _MarketDataClient:
    def __init__(self):
        log.debug('Creating MarketDataClient')
        self.cache = LRUCache(28)

    def _get_ts(self, ids: List[str], start_date: date, end_date: date) -> pd.DataFrame:
        return self._get_prices(ids, start_date, end_date, '1d', ())

    def _get_hourly_ts(self, ids: List[str], start_date: date, end_date: date) -> pd.DataFrame:
        return self._get_prices(ids, start_date, end_date, '1h', ('hourly',))

    def _get_prices(self, ids: List[str], start_date: date, end_date: date, interval: str, cache_prefix: tuple) -> pd.DataFrame:
        '''Prices indexed by (timestamp, id) with the PRICE_FIELDS columns; raises LookupError when there are none.

        Results are cached for the rest of the hour. Failures and empty results are not cached.
        '''
        date_hour_string = datetime.now().strftime("%Y-%m-%d_%H") # this is needed to make sure we get new data every hour
        start_str = start_date.strftime("%Y-%m-%d")
        end_str = (end_date + timedelta(days=1)).strftime("%Y-%m-%d") # adds 1 day b/c yfinance end is exclusive
        cache_key = cache_prefix + (",".join(ids), start_str, end_str, date_hour_string)
        df = self.cache.get(cache_key)
        if df is None:
            log.debug(f'Cache miss for {cache_key}')
            df, error = self._download(ids, start_str, end_str, interval)
            if df.empty:
                reason = str(error) if error is not None else _yf_errors(ids)
                raise LookupError(f"yfinance returned no {interval} prices for {', '.join(ids)} from {start_date} "
                                  f"to {end_date} (an unknown ticker, no trading on those dates, or Yahoo Finance "
                                  f"could not be reached)" + (f": {reason}" if reason else "")) from error
            self.cache[cache_key] = df
        return df

    def _download(self, ids: List[str], start_str: str, end_str: str, interval: str):
        '''Returns (prices, the error yfinance raised or None); prices are empty when there are none.'''
        # The below distinction of len==1 or more is needed b/c yfinance returns objects of different shapes for single vs multiple tickers
        if len(ids) == 1:
            id = ids[0]
            data = _yf.Ticker(id)
            try:
                df = data.history(start=start_str, end=end_str, auto_adjust=False, interval=interval,
                                  timeout=TIMEOUT_SECONDS, raise_errors=True)
            except Exception as err:  # raise_errors=True: yfinance raises where it would return nothing
                return pd.DataFrame(), err
            if df is None or df.empty:
                return pd.DataFrame(), None
            df = df.reset_index()
            df['Ticker'] = [id] * df.shape[0]
        else:
            ticker_dict = dict([(ticker.upper(), ticker) for ticker in ids])
            data = _yf.Tickers(ids)
            df = data.history(start=start_str, end=end_str, auto_adjust=False, interval=interval, period=None,
                              timeout=TIMEOUT_SECONDS)
            if df is None or df.empty:
                return pd.DataFrame(), None
            df = _stack(df).reset_index()
            df['Ticker'] = [ticker_dict.get(t, t) for t in df['Ticker']]
        df = df.rename(columns=FIELDS)
        df['timestamp'] = _utc_timestamps(df['timestamp'], interval)
        df = df.set_index(['timestamp', 'id'])
        df = df[[f for f in PRICE_FIELDS if f in df.columns]]
        return df.dropna(how='all'), None

    def get_sectors(self):
        # This could have been an API call; hence why it exists as a function in the first place; however, yfinance doesnt have an endpoint to retrieve this list
        return ['technology', 'financial-services', 'healthcare', 'consumer-cyclical', 'communication-services', 'industrials', 'consumer-defensive', 'energy', 'real-estate', 'basic-materials', 'utilities']

    def _not_found(self, what, key, is_sector=False):
        hint = f" Sectors are: {', '.join(self.get_sectors())}." if is_sector else ""
        return LookupError(f"yfinance returned no {what} for '{key}': it is unknown, or Yahoo Finance "
                           f"could not be reached.{hint}")

    def get_sector_overview(self, sectors):
        sector_map = {}
        for sector in sectors:
            overview = _yf.Sector(sector).overview
            if not overview:
                raise self._not_found('sector overview', sector, is_sector=True)
            sector_map[sector] = overview
        df = pd.DataFrame.from_dict(sector_map, orient='index')
        df.index.rename('sector', inplace=True)
        return _fill_missing(df)

    def get_industry_overview(self, industries):
        industry_map = {}
        for industry in industries:
            overview = _yf.Industry(industry).overview
            if not overview:
                raise self._not_found('industry overview', industry)
            industry_map[industry] = overview
        df = pd.DataFrame.from_dict(industry_map, orient='index')
        df.index.rename('industry', inplace=True)
        return _fill_missing(df)

    def get_industries_from_sector(self, sector):
        df = _yf.Sector(sector).industries
        if df is None or df.empty:
            raise self._not_found('industries', sector, is_sector=True)
        return _fill_missing(df)

    def get_top_companies_from_industry(self, industry):
        df = _yf.Industry(industry).top_companies
        if df is None or df.empty:
            raise self._not_found('top companies', industry)
        return _fill_missing(df)

    def get_info(self, ids: List[str]) -> pd.DataFrame:
        rows = []
        for ticker in ids:
            try:
                tinfo = _yf.Ticker(ticker).info or {}
            except Exception as err:
                raise LookupError(f"yfinance could not load the info for {ticker}: {err}") from err
            row = {field: value for field, value in tinfo.items()
                   if isinstance(value, (str, float, int)) and not (isinstance(value, float) and math.isnan(value))}
            row.setdefault('symbol', ticker)
            rows.append(row)
        df = pd.DataFrame(rows)
        # ETFs and indices have no sector or industry
        for level in ('sector', 'industry'):
            df[level] = df[level].fillna('') if level in df.columns else ''
        df = df.set_index(['sector', 'industry', 'symbol'])
        df = df[~df.index.duplicated()]  # a ticker given twice
        # The worker needs the full sector x industry x symbol product; missing combinations hold NaN or ''
        return _fill_missing(complete_multiindex(df))

    def _flatten(self, df: pd.DataFrame) -> pd.Series:
        '''One series indexed by (timestamp, '<id>.<field>') from prices indexed by (timestamp, id).'''
        ts = _stack(df).dropna()
        ts.index = pd.MultiIndex.from_tuples([(x[0], f'{x[1]}.{x[2]}') for x in ts.index], names=['timestamp', 'id'])
        return ts

    def get_hloc_ts(self, ids, start_date: date, end_date: date) -> pd.Series:
        return self._flatten(self._get_ts(ids, start_date, end_date))

    def get_close_ts(self, ids: List[str], start_date: date, end_date: date) -> pd.Series:
        df = self._get_ts(ids, start_date, end_date)
        ts = df['close']
        return ts

    def get_close_hourly_ts(self, ids, start_date: date, end_date: date) -> pd.Series:
        df = self._get_hourly_ts(ids, start_date, end_date)
        ts = df['close']
        return ts

    def get_hloc_hourly_ts(self, ids, start_date: date, end_date: date) -> pd.Series:
        return self._flatten(self._get_hourly_ts(ids, start_date, end_date))

_client = None

def instance() -> _MarketDataClient:
    global _client
    if _client is None:
        _client = _MarketDataClient()
    return _client
