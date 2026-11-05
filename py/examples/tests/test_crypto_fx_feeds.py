import datetime
import json
import math
import unittest

from unittest.mock import patch
from urllib.parse import unquote

import numpy as np
import pandas as pd
import requests

import examples.feeds.coinbase.client as cbclient
import examples.feeds.frankfurter.client as fxclient
from examples.feeds.coinbase.close_ts import handle as cb_close_ts
from examples.feeds.coinbase.hloc_hourly_ts import handle as cb_hloc_hourly_ts
from examples.feeds.coinbase.hloc_ts import handle as cb_hloc_ts
from examples.feeds.coinbase.multi_hloc_ts import handle as cb_multi_hloc_ts
from examples.feeds.coinbase.products import handle as cb_products
from examples.feeds.frankfurter.currencies import handle as fx_currencies
from examples.feeds.frankfurter.fx_ts import handle as fx_ts
from examples.ta.simple_moving_avg import handle as simple_moving_avg

# These feeds run in the browser too, so this file doesn't import yfinance as test_feeds.py does
PRICE_FIELDS = ['open', 'high', 'low', 'close', 'Volume']
UTC = datetime.timezone.utc


class Response:
    '''A minimal requests.Response.'''

    def __init__(self, payload=None, status_code=200, text=None):
        self.text = json.dumps(payload) if text is None else text
        self.status_code = status_code


def assert_encodable(test, obj):
    '''Checks the shapes faasd-worker's encoder accepts, as in test_feeds.py; the tests can't import the worker.'''
    for level in range(obj.index.nlevels):
        test.assertFalse(obj.index.get_level_values(level).isna().any(), f'NaN in index level {level}')
    if isinstance(obj, pd.Series):
        test.assertNotEqual(obj.dtype, object, 'a series of objects')
        return
    for col in obj.columns:
        if obj[col].dtype == object:
            test.assertTrue(all(isinstance(v, str) for v in obj[col]), f'column {col} mixes text with other values')


def ids_of(ts):
    return set(ts.index.get_level_values('id'))


def seconds(*args):
    return int(datetime.datetime(*args, tzinfo=UTC).timestamp())


def iso_seconds(text):
    return int(datetime.datetime.strptime(text, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=UTC).timestamp())


# ---------------------------------------------------------------- Coinbase

BASES = {'BTC-USD': 100.0, 'ETH-USD': 200.0, 'SOL-USD': 300.0, 'ETH-BTC': 400.0}


class FakeCoinbase:
    '''The candles endpoint of the Coinbase Exchange, as requests.get.

    Every product trades from `listed` (default: always) except in `gaps`. A close is the product's
    base price plus the number of candles since the start of the request. Like Coinbase, it returns candles newest first, rejects
    more than 300 a request, and returns `early` candles before the start asked for.
    '''

    def __init__(self, listed=None, gaps=(), early=0, status=None):
        self.listed = listed or {}
        self.gaps = set(gaps)
        self.early = early
        self.status = status or {}
        self.calls = []

    def __call__(self, url, params=None, timeout=None, **kwargs):
        self.calls.append((url, params, timeout, kwargs))
        product = unquote(url.split('/products/')[1].split('/')[0])
        if product in self.status:
            status, message = self.status[product]
            return Response({'message': message}, status)
        granularity = params['granularity']
        start, end = iso_seconds(params['start']), iso_seconds(params['end'])
        if (end - start) // granularity + 1 > 300:
            return Response({'message': 'granularity too small for the requested time range'}, 400)
        candles = []
        for t in range(start - self.early * granularity, end + 1, granularity):
            if t < self.listed.get(product, 0) or t in self.gaps:
                continue
            price = BASES[product] + (t - start) / granularity
            candles.append([t, price - 1, price + 1, price - 0.5, price, 10.0 + t % 7])
        return Response(list(reversed(candles)))

    def windows(self):
        return [(iso_seconds(p['start']), iso_seconds(p['end'])) for _, p, _, _ in self.calls]


class CoinbaseTest(unittest.TestCase):

    def setUp(self):
        patcher = patch.object(cbclient, '_client', None)  # a fresh cache for each test
        patcher.start()
        self.addCleanup(patcher.stop)

    def fake(self, **kwargs):
        fake = FakeCoinbase(**kwargs)
        patcher = patch('requests.get', side_effect=fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        return fake


class TestCoinbasePrices(CoinbaseTest):
    start, end = datetime.date(2024, 3, 11), datetime.date(2024, 3, 15)

    def test_close_ts_keeps_the_ids_as_given_and_pads_a_product_listed_later(self):
        fake = self.fake(listed={'ETH-USD': seconds(2024, 3, 13)})
        ts = cb_close_ts(['BTC-USD', 'eth-usd'], self.start, self.end)
        self.assertEqual(ts.index.names, ['timestamp', 'id'])
        self.assertEqual(ids_of(ts), {'BTC-USD', 'eth-usd'})
        self.assertEqual(ts.xs('BTC-USD', level='id').tolist(), [100.0, 101.0, 102.0, 103.0, 104.0])
        eth = ts.xs('eth-usd', level='id')
        self.assertTrue(eth.iloc[:2].isna().all())
        self.assertEqual(eth.iloc[2:].tolist(), [202.0, 203.0, 204.0])
        timestamps = ts.index.get_level_values('timestamp')
        self.assertEqual(timestamps[0], pd.Timestamp('2024-03-11', tz='UTC'))
        self.assertEqual(str(timestamps.tz), 'UTC')
        self.assertEqual(ts.dtype, np.float64)
        assert_encodable(self, ts)
        self.assertTrue(fake.calls[1][0].endswith('/products/ETH-USD/candles'))  # Coinbase's ids are upper case
        for _, params, timeout, kwargs in fake.calls:
            self.assertEqual(params['granularity'], 86400)
            self.assertIsNotNone(timeout)
            self.assertNotIn('headers', kwargs)  # a custom header would make browsers send a CORS preflight

    def test_hloc_ts_returns_ohlc_and_volume(self):
        self.fake()
        ts = cb_hloc_ts('BTC-USD', self.start, self.end)
        self.assertEqual(ids_of(ts), {f'BTC-USD.{f}' for f in PRICE_FIELDS})
        self.assertEqual(ts.xs('BTC-USD.close', level='id').tolist(), [100.0, 101.0, 102.0, 103.0, 104.0])
        self.assertEqual(ts.xs('BTC-USD.open', level='id').tolist(), [99.5, 100.5, 101.5, 102.5, 103.5])
        self.assertEqual(ts.xs('BTC-USD.high', level='id').iloc[0], 101.0)
        self.assertEqual(ts.xs('BTC-USD.low', level='id').iloc[0], 99.0)
        self.assertEqual(ts.xs('BTC-USD.Volume', level='id').iloc[0], 10.0 + seconds(2024, 3, 11) % 7)
        assert_encodable(self, ts)

    def test_multi_hloc_ts_has_no_rows_where_a_product_had_no_trades(self):
        self.fake(gaps={seconds(2024, 3, 12)}, listed={'SOL-USD': seconds(2024, 3, 14)})
        ts = cb_multi_hloc_ts(['BTC-USD', 'SOL-USD'], self.start, self.end)
        self.assertEqual(ids_of(ts), {f'{p}.{f}' for p in ['BTC-USD', 'SOL-USD'] for f in PRICE_FIELDS})
        self.assertEqual(ts.xs('BTC-USD.close', level='id').tolist(), [100.0, 102.0, 103.0, 104.0])
        self.assertEqual(ts.xs('SOL-USD.close', level='id').tolist(), [303.0, 304.0])
        self.assertFalse(ts.isna().any())
        assert_encodable(self, ts)

    def test_the_ta_bricks_take_the_prices(self):
        self.fake()
        ts = cb_multi_hloc_ts(['BTC-USD', 'ETH-USD'], datetime.date(2024, 1, 1), datetime.date(2024, 1, 31))
        sma = simple_moving_avg(ts, window=3)
        self.assertEqual(sma.xs('ETH-USD.SMA', level='id').iloc[2], 201.0)
        self.assertEqual(sma.xs('BTC-USD.SMA', level='id').iloc[-1], 129.0)

    def test_a_long_range_is_fetched_in_pages_of_at_most_300_candles(self):
        fake = self.fake(early=3)
        start, end = datetime.date(2023, 1, 1), datetime.date(2024, 2, 4)  # 400 days
        ts = cb_close_ts(['BTC-USD'], start, end)
        self.assertEqual(len(ts), 400)
        self.assertTrue(ts.index.get_level_values('timestamp').is_unique)
        self.assertEqual(ts.index[0][0], pd.Timestamp('2023-01-01', tz='UTC'))
        self.assertEqual(ts.index[-1][0], pd.Timestamp('2024-02-04', tz='UTC'))
        windows = fake.windows()
        self.assertEqual(windows, [(seconds(2023, 1, 1), seconds(2023, 10, 27)),
                                   (seconds(2023, 10, 28), seconds(2024, 2, 4))])

    def test_hourly_candles_cover_the_whole_last_day(self):
        fake = self.fake()
        ts = cb_hloc_hourly_ts('BTC-USD', datetime.date(2024, 3, 11), datetime.date(2024, 3, 12))
        close = ts.xs('BTC-USD.close', level='id')
        self.assertEqual(len(close), 48)
        self.assertEqual(close.index[-1], pd.Timestamp('2024-03-12 23:00', tz='UTC'))
        self.assertEqual(fake.calls[0][1]['granularity'], 3600)
        assert_encodable(self, ts)

    def test_hourly_ranges_are_paged_too(self):
        fake = self.fake()
        ts = cb_hloc_hourly_ts('BTC-USD', datetime.date(2024, 1, 1), datetime.date(2024, 1, 31))
        self.assertEqual(len(ts.xs('BTC-USD.close', level='id')), 31 * 24)
        self.assertEqual(len(fake.calls), 3)

    def test_no_candles_are_asked_for_after_now(self):
        fake = self.fake()
        today = datetime.datetime.now(UTC).date()
        ts = cb_hloc_hourly_ts('BTC-USD', today - datetime.timedelta(days=1), today + datetime.timedelta(days=30))
        self.assertLessEqual(fake.windows()[-1][1], datetime.datetime.now(UTC).timestamp())
        self.assertLessEqual(len(fake.calls), 1)
        self.assertGreaterEqual(len(ts.xs('BTC-USD.close', level='id')), 24)
        later = today + datetime.timedelta(days=2)
        with self.assertRaisesRegex(LookupError, 'no daily prices'):
            cb_close_ts(['BTC-USD'], later, later)
        self.assertLessEqual(len(fake.calls), 1)

    def test_results_are_cached_for_the_hour_per_product(self):
        fake = self.fake()
        cb_close_ts(['BTC-USD'], self.start, self.end)
        cb_close_ts(['BTC-USD', 'ETH-USD'], self.start, self.end)
        cb_multi_hloc_ts(['ETH-USD', 'BTC-USD'], self.start, self.end)
        self.assertEqual(len(fake.calls), 2)

    def test_an_unknown_product_raises_and_is_not_cached(self):
        fake = self.fake(status={'NOPE-USD': (404, 'NotFound')})
        for _ in range(2):
            with self.assertRaisesRegex(LookupError, "no product 'NOPE-USD'.*products brick"):
                cb_close_ts(['BTC-USD', 'NOPE-USD'], self.start, self.end)
        self.assertEqual(len(fake.calls), 3)  # BTC-USD came from the cache the second time

    def test_no_candles_raises_and_is_not_cached(self):
        fake = self.fake(listed={'BTC-USD': seconds(2030, 1, 1)})
        for _ in range(2):
            with self.assertRaisesRegex(LookupError, 'no daily prices for BTC-USD from 2024-03-11 to 2024-03-15'):
                cb_hloc_ts('BTC-USD', self.start, self.end)
        self.assertEqual(len(fake.calls), 2)

    def test_http_errors_raise_with_the_status_and_message(self):
        self.fake(status={'BTC-USD': (429, 'Public rate limit exceeded'), 'ETH-USD': (500, 'Internal server error')})
        with self.assertRaisesRegex(RuntimeError, 'rate limit'):
            cb_close_ts(['BTC-USD'], self.start, self.end)
        with self.assertRaisesRegex(RuntimeError, 'HTTP 500.*Internal server error'):
            cb_close_ts(['ETH-USD'], self.start, self.end)

    def test_a_connection_error_keeps_its_cause(self):
        with patch('requests.get', side_effect=requests.ConnectionError('Failed to fetch')):
            with self.assertRaises(RuntimeError) as ctx:
                cb_close_ts(['BTC-USD'], self.start, self.end)
        self.assertIsInstance(ctx.exception.__cause__, requests.ConnectionError)
        self.assertIn('Failed to fetch', str(ctx.exception))

    def test_bad_ranges_raise_before_any_request(self):
        fake = self.fake()
        with self.assertRaisesRegex(ValueError, 'after end_date'):
            cb_close_ts(['BTC-USD'], self.end, self.start)
        with self.assertRaisesRegex(ValueError, 'at most 625 days of hourly'):
            cb_hloc_hourly_ts('BTC-USD', datetime.date(2022, 1, 1), datetime.date(2024, 1, 1))
        with self.assertRaisesRegex(ValueError, 'ids is empty'):
            cb_close_ts([], self.start, self.end)
        self.assertEqual(fake.calls, [])


PRODUCTS = [
    {'id': 'BTC-USD', 'base_currency': 'BTC', 'quote_currency': 'USD', 'display_name': 'BTC/USD', 'status': 'online',
     'trading_disabled': False, 'min_market_funds': '1'},
    {'id': 'ETH-BTC', 'base_currency': 'ETH', 'quote_currency': 'BTC', 'display_name': 'ETH/BTC', 'status': 'online',
     'trading_disabled': False},
    {'id': 'ABC-USD', 'base_currency': 'ABC', 'quote_currency': 'USD', 'display_name': 'ABC/USD', 'status': 'delisted',
     'trading_disabled': True},
    {'id': 'ETH-USD', 'base_currency': 'ETH', 'quote_currency': 'USD', 'display_name': None, 'status': 'online',
     'trading_disabled': False},
]


class TestCoinbaseProducts(CoinbaseTest):

    def test_lists_the_products_that_trade_in_a_quote_currency(self):
        with patch('requests.get', return_value=Response(PRODUCTS)) as get:
            df = cb_products()
            self.assertEqual(df.index.tolist(), ['BTC-USD', 'ETH-USD'])
            self.assertEqual(df.loc['ETH-USD', 'display_name'], '')
            self.assertEqual(list(df.columns), ['base_currency', 'quote_currency', 'display_name'])
            assert_encodable(self, df)
            self.assertEqual(cb_products('btc').index.tolist(), ['ETH-BTC'])
            self.assertEqual(cb_products('').index.tolist(), ['BTC-USD', 'ETH-BTC', 'ETH-USD'])
        self.assertEqual(get.call_count, 1)  # the list is cached
        self.assertTrue(get.call_args.args[0].endswith('/products'))

    def test_an_unknown_quote_currency_raises(self):
        with patch('requests.get', return_value=Response(PRODUCTS)):
            with self.assertRaisesRegex(LookupError, "quoted in 'XYZ'"):
                cb_products('XYZ')


# ---------------------------------------------------------------- Frankfurter

EURO_RATES = {'USD': 1.10, 'JPY': 160.0, 'GBP': 0.85, 'CHF': 0.95}


class FakeFrankfurter:
    '''Frankfurter's time series endpoint, as requests.get: rates on weekdays except `holidays`.

    Like Frankfurter, it starts on the last business day before the range when the range starts on a
    weekend or holiday. A currency in `stops` has no rates from that date on.
    '''

    def __init__(self, holidays=(), stops=None):
        self.holidays = set(holidays)
        self.stops = stops or {}
        self.calls = []

    def business(self, day):
        return day.weekday() < 5 and day not in self.holidays

    def __call__(self, url, params=None, timeout=None, **kwargs):
        self.calls.append((url, params, timeout, kwargs))
        start, end = (datetime.date.fromisoformat(d) for d in url.rsplit('/', 1)[1].split('..'))
        symbols = params['symbols'].split(',')
        unknown = [s for s in symbols if s not in EURO_RATES]
        if unknown:
            return Response({'message': 'not found'}, 404)
        while not self.business(start):
            start -= datetime.timedelta(days=1)
        rates = {}
        day = start
        while day <= end:
            if self.business(day):
                rates[day.isoformat()] = {s: EURO_RATES[s] * (1 + day.toordinal() % 3 / 100) for s in symbols
                                          if s not in self.stops or day < self.stops[s]}
            day += datetime.timedelta(days=1)
        return Response({'amount': 1.0, 'base': params['base'], 'start_date': start.isoformat(),
                         'end_date': end.isoformat(), 'rates': rates})

    def ranges(self):
        return [tuple(datetime.date.fromisoformat(d) for d in url.rsplit('/', 1)[1].split('..'))
                for url, _, _, _ in self.calls]


class FrankfurterTest(unittest.TestCase):

    def setUp(self):
        patcher = patch.object(fxclient, '_client', None)  # a fresh cache for each test
        patcher.start()
        self.addCleanup(patcher.stop)

    def fake(self, **kwargs):
        fake = FakeFrankfurter(**kwargs)
        patcher = patch('requests.get', side_effect=fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        return fake


class TestFrankfurterRates(FrankfurterTest):
    # Saturday to the next Sunday: the first rates Frankfurter returns are Friday's
    start, end = datetime.date(2024, 3, 9), datetime.date(2024, 3, 17)

    def test_pairs_are_crossed_through_the_euro_from_one_request(self):
        fake = self.fake()
        ts = fx_ts(['EURUSD', 'USD/JPY', 'gbpchf'], self.start, self.end)
        self.assertEqual(len(fake.calls), 1)
        url, params, timeout, kwargs = fake.calls[0]
        self.assertTrue(url.endswith('/v1/2024-03-09..2024-03-17'))
        self.assertEqual(params, {'base': 'EUR', 'symbols': 'CHF,GBP,JPY,USD'})
        self.assertIsNotNone(timeout)
        self.assertNotIn('headers', kwargs)  # a custom header would make browsers send a CORS preflight
        self.assertEqual(ts.index.names, ['timestamp', 'id'])
        self.assertEqual(ids_of(ts), {'EURUSD', 'USD/JPY', 'gbpchf'})
        days = ts.xs('EURUSD', level='id').index
        self.assertEqual(days[0], pd.Timestamp('2024-03-11', tz='UTC'))  # Friday the 8th is left out
        self.assertEqual(len(days), 5)
        monday = pd.Timestamp('2024-03-11', tz='UTC')
        factor = 1 + datetime.date(2024, 3, 11).toordinal() % 3 / 100
        self.assertAlmostEqual(ts[(monday, 'EURUSD')], 1.10 * factor)
        self.assertAlmostEqual(ts[(monday, 'USD/JPY')], 160.0 / 1.10)
        self.assertAlmostEqual(ts[(monday, 'gbpchf')], 0.95 / 0.85)
        self.assertEqual(ts.dtype, np.float64)
        assert_encodable(self, ts)

    def test_a_currency_without_a_rate_gives_nan(self):
        self.fake(stops={'GBP': datetime.date(2024, 3, 13)})
        ts = fx_ts(['EURUSD', 'GBPUSD'], self.start, self.end)
        gbp = ts.xs('GBPUSD', level='id')
        self.assertEqual(gbp.notna().tolist(), [True, True, False, False, False])
        self.assertFalse(ts.xs('EURUSD', level='id').isna().any())
        assert_encodable(self, ts)

    def test_a_long_range_is_fetched_in_one_request(self):
        fake = self.fake()
        start, end = datetime.date(2014, 1, 6), datetime.date(2024, 3, 8)
        ts = fx_ts(['EURUSD'], start, end)
        self.assertEqual(fake.ranges(), [(start, end)])
        self.assertTrue(ts.index.get_level_values('timestamp').is_unique)
        self.assertEqual(len(ts), np.busday_count(start, end + datetime.timedelta(days=1)))

    def test_no_rates_are_asked_for_after_today(self):
        fake = self.fake()
        today = datetime.datetime.now(UTC).date()
        fx_ts(['EURUSD'], today - datetime.timedelta(days=10), today + datetime.timedelta(days=400))
        self.assertEqual(fake.ranges(), [(today - datetime.timedelta(days=10), today)])
        later = today + datetime.timedelta(days=2)
        with self.assertRaisesRegex(LookupError, 'no rates for EURUSD'):
            fx_ts(['EURUSD'], later, later)
        self.assertEqual(len(fake.calls), 1)

    def test_results_are_cached_for_the_hour(self):
        fake = self.fake()
        fx_ts(['EURUSD', 'USDJPY'], self.start, self.end)
        fx_ts(['USDJPY', 'JPYUSD', 'EURUSD'], self.start, self.end)
        self.assertEqual(len(fake.calls), 1)

    def test_bad_pairs_raise_before_any_request(self):
        fake = self.fake()
        for pair, message in [('EUR', 'not a currency pair'), ('EUR-USD', 'not a currency pair'),
                              ('USDUSD', 'same currency twice')]:
            with self.assertRaisesRegex(ValueError, message):
                fx_ts([pair], self.start, self.end)
        with self.assertRaisesRegex(ValueError, 'pairs is empty'):
            fx_ts([], self.start, self.end)
        with self.assertRaisesRegex(ValueError, 'after end_date'):
            fx_ts(['EURUSD'], self.end, self.start)
        self.assertEqual(fake.calls, [])

    def test_an_unknown_currency_raises(self):
        self.fake()
        with self.assertRaisesRegex(LookupError, 'no rates for USD, XYZ from 2024-03-09 to 2024-03-17.*currencies brick'):
            fx_ts(['XYZUSD'], self.start, self.end)

    def test_no_rates_raises_and_is_not_cached(self):
        fake = self.fake(holidays={datetime.date(2024, 3, 8)})
        saturday, sunday = datetime.date(2024, 3, 9), datetime.date(2024, 3, 10)
        for _ in range(2):
            with self.assertRaisesRegex(LookupError, 'no rates for EURUSD from 2024-03-09 to 2024-03-10'):
                fx_ts(['EURUSD'], saturday, sunday)
        self.assertEqual(len(fake.calls), 2)

    def test_http_errors_raise_with_the_status(self):
        with patch('requests.get', return_value=Response(text='<html>Bad gateway</html>', status_code=502)):
            with self.assertRaisesRegex(RuntimeError, 'HTTP 502.*Bad gateway'):
                fx_ts(['EURUSD'], self.start, self.end)
        with patch('requests.get', side_effect=requests.Timeout('timed out')):
            with self.assertRaises(RuntimeError) as ctx:
                fx_ts(['EURUSD'], self.start, self.end)
        self.assertIsInstance(ctx.exception.__cause__, requests.Timeout)


class TestFrankfurterCurrencies(FrankfurterTest):

    def test_lists_the_currencies_by_code(self):
        payload = {'USD': 'United States Dollar', 'AUD': 'Australian Dollar', 'EUR': 'Euro'}
        with patch('requests.get', return_value=Response(payload)) as get:
            df = fx_currencies()
            fx_currencies()
        self.assertEqual(get.call_count, 1)
        self.assertTrue(get.call_args.args[0].endswith('/v1/currencies'))
        self.assertEqual(df.index.tolist(), ['AUD', 'EUR', 'USD'])
        self.assertEqual(df.index.name, 'currency')
        self.assertEqual(df.loc['EUR', 'name'], 'Euro')
        assert_encodable(self, df)


if __name__ == '__main__':
    unittest.main()
