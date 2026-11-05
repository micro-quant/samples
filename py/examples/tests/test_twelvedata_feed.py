import datetime
import json
import os
import unittest

from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

import examples.feeds.twelvedata.client as tdclient
from examples.feeds.twelvedata.close_ts import handle as td_close_ts
from examples.feeds.twelvedata.hloc_hourly_ts import handle as td_hloc_hourly_ts
from examples.feeds.twelvedata.hloc_ts import handle as td_hloc_ts
from examples.feeds.twelvedata.multi_hloc_ts import handle as td_multi_hloc_ts
from examples.ta.simple_moving_avg import handle as simple_moving_avg

# This feed runs in the browser too, so this file doesn't import yfinance as test_feeds.py does
PRICE_FIELDS = ['open', 'high', 'low', 'close', 'Volume']
KEY = 'test-key-123'  # not a real key
BASES = {'AAPL': 100.0, 'MSFT': 200.0, 'SPY': 300.0, 'EUR/USD': 1.0}
NO_DATA = 'No data is available on the specified dates. Try setting different start/end dates.'


class Response:
    '''A minimal requests.Response.'''

    def __init__(self, payload, status_code=200):
        self.text = json.dumps(payload)
        self.status_code = status_code


def assert_encodable(test, ts):
    '''Checks the shapes faasd-worker's encoder accepts, as in test_feeds.py; the tests can't import the worker.'''
    for level in range(ts.index.nlevels):
        test.assertFalse(ts.index.get_level_values(level).isna().any(), f'NaN in index level {level}')
    test.assertNotEqual(ts.dtype, object, 'a series of objects')


def ids_of(ts):
    return set(ts.index.get_level_values('id'))


class FakeTwelveData:
    '''Twelve Data's time_series endpoint, as requests.get.

    Every symbol in BASES trades on weekdays (hourly: 14:30 to 20:30 UTC) from `listed` (default:
    always), newest bar first, with a close that is the symbol's base price plus the bar's number
    since the start. Like Twelve Data, it leaves out the end date, answers a single symbol with its
    series and several with one series per symbol, and reports errors in the payload.
    '''

    def __init__(self, listed=None, key=KEY, status=None, symbol_errors=None):
        self.listed = listed or {}
        self.key = key
        self.status = status
        self.symbol_errors = symbol_errors or {}
        self.calls = []

    def __call__(self, url, params=None, headers=None, timeout=None, **kwargs):
        self.calls.append(dict(url=url, params=params, headers=headers, timeout=timeout))
        if (headers or {}).get('Authorization') != f'apikey {self.key}':
            return Response({'code': 401, 'message': '**apikey** parameter is incorrect or not specified.',
                             'status': 'error'}, 401)
        if self.status:
            code, message = self.status
            return Response({'code': code, 'message': message, 'status': 'error'}, code)
        symbols = params['symbol'].split(',')
        answers = {s: self.series(s, params) for s in symbols}
        if len(symbols) == 1:
            answer = answers[symbols[0]]
            return Response(answer, answer.get('code', 200))
        return Response(answers)

    def series(self, symbol, params):
        if symbol in self.symbol_errors:
            code, message = self.symbol_errors[symbol]
            return {'code': code, 'message': message, 'status': 'error'}
        if symbol not in BASES:
            return {'code': 404, 'message': f'**symbol** {symbol} not found', 'status': 'error'}
        start, end = (datetime.datetime.fromisoformat(params[p]) for p in ('start_date', 'end_date'))
        hourly = params['interval'] == '1h'
        times, t = [], start
        while t < end:
            if t.weekday() < 5 and t.date() >= self.listed.get(symbol, datetime.date.min):
                times.extend([t.replace(hour=h, minute=30) for h in range(14, 21)] if hourly else [t])
            t += datetime.timedelta(days=1)
        fmt = '%Y-%m-%d %H:%M:%S' if hourly else '%Y-%m-%d'
        values = [{'datetime': ti.strftime(fmt), 'open': str(BASES[symbol] + i - 0.5), 'high': str(BASES[symbol] + i + 1),
                   'low': str(BASES[symbol] + i - 1), 'close': str(BASES[symbol] + i),
                   **({} if '/' in symbol else {'volume': str(1000 + i)})} for i, ti in enumerate(times)]
        if not values:
            return {'code': 400, 'message': NO_DATA, 'status': 'error', 'meta': {'symbol': symbol}}
        return {'meta': {'symbol': symbol, 'interval': params['interval']}, 'values': list(reversed(values)),
                'status': 'ok'}


class TwelveDataTest(unittest.TestCase):
    start, end = datetime.date(2024, 3, 11), datetime.date(2024, 3, 15)

    def setUp(self):
        for patcher in (patch.object(tdclient, '_client', None),  # a fresh cache for each test
                        patch.dict(os.environ, {tdclient.API_KEY_VARIABLE: KEY})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def fake(self, **kwargs):
        fake = FakeTwelveData(**kwargs)
        patcher = patch('requests.get', side_effect=fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        return fake


class TestTwelveDataPrices(TwelveDataTest):

    def test_close_ts_asks_for_every_symbol_at_once_with_the_key_in_a_header(self):
        fake = self.fake(listed={'MSFT': datetime.date(2024, 3, 13)})
        ts = td_close_ts(['AAPL', 'MSFT'], self.start, self.end)
        self.assertEqual(len(fake.calls), 1)
        call = fake.calls[0]
        self.assertTrue(call['url'].endswith('/time_series'))
        self.assertEqual(call['params']['symbol'], 'AAPL,MSFT')
        self.assertEqual(call['params']['interval'], '1day')
        self.assertEqual(call['params']['adjust'], 'none')
        self.assertEqual((call['params']['start_date'], call['params']['end_date']), ('2024-03-11', '2024-03-16'))
        self.assertNotIn('timezone', call['params'])
        self.assertEqual(call['headers'], {'Authorization': f'apikey {KEY}'})
        self.assertNotIn(KEY, json.dumps(call['params']))  # never in the URL
        self.assertIsNotNone(call['timeout'])
        self.assertEqual(ts.index.names, ['timestamp', 'id'])
        self.assertEqual(ids_of(ts), {'AAPL', 'MSFT'})
        self.assertEqual(ts.xs('AAPL', level='id').tolist(), [100.0, 101.0, 102.0, 103.0, 104.0])
        msft = ts.xs('MSFT', level='id')
        self.assertTrue(msft.iloc[:2].isna().all())
        self.assertEqual(msft.iloc[2:].tolist(), [200.0, 201.0, 202.0])
        self.assertEqual(ts.index.get_level_values('timestamp')[0], pd.Timestamp('2024-03-11', tz='UTC'))
        self.assertEqual(ts.dtype, np.float64)
        assert_encodable(self, ts)

    def test_hloc_ts_returns_ohlc_and_volume(self):
        self.fake()
        ts = td_hloc_ts('AAPL', self.start, self.end)
        self.assertEqual(ids_of(ts), {f'AAPL.{f}' for f in PRICE_FIELDS})
        self.assertEqual(ts.xs('AAPL.close', level='id').tolist(), [100.0, 101.0, 102.0, 103.0, 104.0])
        self.assertEqual(ts.xs('AAPL.open', level='id').iloc[0], 99.5)
        self.assertEqual(ts.xs('AAPL.Volume', level='id').tolist(), [1000.0, 1001.0, 1002.0, 1003.0, 1004.0])
        assert_encodable(self, ts)

    def test_multi_hloc_ts_keeps_the_symbols_as_given_and_skips_missing_fields(self):
        self.fake()
        ts = td_multi_hloc_ts(['aapl', 'EUR/USD'], self.start, self.end)
        self.assertEqual(ids_of(ts), {f'aapl.{f}' for f in PRICE_FIELDS} | {f'EUR/USD.{f}' for f in PRICE_FIELDS[:4]})
        self.assertEqual(ts.xs('EUR/USD.close', level='id').tolist(), [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertFalse(ts.isna().any())
        assert_encodable(self, ts)

    def test_a_symbol_without_bars_in_the_range_gets_no_rows(self):
        self.fake(listed={'SPY': datetime.date(2030, 1, 1)})
        ts = td_multi_hloc_ts(['AAPL', 'SPY'], self.start, self.end)
        self.assertEqual(ids_of(ts), {f'AAPL.{f}' for f in PRICE_FIELDS})

    def test_the_ta_bricks_take_the_prices(self):
        self.fake()
        ts = td_multi_hloc_ts(['AAPL', 'MSFT'], datetime.date(2024, 1, 1), datetime.date(2024, 1, 31))
        sma = simple_moving_avg(ts, window=3)
        self.assertEqual(sma.xs('MSFT.SMA', level='id').iloc[2], 201.0)
        self.assertEqual(sma.xs('AAPL.SMA', level='id').iloc[-1], 121.0)

    def test_hourly_bars_are_in_utc_and_cover_the_last_day(self):
        fake = self.fake()
        ts = td_hloc_hourly_ts('AAPL', datetime.date(2024, 3, 11), datetime.date(2024, 3, 12))
        params = fake.calls[0]['params']
        self.assertEqual((params['interval'], params['timezone']), ('1h', 'UTC'))
        close = ts.xs('AAPL.close', level='id')
        self.assertEqual(len(close), 14)
        self.assertEqual(close.index[0], pd.Timestamp('2024-03-11 14:30', tz='UTC'))
        self.assertEqual(close.index[-1], pd.Timestamp('2024-03-12 20:30', tz='UTC'))
        assert_encodable(self, ts)

    def test_results_are_cached_for_the_hour_per_symbol(self):
        fake = self.fake()
        td_close_ts(['AAPL'], self.start, self.end)
        td_close_ts(['AAPL', 'MSFT'], self.start, self.end)
        td_multi_hloc_ts(['MSFT', 'aapl'], self.start, self.end)
        self.assertEqual([c['params']['symbol'] for c in fake.calls], ['AAPL', 'MSFT'])

    def test_too_many_bars_raises(self):
        self.fake()
        with patch.object(tdclient, 'MAX_BARS', 4):
            with self.assertRaisesRegex(ValueError, "at most 4 bars.*shorter range for 'AAPL'"):
                td_close_ts(['AAPL'], self.start, self.end)

    def test_bad_inputs_raise_before_any_request(self):
        fake = self.fake()
        with self.assertRaisesRegex(ValueError, 'after end_date'):
            td_close_ts(['AAPL'], self.end, self.start)
        with self.assertRaisesRegex(ValueError, 'ids is empty'):
            td_close_ts([], self.start, self.end)
        self.assertEqual(fake.calls, [])


class TestTwelveDataErrors(TwelveDataTest):

    def test_without_a_key_the_error_names_the_variable(self):
        fake = self.fake()
        with patch.dict(os.environ, {tdclient.API_KEY_VARIABLE: ''}):
            with self.assertRaisesRegex(RuntimeError, 'set the TWELVEDATA_API_KEY workspace variable'):
                td_close_ts(['AAPL'], self.start, self.end)
        self.assertIsNone(fake.calls[0]['headers'])

    def test_a_rejected_key_is_named_but_not_shown(self):
        self.fake(key='another-key')
        with self.assertRaises(RuntimeError) as ctx:
            td_close_ts(['AAPL', 'MSFT'], self.start, self.end)
        self.assertIn('rejected the API key in TWELVEDATA_API_KEY', str(ctx.exception))
        self.assertNotIn(KEY, str(ctx.exception))

    def test_the_key_is_redacted_from_twelve_datas_messages(self):
        self.fake(status=(429, f'You have run out of API credits for the current minute (key {KEY}).'))
        with self.assertRaises(RuntimeError) as ctx:
            td_close_ts(['AAPL'], self.start, self.end)
        self.assertIn('rate limit', str(ctx.exception))
        self.assertIn('run out of API credits', str(ctx.exception))
        self.assertNotIn(KEY, str(ctx.exception))

    def test_an_unknown_symbol_raises_and_is_not_cached(self):
        fake = self.fake()
        for _ in range(2):
            with self.assertRaisesRegex(LookupError, "no prices for 'NOPE'.*not found"):
                td_close_ts(['AAPL', 'NOPE'], self.start, self.end)
        with self.assertRaisesRegex(LookupError, "no prices for 'NOPE'"):
            td_close_ts(['NOPE'], self.start, self.end)
        self.assertEqual(len(fake.calls), 3)

    def test_a_symbol_outside_the_plan_raises_with_twelve_datas_message(self):
        message = '**symbol** IXIC is available starting with the Grow plan.'
        self.fake(symbol_errors={'IXIC': (403, message)})
        with self.assertRaisesRegex(LookupError, 'Grow plan'):
            td_close_ts(['IXIC'], self.start, self.end)
        with self.assertRaisesRegex(LookupError, 'Grow plan'):
            td_close_ts(['AAPL', 'IXIC'], self.start, self.end)

    def test_no_bars_for_any_symbol_raises_and_is_not_cached(self):
        fake = self.fake()
        saturday, sunday = datetime.date(2024, 3, 9), datetime.date(2024, 3, 10)
        for _ in range(2):
            with self.assertRaisesRegex(LookupError, 'no daily prices for AAPL, MSFT from 2024-03-09 to 2024-03-10'):
                td_close_ts(['AAPL', 'MSFT'], saturday, sunday)
        self.assertEqual(len(fake.calls), 2)

    def test_http_and_connection_errors_raise(self):
        with patch('requests.get', return_value=Response({'code': 500, 'message': 'Internal error', 'status': 'error'}, 500)):
            with self.assertRaisesRegex(RuntimeError, 'error 500: Internal error'):
                td_close_ts(['AAPL'], self.start, self.end)
        with patch('requests.get', side_effect=requests.ConnectionError('Failed to fetch')):
            with self.assertRaises(RuntimeError) as ctx:
                td_close_ts(['AAPL'], self.start, self.end)
        self.assertIsInstance(ctx.exception.__cause__, requests.ConnectionError)


if __name__ == '__main__':
    unittest.main()
