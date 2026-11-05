"""What the Link Bricks share: the HTTP client (examples.utils.web), the frames the encoder can
send (examples.utils.frames) and the API bricks' periods and series (examples.apis.series)."""
import datetime
import decimal
import unittest

import numpy as np
import pandas as pd
import requests
from unittest.mock import patch

from examples.apis.series import from_records, period_start, stacked
from examples.utils import web
from examples.utils.frames import encodable

from .http_fakes import FakeWeb, Response


class TestClient(unittest.TestCase):

    def client(self, **kwargs):
        return web.Client('The service', 'https://api.example.com', **kwargs)

    def test_gets_json_with_a_timeout_and_simple_headers(self):
        with FakeWeb({'https://api.example.com/items': Response({'items': [1, 2]})}) as fake:
            self.assertEqual(self.client().get_json('/items', 'the items', params={'q': 'a b'}), {'items': [1, 2]})
        request, = fake.requests
        self.assertEqual(request.method, 'GET')
        self.assertEqual(request.params, {'q': 'a b'})
        self.assertEqual(request.headers['Accept'], 'application/json')
        self.assertIn('microquant', request.headers['User-Agent'])

    def test_keeps_answers_for_the_ttl_but_not_failures_or_uncached_calls(self):
        answers = iter([Response(status_code=500, text='busy'), Response({'n': 1}), Response({'n': 2})])
        with FakeWeb({'https://api.example.com/': lambda r: next(answers)}) as fake:
            client = self.client()
            with self.assertRaises(web.HttpError):
                client.get_json('/n', 'n')
            self.assertEqual(client.get_json('/n', 'n'), {'n': 1})
            self.assertEqual(client.get_json('/n', 'n'), {'n': 1})
            self.assertEqual(client.get_json('/n', 'n', cache=False), {'n': 2})
        self.assertEqual(len(fake.requests), 3)

    def test_retries_a_rate_limit_after_the_wait_it_asks_for(self):
        answers = iter([Response(status_code=429, headers={'Retry-After': '3'}), Response(status_code=503), Response({'ok': True})])
        with FakeWeb({'https://api.example.com/': lambda r: next(answers)}) as fake, patch('time.sleep') as sleep:
            self.assertEqual(self.client().get_json('/x', 'x'), {'ok': True})
        self.assertEqual(len(fake.requests), 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [3.0, 2])

    def test_fails_at_once_when_the_wait_is_too_long(self):
        with FakeWeb({'https://api.example.com/': Response({'message': 'slow down'}, 429, headers={'retry-after': '3600'})}) as fake:
            with self.assertRaisesRegex(web.HttpError, "The service's rate limit was reached while getting x; try again later. slow down"):
                self.client().get_json('/x', 'x')
        self.assertEqual(len(fake.requests), 1)

    def test_names_the_service_and_its_message_in_errors(self):
        cases = [
            (Response({'error': {'message': 'No such series'}}, 404), web.NotFound, 'The service has no series X: No such series'),
            (Response({'detail': 'Bad token'}, 401), web.HttpError, r'The service refused the request for series X \(HTTP 401\): Bad token'),
            (Response(text='<html>oops</html>', status_code=500), web.HttpError, 'The service returned HTTP 500 for series X: <html>oops</html>'),
        ]
        for response, kind, message in cases:
            with self.subTest(status=response.status_code), FakeWeb({'https://api.example.com/': response}):
                with self.assertRaisesRegex(kind, message) as caught:
                    self.client().get_json('/s', 'series X')
                self.assertEqual(caught.exception.status, response.status_code)
        self.assertTrue(issubclass(web.NotFound, LookupError))

    def test_turns_a_network_failure_into_a_connection_error_with_secrets_redacted(self):
        def fail(*args, **kwargs):
            raise requests.ConnectionError('https://api.example.com/x?key=s3cret refused')

        with patch('requests.get', fail):
            with self.assertRaisesRegex(ConnectionError, r'The service could not be reached for x: .*key=\*\*\* refused'):
                self.client(secrets=lambda: ['s3cret']).get_json('/x', 'x')

    def test_says_in_a_browser_that_a_failed_request_may_be_a_host_without_cors(self):
        def fail(*args, **kwargs):
            raise requests.ConnectionError("('Connection aborted.', HTTPException(\"Failed to execute 'send'\"))")

        def time_out(*args, **kwargs):
            raise requests.Timeout('read timed out')

        with patch('requests.get', fail):
            with self.assertRaises(ConnectionError) as outside:
                self.client().get_json('/x', 'x')
            self.assertNotIn('Access-Control-Allow-Origin', str(outside.exception))
            with patch.object(web, 'in_browser', return_value=True), self.assertRaisesRegex(
                    ConnectionError, r"could not be reached for x: .*Failed to execute 'send'.*\. In the browser .*"
                                     r"Access-Control-Allow-Origin"):
                self.client().get_json('/x', 'x')
        with patch('requests.get', time_out), patch.object(web, 'in_browser', return_value=True):
            with self.assertRaises(ConnectionError) as timed_out:
                self.client().get_json('/x', 'x')
            self.assertNotIn('Access-Control-Allow-Origin', str(timed_out.exception))
        self.assertFalse(web.in_browser())

    def test_says_when_the_answer_isnt_json(self):
        with FakeWeb({'https://api.example.com/': Response(text='not json')}):
            with self.assertRaisesRegex(web.HttpError, "isn't JSON for x: not json"):
                self.client().get_json('/x', 'x')

    def test_posts_json_or_a_form_and_gets_bytes(self):
        with FakeWeb({'https://api.example.com/token': Response({'t': 1}),
                      'https://api.example.com/file': Response(content=b'\x00\x01')}) as fake:
            client = self.client()
            self.assertEqual(client.post_json('/token', 'a token', data={'grant': 'x'}), {'t': 1})
            self.assertEqual(client.post_json('/token', 'a token', body={'q': 1}), {'t': 1})
            self.assertEqual(client.get_bytes('/file', 'the file'), b'\x00\x01')
        self.assertEqual([(r.method, r.data, r.body) for r in fake.requests[:2]], [('POST', {'grant': 'x'}, None), ('POST', None, {'q': 1})])

    def test_reads_retry_after_as_seconds_or_a_date(self):
        self.assertEqual(web.retry_after({'Retry-After': '2.5'}, 1), 2.5)
        self.assertEqual(web.retry_after({}, 4), 4)
        self.assertEqual(web.retry_after({'Retry-After': 'Wed, 21 Oct 2015 07:28:00 GMT'}, 1), 0.0)
        self.assertEqual(web.retry_after({'Retry-After': 'soon'}, 1), 1)

    def test_fingerprints_a_secret_without_keeping_it(self):
        self.assertEqual(len(web.fingerprint('abc')), 16)
        self.assertNotEqual(web.fingerprint('abc'), web.fingerprint('abd'))
        self.assertNotIn('abc', web.fingerprint('abc'))


class TestEncodable(unittest.TestCase):

    def test_gives_each_column_one_kind_of_value_and_a_text_name_once(self):
        df = pd.DataFrame([
            [1, decimal.Decimal('1.5'), True, datetime.datetime(2024, 1, 2, 3), datetime.date(2024, 1, 2), 'a', [1, 2], 'x'],
            [None, None, None, None, None, None, {'k': 'v'}, 2],
        ], columns=[0, 'price', 'flag', 'at', 'day', 'name', 'items', 'name'])
        out = encodable(df)
        self.assertEqual(list(out.columns), ['0', 'price', 'flag', 'at', 'day', 'name', 'items', 'name_2'])
        self.assertEqual(out['price'].tolist()[0], 1.5)
        self.assertTrue(np.isnan(out['price'].tolist()[1]))
        self.assertEqual(str(out['flag'].dtype), 'boolean')
        self.assertEqual(str(out['at'].dt.tz), 'UTC')
        self.assertEqual(out['day'].tolist(), [datetime.date(2024, 1, 2), None])
        self.assertEqual(out['items'].tolist(), ['[1, 2]', '{"k": "v"}'])
        self.assertEqual(out['name_2'].tolist(), ['x', '2'])  # numbers and text mixed: text
        self.assertEqual(list(df.columns), [0, 'price', 'flag', 'at', 'day', 'name', 'items', 'name'])  # a copy

    def test_turns_categories_spans_and_bytes_into_their_values_or_text(self):
        df = pd.DataFrame({'cat': pd.Categorical(['a', None]), 'span': pd.to_timedelta(['1h', None]),
                           'raw': [b'\xff\x00', b'ok']})
        out = encodable(df)
        self.assertEqual(out['cat'].tolist(), ['a', None])
        self.assertEqual(out['span'].iloc[0], '0 days 01:00:00')
        self.assertTrue(pd.isna(out['span'].iloc[1]))  # NaN in pandas 3's text columns, None in pandas 2's
        self.assertEqual(out['raw'].tolist(), ['ff00', 'ok'])


class TestSeries(unittest.TestCase):

    def test_reads_the_periods_statistics_agencies_write(self):
        cases = {'2024': '2024-01-01', '2024-03': '2024-03-01', '2024M03': '2024-03-01', '2024-03-15': '2024-03-15',
                 '2024-Q2': '2024-04-01', '2024Q4': '2024-10-01', '2024-S2': '2024-07-01', '2024-H1': '2024-01-01',
                 '2024-W01': '2024-01-01', '2020W53': '2020-12-28'}
        for text, day in cases.items():
            with self.subTest(text=text):
                self.assertEqual(period_start(text), pd.Timestamp(day, tz='UTC'))
        with self.assertRaisesRegex(ValueError, "'last year' isn't a period"):
            period_start('last year')

    def test_stacks_a_table_by_time_and_id_with_nan_where_an_id_has_none(self):
        s = from_records([(pd.Timestamp('2024-02-01', tz='UTC'), 'b', 2), (pd.Timestamp('2024-01-01', tz='UTC'), 'a', 1),
                          (pd.Timestamp('2024-02-01', tz='UTC'), 'a', None)], 'none')
        self.assertEqual(s.index.names, ['timestamp', 'id'])
        self.assertEqual(s.dtype, float)
        self.assertEqual([(str(t.date()), i) for t, i in s.index], [('2024-01-01', 'b'), ('2024-01-01', 'a'),
                                                                   ('2024-02-01', 'b'), ('2024-02-01', 'a')])
        self.assertEqual(s.isna().tolist(), [True, False, False, True])
        with self.assertRaisesRegex(LookupError, 'nothing here'):
            from_records([(pd.Timestamp('2024-01-01', tz='UTC'), 'a', None)], 'nothing here')

    def test_localizes_a_naive_index_to_utc(self):
        s = stacked(pd.DataFrame({'x': [1, 2]}, index=pd.to_datetime(['2024-01-01', '2024-01-02'])))
        self.assertEqual(str(s.index.get_level_values('timestamp').tz), 'UTC')


if __name__ == '__main__':
    unittest.main()
