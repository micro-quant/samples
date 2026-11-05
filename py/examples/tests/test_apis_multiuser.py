"""The API Link Bricks that only the multi-user edition runs, on answers written as each API
documents them: the ECB, Eurostat and the IMF, whose hosts haven't been checked for cross-origin
reads, and FRED, which needs a key. The single-user app leaves them out (pyproject.toml's
browser-exclude), so a browser skips this file."""
import datetime
import os
import unittest
from unittest.mock import patch

import pandas as pd

import examples.apis.ecb.client as ecb
import examples.apis.eurostat.client as eurostat
import examples.apis.fred.client as fred
import examples.apis.imf.client as imf
from examples.apis.ecb.exchange_rates_ts import handle as ecb_rates_ts
from examples.apis.ecb.series_ts import handle as ecb_series_ts
from examples.apis.eurostat.dataset_ts import handle as eurostat_ts
from examples.apis.fred.search import handle as fred_search
from examples.apis.fred.series_ts import handle as fred_series_ts
from examples.apis.imf.indicator_ts import handle as imf_indicator_ts
from examples.apis.imf.indicators import handle as imf_indicators

from .http_fakes import FakeWeb, Response, clear_caches

UTC = datetime.timezone.utc


def stamp(*args):
    return pd.Timestamp(datetime.datetime(*args, tzinfo=UTC))


ECB_CSV = (b'KEY,FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE\n'
           b'EXR.M.USD.EUR.SP00.A,M,USD,EUR,SP00,A,2024-01,1.0905\n'
           b'EXR.M.USD.EUR.SP00.A,M,USD,EUR,SP00,A,2024-02,1.0795\n'
           b'EXR.M.JPY.EUR.SP00.A,M,JPY,EUR,SP00,A,2024-01,159.46\n')


class TestEcb(unittest.TestCase):

    def setUp(self):
        clear_caches(ecb._web)

    def test_reads_the_euro_rates_of_several_currencies_in_one_request(self):
        with FakeWeb({f'{ecb.BASE_URL}/data/EXR/M.USD+JPY.EUR.SP00.A': Response(content=ECB_CSV)}) as fake:
            s = ecb_rates_ts(['usd', 'JPY'], datetime.date(2024, 1, 1), datetime.date(2024, 2, 29), frequency='m')
        self.assertEqual(s[(stamp(2024, 2, 1), 'USD')], 1.0795)
        self.assertTrue(pd.isna(s[(stamp(2024, 2, 1), 'JPY')]))
        request, = fake.requests
        self.assertEqual(request.params, {'format': 'csvdata', 'startPeriod': '2024-01-01', 'endPeriod': '2024-02-29'})
        self.assertEqual(request.headers['Accept'], 'text/csv')
        with self.assertRaisesRegex(ValueError, "EUR isn't a currency"):
            ecb_rates_ts(['EUR'], datetime.date(2024, 1, 1), datetime.date(2024, 2, 29))

    def test_reads_series_by_key_with_a_plus_or_a_wildcard_giving_one_series_each(self):
        with FakeWeb({f'{ecb.BASE_URL}/data/EXR/': Response(content=ECB_CSV)}):
            s = ecb_series_ts(['EXR.M.USD+JPY.EUR.SP00.A'], datetime.date(2024, 1, 1), datetime.date(2024, 2, 29))
        self.assertEqual(sorted(s.index.get_level_values('id').unique()), ['EXR.M.JPY.EUR.SP00.A', 'EXR.M.USD.EUR.SP00.A'])
        with FakeWeb({f'{ecb.BASE_URL}/data/EXR/M..EUR.SP00.A': Response(content=ECB_CSV)}):
            s = ecb_series_ts(['EXR.M..EUR.SP00.A'], datetime.date(2024, 1, 1), datetime.date(2024, 2, 29))
        self.assertEqual(sorted(s.index.get_level_values('id').unique()), ['EXR.M.JPY.EUR.SP00.A', 'EXR.M.USD.EUR.SP00.A'])
        self.assertEqual(s[(stamp(2024, 1, 1), 'EXR.M.JPY.EUR.SP00.A')], 159.46)
        self.assertEqual(s[(stamp(2024, 1, 1), 'EXR.M.USD.EUR.SP00.A')], 1.0905)
        one = ECB_CSV.split(b'\n')[:3]
        with FakeWeb({f'{ecb.BASE_URL}/data/EXR/M.USD.EUR.SP00.A': Response(content=b'\n'.join(one) + b'\n')}):
            s = ecb_series_ts(['EXR.M.USD.EUR.SP00.A'], datetime.date(2024, 1, 1), datetime.date(2024, 2, 29))
        self.assertEqual(list(s.index.get_level_values('id').unique()), ['EXR.M.USD.EUR.SP00.A'])
        with FakeWeb({ecb.BASE_URL: Response(text='No results found.', status_code=404)}):
            with self.assertRaisesRegex(LookupError, 'no observations of EXR.D.XXX.EUR.SP00.A'):
                ecb_series_ts(['EXR.D.XXX.EUR.SP00.A'], datetime.date(2024, 1, 1), datetime.date(2024, 1, 2))
        with self.assertRaisesRegex(ValueError, "isn't a series key"):
            ecb_series_ts(['not a key'], datetime.date(2024, 1, 1), datetime.date(2024, 1, 2))


class TestEurostat(unittest.TestCase):

    def setUp(self):
        clear_caches(eurostat._web)

    def test_reads_json_stat_with_one_series_for_each_varying_dimension(self):
        payload = {
            'version': '2.0', 'class': 'dataset', 'id': ['freq', 'unit', 'coicop', 'geo', 'time'], 'size': [1, 1, 1, 2, 3],
            'dimension': {'freq': {'category': {'index': {'M': 0}}}, 'unit': {'category': {'index': {'RCH_A': 0}}},
                          'coicop': {'category': {'index': {'CP00': 0}}}, 'geo': {'category': {'index': {'DE': 0, 'FR': 1}}},
                          'time': {'category': {'index': {'2024-01': 0, '2024-02': 1, '2024M03': 2}}}},
            'value': {'0': 3.1, '1': 2.7, '3': 3.4, '4': 3.2, '5': 2.4},
            'role': {'time': ['time'], 'geo': ['geo']},
        }
        with FakeWeb({f'{eurostat.BASE_URL}/data/prc_hicp_manr': Response(payload)}) as fake:
            s = eurostat_ts('prc_hicp_manr', {'geo': 'DE,FR', 'coicop': 'CP00'}, '2024-01', '2024-03')
        self.assertEqual(s[(stamp(2024, 3, 1), 'FR')], 2.4)
        self.assertTrue(pd.isna(s[(stamp(2024, 3, 1), 'DE')]))
        self.assertEqual(s[(stamp(2024, 1, 1), 'FR')], 3.4)
        params = fake.requests[0].param_list
        self.assertIn(('geo', 'DE'), params)
        self.assertIn(('geo', 'FR'), params)
        self.assertIn(('sinceTimePeriod', '2024-01'), params)
        with self.assertRaisesRegex(ValueError, "isn't a dataset's code"):
            eurostat_ts('prc hicp')


class TestImf(unittest.TestCase):

    def setUp(self):
        clear_caches(imf._web)

    def test_reads_an_indicator_for_countries_and_years(self):
        payload = {'values': {'NGDP_RPCH': {'USA': {'2022': 1.9, '2023': 2.5, '2024': 2.8}, 'DEU': {'2023': -0.3}}}}
        with FakeWeb({f'{imf.BASE_URL}/NGDP_RPCH/USA/DEU': Response(payload)}) as fake:
            s = imf_indicator_ts('ngdp_rpch', ['USA', 'DEU'], 2023, 2024)
        self.assertEqual(s[(stamp(2023, 1, 1), 'DEU')], -0.3)
        self.assertTrue(pd.isna(s[(stamp(2024, 1, 1), 'DEU')]))
        self.assertNotIn(stamp(2022, 1, 1), s.index.get_level_values('timestamp'))
        self.assertEqual(fake.requests[0].params, {'periods': '2023,2024'})
        with FakeWeb({imf.BASE_URL: Response({'values': {}})}), self.assertRaisesRegex(LookupError, 'no values of X'):
            imf_indicator_ts('X', ['USA'])

    def test_lists_and_searches_the_indicators(self):
        payload = {'indicators': {'': {}, 'NGDP_RPCH': {'label': 'Real GDP growth', 'unit': 'Annual percent change',
                                                        'dataset': 'WEO', 'source': 'World Economic Outlook'},
                                  'PCPIPCH': {'label': 'Inflation rate, average consumer prices', 'unit': 'Annual percent change'}}}
        with FakeWeb({f'{imf.BASE_URL}/indicators': Response(payload)}):
            self.assertEqual(imf_indicators().index.tolist(), ['NGDP_RPCH', 'PCPIPCH'])
            self.assertEqual(imf_indicators('gdp growth').index.tolist(), ['NGDP_RPCH'])


class TestFred(unittest.TestCase):

    def setUp(self):
        clear_caches(fred._web)
        patcher = patch.dict(os.environ, {'FRED_API_KEY': 'abcdef0123456789'})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_reads_observations_with_the_key_and_keeps_answers_without_it(self):
        observations = {'observations': [{'date': '2024-01-01', 'value': '3.7'}, {'date': '2024-02-01', 'value': '.'}]}
        with FakeWeb({f'{fred.BASE_URL}/series/observations': Response(observations)}) as fake:
            s = fred_series_ts(['unrate'], datetime.date(2024, 1, 1), datetime.date(2024, 2, 29))
            fred_series_ts(['UNRATE'], datetime.date(2024, 1, 1), datetime.date(2024, 2, 29))
        self.assertEqual(s[(stamp(2024, 1, 1), 'UNRATE')], 3.7)
        self.assertEqual(len(s), 1)  # FRED writes . for a missing observation
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(fake.requests[0].params['api_key'], 'abcdef0123456789')
        self.assertNotIn('abcdef0123456789', repr(list(fred._web.cache.keys())))

    def test_needs_the_key_and_keeps_it_out_of_errors(self):
        with patch.dict(os.environ, {'FRED_API_KEY': ''}), self.assertRaisesRegex(ConnectionError, 'FRED_API_KEY'):
            fred_search('unemployment')
        error = Response({'error_code': 400, 'error_message': 'Bad Request. The value for variable api_key abcdef0123456789 is not registered.'}, 400)
        with FakeWeb({fred.BASE_URL: error}), self.assertRaises(Exception) as caught:
            fred_search('unemployment')
        self.assertIn('api_key *** is not registered', str(caught.exception))

    def test_searches_series(self):
        payload = {'seriess': [{'id': 'UNRATE', 'title': 'Unemployment Rate', 'frequency': 'Monthly', 'units': 'Percent',
                                'seasonal_adjustment': 'Seasonally Adjusted', 'observation_start': '1948-01-01',
                                'observation_end': '2024-05-01', 'last_updated': '2024-06-07', 'popularity': 95}]}
        with FakeWeb({f'{fred.BASE_URL}/series/search': Response(payload)}) as fake:
            df = fred_search('unemployment rate', count=5)
        self.assertEqual(df.loc['UNRATE', 'units'], 'Percent')
        self.assertEqual(fake.requests[0].params['limit'], '5')


if __name__ == '__main__':
    unittest.main()
