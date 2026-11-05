"""The keyless API Link Bricks that run in both editions, on answers written as each API documents
them: Open-Meteo, REST Countries, Wikimedia's pageviews, GitHub and CoinGecko. Each sends only
the headers a browser sends across origins without asking the server first."""
import datetime
import unittest
from unittest.mock import patch

import pandas as pd

import examples.apis.coingecko.client as coingecko
import examples.apis.github.client as github
import examples.apis.openmeteo.client as openmeteo
import examples.apis.restcountries.client as restcountries
import examples.apis.wikipedia.client as wikipedia
from examples.apis.coingecko.close_ts import handle as cg_close_ts
from examples.apis.coingecko.markets import handle as cg_markets
from examples.apis.github.releases import handle as gh_releases
from examples.apis.github.repos import handle as gh_repos
from examples.apis.openmeteo.daily_ts import handle as om_daily_ts
from examples.apis.openmeteo.hourly_ts import handle as om_hourly_ts
from examples.apis.openmeteo.places import handle as om_places
from examples.apis.restcountries.countries import handle as rc_countries
from examples.apis.wikipedia.pageviews_ts import handle as wp_pageviews_ts
from examples.apis.wikipedia.top_articles import handle as wp_top_articles
from examples.utils import web

from .http_fakes import FakeWeb, Response, clear_caches, preflighted

UTC = datetime.timezone.utc
BERLIN = {'results': [{'id': 2950159, 'name': 'Berlin', 'latitude': 52.52437, 'longitude': 13.41053, 'elevation': 74.0,
                       'timezone': 'Europe/Berlin', 'population': 3426354, 'country_code': 'DE', 'country': 'Germany',
                       'admin1': 'Land Berlin'},
                      {'id': 5083330, 'name': 'Berlin', 'latitude': 44.46867, 'longitude': -71.18508, 'elevation': 311.0,
                       'timezone': 'America/New_York', 'population': 9367, 'country_code': 'US', 'country': 'United States',
                       'admin1': 'New Hampshire'}]}


def stamp(*args):
    return pd.Timestamp(datetime.datetime(*args, tzinfo=UTC))


class SimpleRequests(unittest.TestCase):

    def assert_simple(self, fake):
        for request in fake.requests:
            self.assertEqual(request.method, 'GET', request.url)
            self.assertEqual(preflighted(request), [], request.url)


class TestOpenMeteo(SimpleRequests):

    def setUp(self):
        clear_caches(openmeteo._web)
        patcher = patch.object(openmeteo, '_today', lambda: datetime.date(2024, 6, 15))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_finds_places(self):
        with FakeWeb({openmeteo.GEOCODING_URL: Response(BERLIN)}) as fake:
            df = om_places('Berlin', count=5)
        self.assertEqual(df['country_code'].tolist(), ['DE', 'US'])
        self.assertEqual(df['population'].tolist(), [3426354.0, 9367.0])
        self.assertEqual(fake.requests[0].params, {'name': 'Berlin', 'count': '5', 'language': 'en', 'format': 'json'})
        with FakeWeb({openmeteo.GEOCODING_URL: Response({'generationtime_ms': 0.5})}):
            with self.assertRaisesRegex(LookupError, 'knows no place named Atlantis'):
                om_places('Atlantis')
        self.assert_simple(fake)

    def test_daily_weather_from_the_archive_and_the_forecast_by_place(self):
        def archive(request):
            return Response({'daily': {'time': ['2024-06-06', '2024-06-07'], 'temperature_2m_max': [21.5, None],
                                       'precipitation_sum': [0.0, 1.2]}})

        def forecast(request):
            return Response({'daily': {'time': ['2024-06-08', '2024-06-09'], 'temperature_2m_max': [23.0, 24.5],
                                       'precipitation_sum': [0.0, 0.0]}})

        with FakeWeb({openmeteo.GEOCODING_URL: Response(BERLIN), openmeteo.ARCHIVE_URL: archive,
                      openmeteo.FORECAST_URL: forecast}) as fake:
            s = om_daily_ts('Berlin, US', datetime.date(2024, 6, 6), datetime.date(2024, 6, 9),
                            variables=['temperature_2m_max', 'precipitation_sum'])
        self.assertEqual(s[(stamp(2024, 6, 9), 'temperature_2m_max')], 24.5)
        self.assertTrue(pd.isna(s[(stamp(2024, 6, 7), 'temperature_2m_max')]))
        self.assertEqual(s.index.get_level_values('id').unique().tolist(), ['temperature_2m_max', 'precipitation_sum'])
        geocode, past, ahead = fake.requests
        self.assertEqual((past.params['latitude'], past.params['longitude']), ('44.46867', '-71.18508'))  # the US one
        self.assertEqual((past.params['start_date'], past.params['end_date']), ('2024-06-06', '2024-06-07'))
        self.assertEqual((ahead.params['start_date'], ahead.params['end_date']), ('2024-06-08', '2024-06-09'))
        self.assertEqual(ahead.params['timezone'], 'auto')
        self.assert_simple(fake)

    def test_hourly_weather_in_utc_by_coordinates(self):
        payload = {'hourly': {'time': [1704067200, 1704070800], 'temperature_2m': [1.5, 1.25], 'precipitation': [0.0, 0.1]}}
        with FakeWeb({openmeteo.ARCHIVE_URL: Response(payload)}) as fake:
            s = om_hourly_ts('52.52, 13.41', datetime.date(2024, 1, 1), datetime.date(2024, 1, 1))
        self.assertEqual(s[(stamp(2024, 1, 1, 1), 'precipitation')], 0.1)
        self.assertEqual(fake.requests[0].params['timeformat'], 'unixtime')
        self.assertEqual(fake.requests[0].params['timezone'], 'UTC')

    def test_says_what_it_cant_do(self):
        with self.assertRaisesRegex(ValueError, '16 days ahead'):
            om_daily_ts('1,2', datetime.date(2024, 6, 1), datetime.date(2024, 7, 30))
        with self.assertRaisesRegex(ValueError, 'are not coordinates'):
            om_daily_ts('95,200', datetime.date(2024, 6, 1), datetime.date(2024, 6, 2))
        with FakeWeb({openmeteo.ARCHIVE_URL: Response({'error': True, 'reason': 'Cannot initialize WeatherVariable from invalid String value tmp'}, 400)}):
            with self.assertRaisesRegex(web.HttpError, 'invalid String value tmp'):
                om_daily_ts('1,2', datetime.date(2024, 1, 1), datetime.date(2024, 1, 2), variables=['tmp'])


COUNTRIES = [
    {'name': {'common': 'France', 'official': 'French Republic'}, 'cca2': 'FR', 'cca3': 'FRA', 'region': 'Europe',
     'subregion': 'Western Europe', 'capital': ['Paris'], 'population': 66351959, 'area': 551695.0, 'latlng': [46.0, 2.0],
     'currencies': {'EUR': {'name': 'Euro', 'symbol': '€'}}},
    {'name': {'common': 'Switzerland', 'official': 'Swiss Confederation'}, 'cca2': 'CH', 'cca3': 'CHE', 'region': 'Europe',
     'subregion': 'Western Europe', 'capital': ['Bern'], 'population': 8654622, 'area': 41284, 'latlng': [47, 8],
     'currencies': {'CHF': {'name': 'Swiss franc', 'symbol': 'Fr.'}}},
]


class TestRestCountries(SimpleRequests):

    def setUp(self):
        clear_caches(restcountries._web)

    def test_lists_a_regions_countries_with_ten_fields(self):
        with FakeWeb({f'{restcountries.BASE_URL}/region/europe': Response(COUNTRIES)}) as fake:
            df = rc_countries(region='Europe')
        self.assertEqual(df.index.tolist(), ['CHE', 'FRA'])
        self.assertEqual(df.loc['FRA', 'capital'], 'Paris')
        self.assertEqual(df.loc['CHE', 'area_km2'], 41284.0)
        self.assertEqual(df.loc['CHE', 'currencies'], 'CHF')
        self.assertEqual(len(fake.requests[0].params['fields'].split(',')), 10)
        self.assert_simple(fake)

    def test_lists_countries_by_code_or_all(self):
        with FakeWeb({f'{restcountries.BASE_URL}/alpha': Response(COUNTRIES[:1]),
                      f'{restcountries.BASE_URL}/all': Response(COUNTRIES)}) as fake:
            self.assertEqual(rc_countries(codes=['fr']).index.tolist(), ['FRA'])
            self.assertEqual(len(rc_countries()), 2)
        self.assertEqual(fake.requests[0].params['codes'], 'FR')


class TestWikipedia(SimpleRequests):

    def setUp(self):
        clear_caches(wikipedia._web)

    def test_pageviews_by_article_with_nan_where_one_has_none(self):
        def views(request):
            if 'JavaScript' in request.url:
                return Response({'items': [{'timestamp': '2024010100', 'views': 9000}]})
            if 'Nope' in request.url:
                return Response({'type': 'https://mediawiki.org/wiki/HyperSwitch/errors/not_found'}, 404)
            return Response({'items': [{'article': 'Python_(programming_language)', 'timestamp': '2024010100', 'views': 12000},
                                       {'timestamp': '2024010200', 'views': 13000}]})

        with FakeWeb({wikipedia.BASE_URL: views}) as fake:
            s = wp_pageviews_ts(['Python (programming language)', 'JavaScript', 'Nope'], datetime.date(2024, 1, 1), datetime.date(2024, 1, 2))
        self.assertEqual(s[(stamp(2024, 1, 2), 'Python (programming language)')], 13000.0)
        self.assertTrue(pd.isna(s[(stamp(2024, 1, 2), 'JavaScript')]))
        self.assertEqual(fake.requests[0].path, f'{wikipedia.BASE_URL}/per-article/en.wikipedia/all-access/user/'
                                                'Python_%28programming_language%29/daily/2024010100/2024010200')
        self.assert_simple(fake)
        with FakeWeb({wikipedia.BASE_URL: Response({}, 404)}), self.assertRaisesRegex(LookupError, 'no pageviews of Nope'):
            wp_pageviews_ts(['Nope'], datetime.date(2024, 1, 1), datetime.date(2024, 1, 2))

    def test_monthly_views_of_another_wiki(self):
        with FakeWeb({wikipedia.BASE_URL: Response({'items': [{'timestamp': '2024020100', 'views': 5}]})}) as fake:
            s = wp_pageviews_ts(['Berlin'], datetime.date(2024, 2, 10), datetime.date(2024, 3, 5), project='de', granularity='monthly')
        self.assertEqual(s.tolist(), [5.0])
        self.assertIn('/de.wikipedia/all-access/user/Berlin/monthly/2024020100/2024030500', fake.requests[0].path)
        with self.assertRaisesRegex(ValueError, 'daily or monthly'):
            wp_pageviews_ts(['Berlin'], datetime.date(2024, 2, 10), datetime.date(2024, 3, 5), granularity='hourly')

    def test_titles_keep_their_first_letter_on_a_wiktionary(self):
        payload = Response({'items': [{'timestamp': '2024010100', 'views': 7}]})
        with FakeWeb({wikipedia.BASE_URL: payload}) as fake:
            wp_pageviews_ts(['apple'], datetime.date(2024, 1, 1), datetime.date(2024, 1, 1), project='en.wiktionary')
            wp_pageviews_ts(['python (programming language)'], datetime.date(2024, 1, 1), datetime.date(2024, 1, 1))
        self.assertIn('/en.wiktionary/all-access/user/apple/daily/', fake.requests[0].path)
        self.assertIn('/en.wikipedia/all-access/user/Python_%28programming_language%29/daily/', fake.requests[1].path)

    def test_top_articles(self):
        payload = {'items': [{'articles': [{'article': 'Main_Page', 'views': 5000000, 'rank': 1},
                                           {'article': 'Euro_2024', 'views': 900000, 'rank': 2}]}]}
        with FakeWeb({wikipedia.BASE_URL: Response(payload)}) as fake:
            df = wp_top_articles(datetime.date(2024, 6, 30), count=1)
        self.assertEqual(df.to_dict('list'), {'article': ['Main Page'], 'views': [5000000]})
        self.assertTrue(fake.requests[0].path.endswith('/top/en.wikipedia/all-access/2024/06/30'))


class TestGitHub(SimpleRequests):

    def setUp(self):
        clear_caches(github._web)

    def test_lists_repositories_and_releases(self):
        repos = [{'name': 'pandas', 'description': 'Flexible data analysis', 'language': 'Python', 'stargazers_count': 45000,
                  'forks_count': 18000, 'open_issues_count': 3500, 'license': {'spdx_id': 'BSD-3-Clause'}, 'archived': False,
                  'fork': False, 'created_at': '2010-08-24T01:37:33Z', 'pushed_at': '2024-06-01T10:00:00Z',
                  'html_url': 'https://github.com/pandas-dev/pandas'},
                 {'name': 'old', 'description': None, 'language': None, 'stargazers_count': 1, 'forks_count': 0,
                  'open_issues_count': 0, 'license': None, 'archived': True, 'fork': True, 'created_at': '2012-01-01T00:00:00Z',
                  'pushed_at': None, 'html_url': 'https://github.com/pandas-dev/old'}]
        releases = [{'tag_name': 'v2.2.2', 'name': 'Pandas 2.2.2', 'published_at': '2024-04-10T19:00:00Z', 'prerelease': False,
                     'draft': False, 'author': {'login': 'lithomas1'}, 'assets': [{'download_count': 10}, {'download_count': 5}],
                     'html_url': 'https://github.com/pandas-dev/pandas/releases/tag/v2.2.2'},
                    {'tag_name': 'v3.0.0rc0', 'name': '', 'published_at': '2024-05-01T00:00:00Z', 'prerelease': True, 'draft': False,
                     'author': None, 'assets': [], 'html_url': 'x'},
                    {'tag_name': 'draft', 'draft': True}]
        with FakeWeb({f'{github.BASE_URL}/users/pandas-dev/repos': Response(repos),
                      f'{github.BASE_URL}/repos/pandas-dev/pandas/releases': Response(releases)}) as fake:
            df = gh_repos('https://github.com/pandas-dev', count=10)
            rel = gh_releases('pandas-dev/pandas')
            stable = gh_releases('pandas-dev/pandas', include_prereleases=False)
        self.assertEqual(df.loc['pandas', 'stars'], 45000)
        self.assertEqual(df.loc['old', 'license'], '')
        self.assertEqual(df['pushed_at'].iloc[0], stamp(2024, 6, 1, 10))
        self.assertEqual(rel.index.tolist(), ['v2.2.2', 'v3.0.0rc0'])
        self.assertEqual(rel.loc['v2.2.2', 'downloads'], 15)
        self.assertEqual(stable.index.tolist(), ['v2.2.2'])
        self.assertEqual(fake.requests[0].params, {'sort': 'updated', 'direction': 'desc', 'type': 'owner', 'per_page': '10', 'page': '1'})
        self.assertEqual(fake.requests[0].headers['Accept'], 'application/vnd.github+json')
        self.assert_simple(fake)

    def test_takes_github_addresses_in_their_common_forms(self):
        for address in ('pandas-dev/pandas', 'github.com/pandas-dev/pandas', 'www.github.com/pandas-dev/pandas',
                        'https://www.github.com/pandas-dev/pandas', 'https://github.com/pandas-dev/pandas/releases',
                        'https://github.com/pandas-dev/pandas.git', 'HTTP://GitHub.com/pandas-dev/pandas/tree/main?tab=readme#readme',
                        'github.com/pandas-dev/pandas#readme'):
            self.assertEqual(github._name(address, 'a repository', 'x', 2), 'pandas-dev/pandas', address)
        for address in ('pandas-dev', 'github.com/pandas-dev', 'https://www.github.com/pandas-dev/',
                        'https://github.com/pandas-dev?tab=repositories', 'https://github.com/pandas-dev/pandas'):
            self.assertEqual(github._name(address, 'a user', 'x', 1), 'pandas-dev', address)
        with FakeWeb({github.BASE_URL: Response([])}) as fake:
            gh_repos('https://www.github.com/pandas-dev', count=5)
            gh_releases('github.com/pandas-dev/pandas.git', count=5)
        self.assertEqual([r.path for r in fake.requests], [f'{github.BASE_URL}/users/pandas-dev/repos',
                                                           f'{github.BASE_URL}/repos/pandas-dev/pandas/releases'])
        with self.assertRaisesRegex(ValueError, 'Give a user or an organization'):
            gh_repos('https://github.com/')
        with self.assertRaisesRegex(ValueError, 'as owner/name, such as pandas-dev/pandas, not pandas-dev'):
            gh_releases('github.com/pandas-dev')

    def test_stable_releases_page_past_the_latest_pre_releases(self):
        # The newest 120 releases are pre-releases: count stable ones are on the second page
        releases = [{'tag_name': f'v{i}', 'prerelease': i < 120, 'assets': []} for i in range(250)]

        def pages(request):
            page, per_page = int(request.params['page']), int(request.params['per_page'])
            return Response(releases[(page - 1) * per_page: page * per_page])

        with FakeWeb({github.BASE_URL: pages}) as fake:
            stable = gh_releases('owner/repo', count=10, include_prereleases=False)
        self.assertEqual(stable.index.tolist(), [f'v{i}' for i in range(120, 130)])
        self.assertEqual([(r.params['page'], r.params['per_page']) for r in fake.requests], [('1', '100'), ('2', '100')])
        clear_caches(github._web)
        with FakeWeb({github.BASE_URL: pages}) as fake:
            every = gh_releases('owner/repo', count=10)
        self.assertEqual(every.index.tolist(), [f'v{i}' for i in range(10)])
        self.assertEqual([(r.params['page'], r.params['per_page']) for r in fake.requests], [('1', '10')])

    def test_stable_releases_stop_at_the_last_page_or_max_pages(self):
        only_pre = [{'tag_name': f'v{i}', 'prerelease': True, 'assets': []} for i in range(30)]
        with FakeWeb({github.BASE_URL: Response(only_pre)}) as fake:
            self.assertEqual(len(gh_releases('owner/repo', count=10, include_prereleases=False)), 0)
        self.assertEqual(len(fake.requests), 1)
        clear_caches(github._web)
        full = [{'tag_name': 'rc', 'prerelease': True, 'assets': []}] * github.PER_PAGE
        with FakeWeb({github.BASE_URL: Response(full)}) as fake:
            gh_releases('owner/repo', count=10, include_prereleases=False)
        self.assertEqual(len(fake.requests), github.MAX_PAGES)

    def test_says_when_the_hourly_limit_is_reached(self):
        limited = Response({'message': 'API rate limit exceeded for 1.2.3.4.'}, 403,
                           headers={'x-ratelimit-remaining': '0', 'x-ratelimit-limit': '60', 'x-ratelimit-reset': '1718445600'})
        with FakeWeb({github.BASE_URL: limited}), self.assertRaisesRegex(web.HttpError, "limit of 60 requests an hour without a token "
                                                                          'was reached while getting the releases of a/b; it resets at 10:00 UTC'):
            gh_releases('a/b')
        with self.assertRaisesRegex(ValueError, 'as owner/name'):
            gh_releases('pandas')


class TestCoinGecko(SimpleRequests):

    def setUp(self):
        clear_caches(coingecko._web)

    def test_takes_each_days_last_price_with_midnight_closing_the_day_before(self):
        day = 86400 * 1000
        start = int(stamp(2024, 1, 1).timestamp() * 1000)
        prices = {'bitcoin': [[start, 42000.0], [start + day // 2, 42500.0], [start + day, 44000.0], [start + day + 3600000, 44100.0],
                              [start + 2 * day, 45000.0]],
                  'ethereum': [[start + day, 2300.0]]}

        def chart(request):
            coin = request.path.split('/coins/')[1].split('/')[0]
            return Response({'prices': prices[coin], 'market_caps': [], 'total_volumes': []})

        with FakeWeb({f'{coingecko.BASE_URL}/coins/': chart}) as fake:
            s = cg_close_ts(['Bitcoin', 'ethereum'], datetime.date(2024, 1, 1), datetime.date(2024, 1, 2))
        self.assertEqual(s[(stamp(2024, 1, 1), 'bitcoin')], 44000.0)  # the price at the next midnight closes the day
        self.assertEqual(s[(stamp(2024, 1, 2), 'bitcoin')], 45000.0)
        self.assertEqual(s[(stamp(2024, 1, 1), 'ethereum')], 2300.0)
        self.assertTrue(pd.isna(s[(stamp(2024, 1, 2), 'ethereum')]))
        self.assertEqual(fake.requests[0].params, {'vs_currency': 'usd', 'from': str(start // 1000), 'to': str(start // 1000 + 2 * 86400)})
        self.assert_simple(fake)

    def test_says_when_the_range_is_beyond_the_free_history(self):
        error = Response({'error': {'status': {'error_code': 10012, 'error_message': 'Your request exceeds the allowed time range. '
                                                                                     'Public API users are limited to querying historical data within the past 365 days.'}}}, 401)
        with FakeWeb({coingecko.BASE_URL: error}), self.assertRaisesRegex(web.HttpError, 'within the past 365 days'):
            cg_close_ts(['bitcoin'], datetime.date(2020, 1, 1), datetime.date(2020, 1, 2))

    def test_lists_the_markets(self):
        payload = [{'id': 'bitcoin', 'symbol': 'btc', 'name': 'Bitcoin', 'market_cap_rank': 1, 'current_price': 65000,
                    'market_cap': 1.28e12, 'total_volume': 3.1e10, 'price_change_percentage_24h': -1.5,
                    'last_updated': '2024-06-15T10:00:00.000Z'}]
        with FakeWeb({f'{coingecko.BASE_URL}/coins/markets': Response(payload)}) as fake:
            df = cg_markets('EUR', count=300)
        self.assertEqual(df.loc['bitcoin', 'symbol'], 'BTC')
        self.assertEqual(df.loc['bitcoin', 'price'], 65000.0)
        self.assertEqual(fake.requests[0].params['per_page'], '250')
        self.assertEqual(fake.requests[0].params['vs_currency'], 'eur')


if __name__ == '__main__':
    unittest.main()
