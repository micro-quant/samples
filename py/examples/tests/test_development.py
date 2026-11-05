"""The World Bank's bricks, and those of the samples on its data: the Preston curve of life
expectancy against income, and income convergence, by country and year."""
import datetime
import math
import unittest

import numpy as np
import pandas as pd

import examples.apis.worldbank.client as worldbank
import examples.development.panel as panel_
from examples.apis.worldbank.countries import handle as wb_countries
from examples.apis.worldbank.indicator_ts import handle as wb_indicator_ts
from examples.apis.worldbank.indicators import handle as wb_indicators
from examples.apis.worldbank.panel import handle as wb_panel
from examples.development import catch_up, convergence, country, curve_shift, dispersion, gaps, growth, preston

from .http_fakes import FakeWeb, Response, clear_caches, preflighted

UTC = datetime.timezone.utc


def stamp(*args):
    return pd.Timestamp(datetime.datetime(*args, tzinfo=UTC))


class TestWorldBank(unittest.TestCase):

    def setUp(self):
        clear_caches(worldbank._web)

    def test_pages_through_an_indicator_by_the_codes_given(self):
        def values(request):
            page = int(request.params['page'])
            items = {1: [{'countryiso3code': 'USA', 'country': {'id': 'US', 'value': 'United States'}, 'date': '2021', 'value': 23.3e12},
                         {'countryiso3code': 'USA', 'country': {'id': 'US'}, 'date': '2020', 'value': 21.1e12}],
                     2: [{'countryiso3code': '', 'country': {'id': 'EU', 'value': 'European Union'}, 'date': '2021', 'value': None},
                         {'countryiso3code': 'EUU', 'country': {'id': 'EU'}, 'date': '2020', 'value': 15.4e12}]}[page]
            return Response([{'page': page, 'pages': 2, 'per_page': 1000, 'total': 4}, items])

        with FakeWeb({worldbank.BASE_URL: values}) as fake:
            s = wb_indicator_ts('NY.GDP.MKTP.CD', ['us', 'EUU'], 2020, 2021)
        self.assertEqual(s[(stamp(2021, 1, 1), 'US')], 23.3e12)
        self.assertEqual(s[(stamp(2020, 1, 1), 'EUU')], 15.4e12)
        self.assertTrue(pd.isna(s[(stamp(2021, 1, 1), 'EUU')]))
        self.assertEqual(fake.requests[0].path, f'{worldbank.BASE_URL}/country/US;EUU/indicator/NY.GDP.MKTP.CD')
        self.assertEqual(fake.requests[0].params['date'], '2020:2021')
        self.assertEqual(len(fake.requests), 2)

    def test_says_when_the_indicator_is_unknown(self):
        message = Response([{'message': [{'id': '120', 'key': 'Invalid value', 'value': 'The provided parameter value is not valid'}]}])
        with FakeWeb({worldbank.BASE_URL: message}), self.assertRaisesRegex(LookupError, 'not valid'):
            wb_indicator_ts('NOPE', ['US'], 2020, 2021)

    def test_lists_indicators_and_countries(self):
        indicators = [{'id': 'SP.POP.TOTL', 'name': 'Population, total', 'unit': '', 'sourceNote': 'Total population.',
                       'topics': [{'id': '19', 'value': 'Climate Change'}]},
                      {'id': 'NY.GDP.MKTP.CD', 'name': 'GDP (current US$)', 'sourceNote': '', 'topics': []}]
        countries = [{'id': 'FRA', 'iso2Code': 'FR', 'name': 'France', 'region': {'value': 'Europe & Central Asia '},
                      'incomeLevel': {'value': 'High income'}, 'capitalCity': 'Paris', 'latitude': '48.8566', 'longitude': '2.35097'},
                     {'id': 'EUU', 'iso2Code': 'EU', 'name': 'European Union', 'region': {'value': 'Aggregates'},
                      'incomeLevel': {'value': 'Aggregates'}, 'capitalCity': '', 'latitude': '', 'longitude': ''}]
        with FakeWeb({f'{worldbank.BASE_URL}/source/2/indicator': Response([{'pages': 1}, indicators]),
                      f'{worldbank.BASE_URL}/country': Response([{'pages': 1}, countries])}):
            self.assertEqual(wb_indicators('gdp current').index.tolist(), ['NY.GDP.MKTP.CD'])
            self.assertEqual(wb_countries().index.tolist(), ['FRA'])
            df = wb_countries(include_aggregates=True)
        self.assertEqual(df.loc['FRA', 'region'], 'Europe & Central Asia')
        self.assertTrue(pd.isna(df.loc['EUU', 'latitude']))

    def test_panel_from_json_stat_without_the_aggregates(self):
        # Two countries and the world, two indicators, two years, row-major as the API sends them
        stat = {'WDI': {'label': 'WDI data', 'source': 'World Development Indicators',
                        'value': [10.0, 11.0, None, 70.0, 1.0, 2.0, 50.0, 51.0, 3.0, 4.0, 60.0, 61.0],
                        'dimension': {'id': ['country', 'series', 'year'], 'size': [3, 2, 2],
                                      'role': {'time': ['year'], 'geo': ['country'], 'metric': ['series']},
                                      'country': {'category': {'index': {'WLD': 0, 'FRA': 1, 'IND': 2}}},
                                      'series': {'category': {'index': {'NY.GDP.PCAP.PP.KD': 0, 'SP.DYN.LE00.IN': 1}}},
                                      'year': {'category': {'index': {'2022': 0, '2023': 1}}}}}}
        countries = [{'id': 'FRA', 'iso2Code': 'FR', 'name': 'France', 'region': {'value': 'Europe & Central Asia'},
                      'incomeLevel': {'value': 'High income'}},
                     {'id': 'IND', 'iso2Code': 'IN', 'name': 'India', 'region': {'value': 'South Asia'},
                      'incomeLevel': {'value': 'Lower middle income'}},
                     {'id': 'WLD', 'iso2Code': '1W', 'name': 'World', 'region': {'value': 'Aggregates'}}]
        with FakeWeb({f'{worldbank.BASE_URL}/country/all/indicator': Response(stat),
                      f'{worldbank.BASE_URL}/country': Response([{'pages': 1}, countries])}) as fake:
            df = wb_panel(['NY.GDP.PCAP.PP.KD', 'SP.DYN.LE00.IN'], 2022, 2023)
            world = wb_panel(['NY.GDP.PCAP.PP.KD', 'SP.DYN.LE00.IN'], 2022, 2023, include_aggregates=True)
        self.assertEqual(df.columns.tolist(), ['country', 'name', 'region', 'income_level', 'year', 'NY.GDP.PCAP.PP.KD', 'SP.DYN.LE00.IN'])
        self.assertEqual(list(zip(df['country'], df['year'])), [('FRA', 2022), ('FRA', 2023), ('IND', 2022), ('IND', 2023)])
        self.assertEqual(df['NY.GDP.PCAP.PP.KD'].tolist(), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(df.loc[3, 'SP.DYN.LE00.IN'], 61.0)
        self.assertEqual(df.loc[0, 'region'], 'Europe & Central Asia')
        # The world, with no life expectancy in 2022
        world = world[world['country'] == 'WLD']
        self.assertEqual(world['NY.GDP.PCAP.PP.KD'].tolist(), [10.0, 11.0])
        self.assertTrue(math.isnan(world['SP.DYN.LE00.IN'].iloc[0]))
        self.assertEqual(world['SP.DYN.LE00.IN'].iloc[1], 70.0)
        request = fake.requests[0]
        self.assertEqual(request.url, f'{worldbank.BASE_URL}/country/all/indicator/NY.GDP.PCAP.PP.KD;SP.DYN.LE00.IN')
        self.assertEqual((request.params['format'], request.params['source'], request.params['date']), ('jsonstat', '2', '2022:2023'))
        self.assertTrue(all(preflighted(r) == [] for r in fake.requests))
        with self.assertRaisesRegex(ValueError, 'at least one indicator'):
            wb_panel([], 2022, 2023)


class TestPreston(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.panel = panel_.sample()

    def test_the_curve_of_a_made_up_panel(self):
        # Made with life = 30 + 9 log10(income) + 0.12 (year - 1990) + a country's gap
        out = preston.handle(self.panel, 2000)
        summary = dict(out['summary'].values)
        self.assertEqual(summary['Countries in 2000'], 60)
        self.assertAlmostEqual(summary['Years each doubling of income goes with'], 9 * math.log10(2), delta=0.5)
        self.assertEqual(len(out['income']), 60)
        self.assertTrue((np.diff(out['income'].to_numpy()) >= 0).all())
        pd.testing.assert_index_equal(out['income'].index.get_level_values('timestamp'), out['fitted'].index.get_level_values('timestamp'))
        with self.assertRaisesRegex(ValueError, 'pick a year from 1990 to 2023'):
            preston.handle(self.panel, 1980)

    def test_gaps_and_the_country_selected(self):
        table = gaps.handle(self.panel, 2023)
        self.assertEqual(table.columns.tolist(), ['name', 'region', 'country', 'income', 'outcome', 'expected', 'gap'])
        self.assertTrue((np.diff(table['gap'].to_numpy()) <= 0).all())
        self.assertAlmostEqual(float(table['gap'].mean()), 0, delta=0.05)
        out = country.handle(self.panel, 'country 07')
        path = out['path']
        self.assertEqual(list(path.index.get_level_values('id').unique()), ['Country 07', 'Expected at its income'])
        self.assertEqual(path.index.get_level_values('timestamp')[0], stamp(1990, 1, 1))
        summary = dict(out['summary'].values)
        parts = [v for k, v in summary.items() if k.startswith('From')]
        self.assertAlmostEqual(sum(parts), summary['Gain'], delta=0.15)
        self.assertEqual(dict(country.handle(self.panel, 'C07')['summary'].values), summary)
        with self.assertRaisesRegex(LookupError, 'no country Atlantis'):
            country.handle(self.panel, 'Atlantis')

    def test_the_curve_rises(self):
        out = curve_shift.handle(self.panel)
        levels = out['levels'].xs('At $10,000', level='id')
        # 0.12 years a year, at any income
        self.assertAlmostEqual(levels.iloc[-1] - levels.iloc[0], 0.12 * 33, delta=0.5)
        summary = dict(out['summary'].values)
        self.assertAlmostEqual(summary["% of it from incomes' growth"] + summary["% of it from the curve's rise"], 100, delta=2)


class TestConvergence(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.panel = panel_.sample(countries=120)

    def test_poorer_countries_grow_faster(self):
        # Made with growth 0.4 points less a year for each tenfold income, and noise
        out = convergence.handle(self.panel, 1990, 2023)
        summary = dict(out['summary'].values)
        self.assertLess(summary['Slope: points of growth a year for 10× the income'], 0)
        self.assertGreater(summary['Speed of convergence, % a year'], 0)
        self.assertEqual(len(out['initial']), 120)
        with self.assertRaisesRegex(ValueError, 'at least 5 years'):
            convergence.handle(self.panel, 2020, 2023)

    def test_dispersion_growth_and_catch_up(self):
        s = dispersion.handle(self.panel)
        self.assertEqual(list(s.index.get_level_values('id').unique()), ['Countries', 'People, by population'])
        logs = np.log(self.panel[self.panel['year'] == 1990][panel_.INCOME])
        self.assertAlmostEqual(s[(stamp(1990, 1, 1), 'Countries')], logs.std(ddof=1), places=3)
        table = growth.handle(self.panel, 1990, 2023)
        self.assertTrue((np.diff(table['growth'].to_numpy()) <= 0).all())
        self.assertFalse(table['people'].isna().any())
        out = catch_up.handle(self.panel, 'Country 07', reference='C01')
        path = out['path']
        self.assertEqual(path.index.get_level_values('id')[0], 'Country 07, % of Country 01')
        rows = self.panel.set_index(['country', 'year'])[panel_.INCOME]
        self.assertAlmostEqual(path.iloc[0], round(100 * rows[('C07', 1990)] / rows[('C01', 1990)], 2))
