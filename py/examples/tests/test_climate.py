"""The bricks of the global temperature sample: the global-temp dataset's monthly anomalies,
and their trend, change point, decades and months against a baseline."""
import datetime
import unittest

import numpy as np
import pandas as pd

import examples.apis.global_temp.client as global_temp
import examples.climate.anomalies as anomalies_
from examples.apis.global_temp.monthly_ts import handle as monthly_ts
from examples.climate import decade, decades, stripes, trend

from .http_fakes import FakeWeb, Response, clear_caches, preflighted

CSV = '''Source,Year,Mean
GCAG,1850-01,-0.7337
GCAG,1850-02,-0.3604
GISTEMP,1880-01,-0.19
GISTEMP,1880-02,-0.26
GISTEMP,1880-03,
'''


def stamp(*args):
    return pd.Timestamp(*args, tz='UTC')


def made_up(first=1900, last=2009, change=1970, slope=0.02):
    '''Monthly anomalies flat until `change`, then rising by `slope` °C a year, with no noise.'''
    stamps = pd.date_range(f'{first}-01-01', f'{last}-12-01', freq='MS', tz='UTC')
    years = stamps.year.to_numpy() + (stamps.month.to_numpy() - 1) / 12
    return anomalies_.series(slope * np.maximum(years - change, 0), stamps, ['Made up'] * len(stamps))


class TestGlobalTemp(unittest.TestCase):

    def setUp(self):
        clear_caches(global_temp._web)

    def test_monthly_anomalies_by_source(self):
        with FakeWeb({global_temp.MONTHLY_URL: Response(text=CSV)}) as fake:
            s = monthly_ts()
            both = monthly_ts(['gistemp', 'GCAG'])
        self.assertEqual(s.index.get_level_values('id').unique().tolist(), ['GISTEMP'])
        # A month with no value is left out
        self.assertEqual(s.to_dict(), {(stamp(1880, 1, 1), 'GISTEMP'): -0.19, (stamp(1880, 2, 1), 'GISTEMP'): -0.26})
        self.assertEqual(both[(stamp(1850, 2, 1), 'GCAG')], -0.3604)
        self.assertTrue(np.isnan(both[(stamp(1850, 1, 1), 'GISTEMP')]))
        # Read once, as a browser reads across sites without asking first
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(fake.requests[0].method, 'GET')
        self.assertEqual(preflighted(fake.requests[0]), [])

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, 'No source HADCRUT'):
            monthly_ts(['HadCRUT'])
        with FakeWeb({global_temp.MONTHLY_URL: Response(text='Year,Anomaly\n2024,1.2\n')}):
            with self.assertRaisesRegex(ValueError, "isn't the table of Source, Year and Mean"):
                monthly_ts()
        clear_caches(global_temp._web)
        with FakeWeb({global_temp.MONTHLY_URL: Response(text='Source,Year,Mean\nGCAG,1850-01,-0.7\n')}):
            with self.assertRaisesRegex(LookupError, 'no monthly anomalies of GISTEMP'):
                monthly_ts()


class TestClimate(unittest.TestCase):

    def test_rebased_on_another_baseline(self):
        s = anomalies_.monthly(made_up(), 'test')
        rebased = anomalies_.rebased(s, 2000, 2009, 'test')
        base = anomalies_.baseline(rebased, 2000, 2009)
        # Each calendar month of the baseline averages 0
        np.testing.assert_allclose(base.groupby(base.index.month).mean(), 0, atol=1e-12)
        self.assertAlmostEqual(rebased.iloc[0], -s[s.index.year >= 2000].groupby(lambda t: t.month).mean().iloc[0])
        with self.assertRaisesRegex(ValueError, 'no value for every month from 1850 to 1880'):
            anomalies_.rebased(s, 1850, 1880, 'test')
        with self.assertRaisesRegex(ValueError, 'after baseline_end'):
            anomalies_.rebased(s, 1990, 1980, 'test')

    def test_the_trend_finds_the_change_point(self):
        out = trend.handle(made_up(), baseline_start=1900, baseline_end=1929)
        summary = dict(out['summary'].itertuples(index=False))
        self.assertEqual(summary['Change point (year)'], 1970)
        self.assertAlmostEqual(summary['Warming from 1900 to 1970 (°C a decade)'], 0, places=2)
        self.assertAlmostEqual(summary['Warming from 1970 to 2009 (°C a decade)'], 0.2, places=2)
        self.assertAlmostEqual(summary['R² of two trends'], 1, places=3)
        self.assertLess(summary['R² of one trend'], 0.9)
        self.assertEqual(summary['Warmest year, 2009 (°C)'], summary['2009, the last whole year (°C)'])
        annual = out['annual']
        self.assertEqual(annual.index.get_level_values('id').unique().tolist(), ['Each year', 'One trend', 'Two trends'])
        self.assertEqual(annual[(stamp(2009, 1, 1), 'Each year')], round(0.02 * (2009 + 5.5 / 12 - 1970), 3))
        np.testing.assert_allclose(annual.xs('Two trends', level='id'), annual.xs('Each year', level='id'), atol=0.01)

    def test_the_trend_needs_whole_years(self):
        # 2010 has one month only, so it isn't a whole year
        s = pd.concat([made_up(1951, 1985), anomalies_.series([0.5], [stamp(2010, 1, 1)], ['Made up'])])
        out = trend.handle(s, start_year=1951)
        self.assertEqual(out['annual'].index.get_level_values('timestamp').max(), stamp(1985, 1, 1))
        with self.assertRaisesRegex(ValueError, '25 whole years from 1961; give at least 31'):
            trend.handle(s, start_year=1961)

    def test_decades_and_the_decade_selected(self):
        s = made_up(1900, 2003)
        means = decades.handle(s, baseline_start=1900, baseline_end=1929)
        self.assertEqual(means.index.get_level_values('timestamp')[-1], stamp(2000, 1, 1))
        self.assertAlmostEqual(means[(stamp(1990, 1, 1), "Decade's mean")], 0.02 * (1994.5 + 5.5 / 12 - 1970), places=3)
        self.assertEqual(means[(stamp(1950, 1, 1), "Decade's mean")], 0)

        picked = decade.handle(s, decade=datetime.datetime(1987, 3, 4, 12), baseline_start=1900, baseline_end=1929)
        months = picked['months'].xs('Each month', level='id')
        self.assertEqual((months.index[0], months.index[-1]), (stamp(1980, 1, 1), stamp(1989, 12, 1)))
        summary = dict(picked['summary'].itertuples(index=False))
        self.assertEqual(summary['Months with an anomaly'], 120)
        # A flat baseline has no spread, so every warmer month is above it
        self.assertEqual(summary['Months above the baseline + 2 s.d.'], 120)
        self.assertEqual(summary["Months warmer than the baseline's warmest"], 120)
        self.assertEqual(picked['months'][(stamp(1980, 1, 1), 'Baseline + 2 s.d.')], 0)

        # The last decade, as far as the months go, when nothing is selected or the year is outside them
        for when in (None, datetime.datetime(1850, 1, 1)):
            last = decade.handle(s, decade=when, baseline_start=1900, baseline_end=1929)
            self.assertIn('Mean of the 2000s (°C)', last['summary']['measure'].tolist())
            self.assertEqual(len(last['months'].xs('Each month', level='id')), 48)

    def test_the_spread_is_two_standard_deviations_of_the_baseline(self):
        s = anomalies_.sample(1940, 2000)
        out = decade.handle(s, decade=datetime.datetime(1990, 1, 1), baseline_start=1951, baseline_end=1980)
        base = anomalies_.baseline(anomalies_.rebased(anomalies_.monthly(s, 'test'), 1951, 1980, 'test'), 1951, 1980)
        self.assertAlmostEqual(out['months'][(stamp(1990, 1, 1), 'Baseline − 2 s.d.')], round(-2 * base.std(ddof=1), 3))

    def test_stripes(self):
        table = stripes.handle(made_up(1900, 2003), baseline_start=1900, baseline_end=1929)
        self.assertEqual(table.index.tolist()[-2:], ['1990s', '2000s'])
        self.assertEqual(table.columns.tolist(), anomalies_.MONTHS)
        self.assertEqual(table.loc['1950s'].tolist(), [0.0] * 12)
        # The 2000s have no month after 2003's December, but every calendar month
        self.assertFalse(table.loc['2000s'].isna().any())
        partial = stripes.handle(pd.concat([made_up(1900, 1999), anomalies_.series([1.0], [stamp(2000, 1, 1)], ['Made up'])]),
                                 baseline_start=1900, baseline_end=1929)
        self.assertEqual(partial.loc['2000s'].notna().tolist(), [True] + [False] * 11)

    def test_fixtures(self):
        for brick in (trend, decades, decade, stripes):
            brick.handle(**brick.input_fixtures)


if __name__ == '__main__':
    unittest.main()
