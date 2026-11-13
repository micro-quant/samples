import contextlib
import importlib.util
import inspect
import io
import os
import unittest

import pandas as pd

from examples.exceptions import basic, from_import
from examples.positions import filter as positions_filter
from examples.utils.df.convert_to_ts import handle as convert_to_ts
from examples.utils.df.read_csv import handle as read_csv


class TestExceptionBricks(unittest.TestCase):
    """exceptions.* are test bricks that raise on purpose; mq-init fixture 89 imports
    examples.exceptions.basic.handle, so its module path and signature must stay."""

    def call(self, module):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with self.assertRaisesRegex(Exception, '^Basic Exception$'):
                module.handle()
        return out.getvalue(), err.getvalue()

    def test_basic_prints_then_raises(self):
        self.assertEqual(self.call(basic), ('stdout log\n', 'stderr log\n'))

    def test_from_import_raises_through_basic(self):
        self.assertEqual(self.call(from_import), ('stdout log\n', 'stderr log\n'))

    def test_signature_and_docstring(self):
        for module in (basic, from_import):
            signature = inspect.signature(module.handle)
            self.assertEqual(list(signature.parameters), [])
            self.assertIs(signature.return_annotation, str)
            self.assertIn('test brick that fails on purpose', inspect.getdoc(module.handle))


class TestRemovedBricks(unittest.TestCase):
    def test_get_var_is_gone(self):
        # it copied any environment variable of the run, secrets included, into dashboards
        self.assertIsNone(importlib.util.find_spec('examples.utils.env'))


class TestSampleData(unittest.TestCase):
    def setUp(self):
        self.positions = read_csv('positions.csv')
        self.timeseries = read_csv('position_timeseries.csv')

    def test_made_up_codes_shared_by_both_files(self):
        for df in (self.positions, self.timeseries):
            self.assertEqual(sorted(df['fund'].unique()), ['DEMO-FUND-EU', 'DEMO-FUND-US'])
            self.assertEqual(sorted(df['manager'].unique()), ['demo_pm_1', 'demo_pm_2'])
        self.assertEqual(sorted(self.timeseries['strategy'].unique()), ['main'])
        self.assertEqual(sorted(self.timeseries['substrategy'].unique()), ['main_ca', 'main_eu'])

    def test_every_position_combination_is_present(self):
        combos = self.positions.groupby(['fund', 'manager', 'strategy', 'substrategy']).size()
        self.assertEqual(len(combos), 2 * 2 * 12)
        self.assertTrue((combos == 30).all())
        self.assertEqual(len(self.timeseries.groupby(['fund', 'manager', 'substrategy'])), 2 * 2 * 2)

    def test_positions_filter_on_the_sample(self):
        out = positions_filter.handle(self.positions, 'DEMO-FUND-EU', 'demo_pm_1', 'macro', 'macro_eu')
        self.assertEqual(len(out), 30)
        self.assertNotIn('fund', out.columns)
        self.assertEqual(sorted(out['symbol'].unique()),
                         ['AAPL', 'AMZN', 'BABA', 'GOOG', 'META', 'MSFT', 'NVDA', 'ORCL', 'SAP', 'TSLA'])


class TestPublicSampleData(unittest.TestCase):
    """The public datasets in data/, which the single-user app's samples read offline: one row a
    month with no gaps, and small, since the package and its data download with the app."""

    def months(self, timestamps):
        return list(pd.to_datetime(timestamps).dt.to_period('M'))

    def assertSmall(self, name):
        from examples.utils.df import read_csv as module
        self.assertLessEqual(os.path.getsize(os.path.join(module.DATA_DIR, name)), 50 * 1024, name)

    def test_euro_rates(self):
        df = read_csv('ecb_euro_rates_monthly.csv')
        self.assertSmall('ecb_euro_rates_monthly.csv')
        self.assertEqual(list(df.columns), ['date', 'AUD', 'CAD', 'CHF', 'GBP', 'JPY', 'NOK', 'NZD', 'SEK', 'USD', 'ZAR'])
        months = self.months(df['date'])
        self.assertEqual(months, list(pd.period_range('1999-01', '2026-09', freq='M')))
        # the ECB's last business day of the month, never a weekend
        self.assertTrue((pd.to_datetime(df['date']).dt.dayofweek < 5).all())
        self.assertTrue((pd.to_datetime(df['date']).dt.day >= 25).all())
        rates = df.drop(columns='date')
        self.assertFalse(rates.isna().any().any())
        self.assertTrue((rates > 0).all().all())
        # 1999-01-29, as the ECB published it
        self.assertEqual(df.iloc[0].tolist(), ['1999-01-29', 1.8087, 1.726, 1.6123, 0.691, 132.1, 8.5785, 2.1107, 8.88, 1.1384, 6.8804])

    def test_co2_at_mauna_loa(self):
        df = read_csv('co2_mauna_loa_monthly.csv')
        self.assertSmall('co2_mauna_loa_monthly.csv')
        self.assertEqual(list(df.columns), ['month', 'average', 'deseasonalized'])
        self.assertEqual(self.months(df['month']), list(pd.period_range('1958-03', '2026-08', freq='M')))
        for column in ('average', 'deseasonalized'):
            self.assertTrue(df[column].between(300, 450).all(), column)
        # NOAA's published monthly mean for May 2024
        self.assertEqual(df.set_index('month').loc['2024-05', 'average'], 426.9)
        # the trend rises every decade
        trend = df.set_index('month')['deseasonalized']
        self.assertTrue(all(trend[f'{y + 10}-01'] > trend[f'{y}-01'] for y in range(1960, 2020, 10)))

    def test_through_convert_to_ts(self):
        ts = convert_to_ts(read_csv('co2_mauna_loa_monthly.csv'), 'month', ['average', 'deseasonalized'])
        self.assertEqual(ts.index.names, ['timestamp', 'id'])
        self.assertEqual(len(ts), 2 * 822)


if __name__ == '__main__':
    unittest.main()
