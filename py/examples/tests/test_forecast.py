"""The bricks of the Python and R forecast sample: a made-up shop's monthly sales, loaded
and cleaned, split into a history and a holdout, and a model's forecast scored against a baseline."""
import datetime
import inspect
import unittest

import numpy as np
import pandas as pd

import examples.forecast.sales as sales
from examples.forecast import compare, monthly_sales, split

BRICKS = [compare, monthly_sales, split]


class TestBricks(unittest.TestCase):

    def test_each_brick_runs_on_its_fixtures(self):
        for module in BRICKS:
            self.assertLessEqual(set(module.input_fixtures), set(inspect.signature(module.handle).parameters),
                                 module.__name__)
            self.assertIsNotNone(module.handle(**module.input_fixtures), module.__name__)


class TestSales(unittest.TestCase):

    def test_the_export_has_text_months_and_lacks_march_2020(self):
        raw = sales.export()
        self.assertEqual(len(raw), sales.MONTHS - 1)
        self.assertEqual(raw['month'].iloc[0], '2016-01')
        self.assertNotIn('2020-03', set(raw['month']))
        self.assertTrue(raw['sales'].between(20, 200).all())

    def test_cleaning_gives_every_month_as_a_date_and_fills_the_gap(self):
        table = monthly_sales.handle()['table']
        self.assertEqual(list(table.columns), ['month', 'sales'])
        self.assertEqual(len(table), sales.MONTHS)
        self.assertEqual(str(table['month'].dt.tz), 'UTC')
        self.assertTrue((table['month'].dt.day == 1).all())
        march, = table.index[table['month'] == pd.Timestamp('2020-03-01', tz='UTC')]
        self.assertAlmostEqual(table['sales'][march], (table['sales'][march - 1] + table['sales'][march + 1]) / 2)

    def test_the_log_and_the_chart(self):
        plain, logged = monthly_sales.handle(), monthly_sales.handle(log=True)
        np.testing.assert_allclose(logged['table']['sales'], np.log(plain['table']['sales']))
        self.assertEqual(plain['chart'].index.names, ['timestamp', 'id'])
        self.assertEqual(set(logged['chart'].index.get_level_values('id')), {'Log sales'})

    def test_the_sales_peak_in_spring_and_grow(self):
        table = monthly_sales.handle()['table']
        by_month = table.groupby(table['month'].dt.month)['sales'].mean()
        self.assertEqual(by_month.idxmax(), 4)
        by_year = table.groupby(table['month'].dt.year)['sales'].sum()
        self.assertTrue((by_year.diff().dropna() > 0).all())


class TestSplit(unittest.TestCase):

    def setUp(self):
        self.table = monthly_sales.handle()['table']

    def test_the_last_months_by_default(self):
        parts = split.handle(self.table, holdout=6)
        self.assertEqual((len(parts['history']), len(parts['holdout'])), (102, 6))
        self.assertEqual(parts['holdout']['month'].iloc[0], pd.Timestamp('2024-07-01', tz='UTC'))

    def test_after_the_month_clicked(self):
        parts = split.handle(self.table, holdout=12, split_at=datetime.datetime(2021, 6, 15, 8))
        self.assertEqual(parts['history']['month'].iloc[-1], pd.Timestamp('2021-06-01', tz='UTC'))
        self.assertEqual(len(parts['holdout']), 12)

    def test_refuses_a_split_too_early_or_too_late(self):
        with self.assertRaisesRegex(ValueError, 'needs 24 or more'):
            split.handle(self.table, split_at=datetime.datetime(2017, 6, 1))
        with self.assertRaisesRegex(ValueError, 'past the table'):
            split.handle(self.table, holdout=12, split_at=datetime.datetime(2024, 3, 1))
        with self.assertRaisesRegex(ValueError, 'from 1 to 36'):
            split.handle(self.table, holdout=0)


class TestCompare(unittest.TestCase):

    def setUp(self):
        self.parts = split.handle(monthly_sales.handle()['table'])
        actual = self.parts['holdout']
        self.forecast = pd.DataFrame({'month': actual['month'], 'forecast': actual['sales'] + 2.0, 'lo_80': 0.0})

    def test_scores_both_forecasts(self):
        result = compare.handle(self.parts['history'], self.parts['holdout'], self.forecast, baseline='Seasonal naive')
        metrics = result['metrics'].set_index('model')
        self.assertEqual(list(metrics['language']), ['R', 'Python'])
        self.assertAlmostEqual(metrics.loc['ARIMA', 'MAE'], 2.0)
        naive = self.parts['history']['sales'].to_numpy()[-12:]
        errors = np.abs(naive - self.parts['holdout']['sales'].to_numpy())
        self.assertAlmostEqual(metrics.loc['Seasonal naive', 'MAE'], errors.mean())
        self.assertAlmostEqual(metrics.loc['Seasonal naive', 'MAPE'], (errors / self.parts['holdout']['sales']).mean() * 100)

    def test_holt_winters_and_the_chart(self):
        result = compare.handle(self.parts['history'], self.parts['holdout'], self.forecast)
        mape = result['metrics'].set_index('model').loc['Holt-Winters', 'MAPE']
        self.assertLess(mape, 15)
        ids = result['chart'].index.get_level_values('id')
        self.assertEqual(set(ids), {'Actual', 'ARIMA (R)', 'Holt-Winters (Python)'})
        self.assertEqual((ids == 'Actual').sum(), 36 + 12)
        self.assertEqual((ids == 'ARIMA (R)').sum(), 12)

    def test_takes_a_logarithm_back(self):
        logged = {name: part.assign(sales=np.log(part['sales'])) for name, part in self.parts.items()}
        forecast = self.forecast.assign(forecast=np.log(self.forecast['forecast']))
        result = compare.handle(logged['history'], logged['holdout'], forecast, baseline='Seasonal naive', log=True)
        self.assertAlmostEqual(result['metrics'].set_index('model').loc['ARIMA', 'MAE'], 2.0)

    def test_refuses_a_forecast_of_other_months(self):
        with self.assertRaisesRegex(ValueError, 'as many months as the holdout'):
            compare.handle(self.parts['history'], self.parts['holdout'], self.forecast.iloc[:6])
        with self.assertRaisesRegex(ValueError, 'baseline is'):
            compare.handle(self.parts['history'], self.parts['holdout'], self.forecast, baseline='Prophet')
