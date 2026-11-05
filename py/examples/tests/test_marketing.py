"""The bricks of the marketing and sales samples: an A/B test of a made-up checkout, and the
cohort retention and lifetime value of a made-up app's subscribers."""
import datetime
import inspect
import math
import unittest
import warnings
from unittest import mock

import pandas as pd

import examples.abtest.experiment as experiment
import examples.cohorts.subscribers as subscribers
from examples.abtest import cumulative, plan, results, sample_experiment
from examples.cohorts import channel_value, channels, curves, retention

BRICKS = [channel_value, channels, cumulative, curves, plan, results, retention, sample_experiment]


class TestBricks(unittest.TestCase):

    def test_each_brick_runs_on_its_fixtures(self):
        for module in BRICKS:
            self.assertLessEqual(set(module.input_fixtures), set(inspect.signature(module.handle).parameters),
                                 module.__name__)
            self.assertIsNotNone(module.handle(**module.input_fixtures), module.__name__)


class TestABTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.test = sample_experiment.handle()

    def test_the_sample_experiment(self):
        self.assertEqual(list(self.test.columns), experiment.COLUMNS)
        self.assertEqual(len(self.test), 2 * experiment.DAYS)
        self.assertEqual(set(self.test['variant']), {'A', 'B'})
        self.assertTrue((self.test['orders'] < self.test['visitors']).all())
        pd.testing.assert_frame_equal(sample_experiment.handle(), self.test)

    def test_the_two_proportion_test(self):
        # 200 of 10,000 against 260 of 10,000: z = 0.006 / sqrt(0.023 * 0.977 * 2 / 10,000) = 2.83
        out = experiment.compare(10000, 200, 10000, 260, 95.0)
        self.assertAlmostEqual(out['uplift'], 0.3)
        z = 0.006 / math.sqrt(0.023 * 0.977 * 2 / 10000)
        self.assertAlmostEqual(out['p_value'], math.erfc(z / math.sqrt(2)))
        spread = math.sqrt(0.02 * 0.98 / 10000 + 0.026 * 0.974 / 10000)
        self.assertAlmostEqual(out['uplift_from'], (0.006 - 1.959964 * spread) / 0.02, places=5)
        self.assertGreater(out['chance'], 0.99)
        same = experiment.compare(10000, 200, 10000, 200, 95.0)
        self.assertEqual((same['p_value'], round(same['chance'], 6)), (1.0, 0.5))

    def test_the_results(self):
        table = results.handle(self.test).set_index('measure')
        self.assertEqual(table.loc['Days'].tolist(), ['28', '28'])
        visitors = self.test.groupby('variant')['visitors'].sum()
        self.assertEqual(table.loc['Visitors', 'A'], f"{visitors['A']:,}")
        self.assertTrue(table.loc['Verdict', 'B'].startswith('B converts better'))
        self.assertEqual(table.loc['Verdict', 'A'], '')
        # Stopped early, the test can't tell yet
        early = results.handle(self.test, until=datetime.datetime(2025, 5, 8, 15, tzinfo=datetime.timezone.utc))
        early = early.set_index('measure')
        self.assertEqual(early.loc['Days', 'A'], '4')
        self.assertTrue(early.loc['Verdict', 'B'].startswith('No difference'))
        strict = results.handle(self.test, confidence=99.9).set_index('measure')
        self.assertTrue(strict.loc['Verdict', 'B'].startswith('No difference'))
        with self.assertRaisesRegex(ValueError, 'confidence'):
            results.handle(self.test, confidence=100.0)
        with self.assertRaisesRegex(ValueError, 'two'):
            results.handle(self.test[self.test['variant'] == 'A'])
        with self.assertRaisesRegex(KeyError, 'orders'):
            results.handle(self.test.drop(columns='orders'))

    def test_the_results_when_one_variant_has_no_orders(self):
        def day(orders_a, orders_b):
            return pd.DataFrame({
                'date': [datetime.datetime(2025, 5, 5)] * 2, 'variant': ['A', 'B'],
                'visitors': [1400, 1400], 'orders': [orders_a, orders_b], 'revenue': [0.0, 0.0],
            })
        # A has none and B has 10: B is better, and the uplift over nothing has no number
        table = results.handle(day(0, 10)).set_index('measure')
        self.assertEqual(table.loc['Verdict', 'B'], 'B converts better, at 95%')
        self.assertEqual(table.loc['Uplift in conversion (95% CI)', 'B'], '— (A has no orders)')
        self.assertGreater(float(table.loc["Chance it's better", 'B'].rstrip('%')), 99)
        # The reverse: A converts better, and B's uplift is -100%
        table = results.handle(day(10, 0)).set_index('measure')
        self.assertEqual(table.loc['Verdict', 'B'], 'A converts better, at 95%')
        self.assertTrue(table.loc['Uplift in conversion (95% CI)', 'B'].startswith('-100.0%'))
        # Neither has orders: no difference, and still no nan
        table = results.handle(day(0, 0)).set_index('measure')
        self.assertTrue(table.loc['Verdict', 'B'].startswith('No difference'))
        self.assertNotIn('nan', ' '.join(table['B']))

    def test_the_results_while_a_variant_has_no_visitors(self):
        rows = [('2025-05-05', 'A', 900, 30, 100.0), ('2025-05-05', 'B', 0, 0, 0.0),
                ('2025-05-06', 'A', 900, 28, 100.0), ('2025-05-06', 'B', 900, 40, 100.0)]
        with_zero = pd.DataFrame(rows, columns=experiment.COLUMNS)
        starts_later = with_zero.drop(index=1)  # B has no row on the first day
        for test in (with_zero, starts_later):
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                table = results.handle(test, until=datetime.datetime(2025, 5, 5)).set_index('measure')
                cumulative.handle(test)
            self.assertEqual(table.loc['Visitors'].tolist(), ['900', '0'])
            self.assertEqual(table.loc['Orders'].tolist(), ['30', '0'])
            self.assertEqual(table.loc['Conversion rate'].tolist(), ['3.33%', '—'])
            self.assertEqual(table.loc['Revenue per visitor', 'B'], '—')
            self.assertEqual(table.loc['Average order', 'B'], '—')
            self.assertEqual(table.loc['Uplift in conversion (95% CI)', 'B'], '—')
            self.assertEqual(table.loc['p-value', 'B'], '—')
            self.assertEqual(table.loc["Chance it's better", 'B'], '—')
            self.assertEqual(table.loc['Verdict', 'B'], 'Not enough visitors yet')
            self.assertNotIn('nan', ' '.join(table['A'].tolist() + table['B'].tolist()))
            # Once both have visitors, the verdict names the winner by the rates
            table = results.handle(test).set_index('measure')
            self.assertEqual(table.loc['Verdict', 'B'], 'No difference at 95% yet')
            self.assertEqual(table.loc['Visitors'].tolist(), ['1,800', '900'])
        # A has no visitors either way round
        swapped = with_zero.assign(variant=with_zero['variant'].map({'A': 'B', 'B': 'A'}))
        table = results.handle(swapped, until=datetime.datetime(2025, 5, 5)).set_index('measure')
        self.assertEqual(table.loc['Verdict', 'B'], 'Not enough visitors yet')
        self.assertEqual(table.loc['Uplift in conversion (95% CI)', 'B'], '—')
        self.assertTrue(math.isnan(experiment.compare(0, 0, 900, 40, 95.0)['p_value']))

    def test_day_by_day(self):
        out = cumulative.handle(self.test)
        rates = out['rates']
        self.assertEqual(list(dict.fromkeys(rates.index.get_level_values('id'))), list(experiment.VARIANTS.values()))
        last = rates.xs(experiment.VARIANTS['B'], level='id').iloc[-1]
        totals = self.test[self.test['variant'] == 'B'][['orders', 'visitors']].sum()
        self.assertAlmostEqual(last, totals['orders'] / totals['visitors'] * 100, places=3)
        p_values = out['p_values'].xs('p-value', level='id')
        self.assertEqual(len(p_values), experiment.DAYS)
        final = results.handle(self.test).set_index('measure').loc['p-value', 'B']
        self.assertEqual(f'{p_values.iloc[-1]:.4f}', final)
        self.assertEqual(set(out['p_values'].xs('Significance threshold', level='id')), {0.05})

    def test_the_plan(self):
        table = plan.handle(self.test).set_index('measure')['value']
        # 3.13% to 3.44% at 95% and 80%: about 51,000 visitors a variant
        needed = int(table['Visitors needed per variant'].replace(',', ''))
        self.assertTrue(48000 < needed < 54000, needed)
        self.assertEqual(table['Days the test ran'], '28')
        bigger = plan.handle(self.test, uplift=20.0).set_index('measure')['value']
        self.assertLess(int(bigger['Visitors needed per variant'].replace(',', '')), needed / 3)
        with self.assertRaisesRegex(ValueError, 'power'):
            plan.handle(self.test, power=40.0)


class TestCohorts(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.table = subscribers.subscribers()

    def test_the_sample_subscribers(self):
        self.assertEqual(set(self.table['channel']), set(subscribers.CHANNELS))
        self.assertEqual(self.table['signup'].nunique(), subscribers.COHORTS)
        ages = self.table['observed']
        self.assertTrue((self.table['months'] <= ages).all())
        # Still subscribed means paid every month so far
        active = self.table[self.table['active'] == 1]
        self.assertTrue((active['months'] == ages[active.index]).all())

    def test_retention(self):
        heat = retention.handle()
        self.assertEqual(len(heat), subscribers.COHORTS)
        first = self.table[self.table['signup'] == pd.Timestamp('2024-01-01', tz='UTC')]
        self.assertEqual(heat.index[0], f'2024-01 ({len(first):,})')
        heat.index = [label[:7] for label in heat.index]
        self.assertTrue((heat['month_0'] == 100).all())
        self.assertTrue(heat.loc['2025-12', 'month_1':].isna().all())  # a month old at the end
        self.assertFalse(math.isnan(heat.loc['2024-12', 'month_12']))
        self.assertAlmostEqual(heat.loc['2024-01', 'month_3'], (first['months'] > 3).mean() * 100, places=1)
        social = retention.handle(channel='Social')
        signups = sum(int(label[9:-1].replace(',', '')) for label in social.index)
        self.assertEqual(signups, (self.table['channel'] == 'Social').sum())
        with self.assertRaisesRegex(KeyError, 'no channel'):
            retention.handle(channel='Television')

    def test_lifetime_value(self):
        table = channels.handle().set_index('channel')
        self.assertEqual(table.index[0], subscribers.ALL)
        self.assertEqual(table.loc[subscribers.ALL, 'subscribers'], len(self.table))
        # Referred subscribers stay longest, social ones the least
        self.assertEqual(table.index[1], 'Referral')
        self.assertEqual(table.index[-1], 'Social')
        self.assertTrue((table['month_1'] >= table['month_3']).all())
        # A higher margin, or a lower discount rate, is worth more
        richer = channels.handle(margin=80.0, discount=0.0).set_index('channel')
        self.assertTrue((richer['clv'] > table['clv']).all())
        # With no churn, CLV is the margin on 60 months, discounted
        flat = [1.0] * subscribers.HORIZON
        with mock.patch.object(subscribers, 'survival', return_value=flat):
            worth = subscribers.value(self.table, 0.5, 0.0)
        self.assertAlmostEqual(worth['clv'], 0.5 * self.table['price'].mean() * 60)

    def test_curves_and_a_channel(self):
        out = curves.handle(channel='Referral', months=12)
        plans = out['x'].index.get_level_values('id')
        self.assertEqual(sorted(set(plans)), ['Basic', 'Premium'])
        premium = out['y'][plans == 'Premium'].tolist()
        basic = out['y'][plans == 'Basic'].tolist()
        self.assertEqual((premium[0], len(premium)), (100.0, 13))
        self.assertGreater(premium[12], basic[12])  # Premium keeps its subscribers longer
        detail = channel_value.handle(channel='Referral').set_index('measure')['value']
        self.assertEqual(detail['Channel'], 'Referral')
        self.assertEqual(detail['Cost of acquiring a subscriber'], '€15.00')
        clv = channels.handle().set_index('channel').loc['Referral', 'clv']
        self.assertEqual(detail['CLV at 60% margin, discounted at 10% a year'], f'€{clv:.2f}')
        self.assertEqual(channel_value.handle().set_index('measure').loc['Channel', 'value'], subscribers.ALL)
        with self.assertRaisesRegex(ValueError, 'margin'):
            channel_value.handle(margin=0.0)
