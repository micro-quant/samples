"""The bricks of the operations samples: inventory and reorder points on a made-up hardware
store's demand, and call-centre staffing by Erlang C on a made-up week of calls."""
import datetime
import math
import unittest
from statistics import NormalDist
from unittest.mock import patch

import pandas as pd

import examples.inventory.stock as stock
import examples.staffing.erlang as erlang
from examples.inventory import abc_curve, policy, simulate
from examples.staffing import by_day, day, required, sample_week

UTC = datetime.timezone.utc


def demand(units, lead=2, cost=10.0):
    '''A history of one SKU, SKU-1, selling `units` a day from 2025-01-01.'''
    return pd.DataFrame({'date': pd.date_range('2025-01-01', periods=len(units), freq='D').strftime('%Y-%m-%d'),
                         'sku': 'SKU-1', 'units': units, 'unit_cost': cost, 'lead_time_days': lead})


class TestInventory(unittest.TestCase):

    def setUp(self):
        stock._history.cache_clear()

    def test_the_sample_history(self):
        history = stock.generate()
        self.assertEqual(list(history.columns), stock.COLUMNS)
        self.assertEqual(len(history), 50 * 365)
        self.assertEqual(history['sku'].nunique(), 50)
        self.assertEqual((history['date'].min(), history['date'].max()), ('2025-01-01', '2025-12-31'))
        self.assertTrue((history['units'] >= 0).all())
        # The same history every run
        pd.testing.assert_frame_equal(history.head(500), stock.generate().head(500))

    def test_policy_classes_and_formulas(self):
        table = policy.handle(service_level=95.0)
        self.assertEqual(len(table), 50)
        self.assertTrue(table['annual_value'].is_monotonic_decreasing)
        self.assertAlmostEqual(table['value_share'].sum(), 1, places=2)
        # The classes run A, then B, then C, and A holds about 80% of the value
        self.assertEqual(''.join(dict.fromkeys(table['class'])), 'ABC')
        shares = table.groupby('class')['value_share'].sum()
        self.assertTrue(0.8 <= shares['A'] < 0.8 + table['value_share'].max())
        self.assertLess(len(table[table['class'] == 'A']), len(table) / 3)

        drill = table.set_index('sku').loc['SKU-019']
        units = stock.history().query("sku == 'SKU-019'")['units']
        z = NormalDist().inv_cdf(0.95)
        self.assertEqual(drill['safety_stock'], math.ceil(z * units.std() * math.sqrt(28)))
        self.assertEqual(drill['reorder_point'], math.ceil(units.mean() * 28 + drill['safety_stock']))
        self.assertEqual(drill['order_quantity'], round(math.sqrt(2 * units.sum() * 50 / (0.25 * 68))))
        # A higher service level holds more safety stock
        higher = policy.handle(service_level=99.0).set_index('sku')
        self.assertTrue((higher['safety_stock'] >= table.set_index('sku')['safety_stock']).all())

    def test_policy_refuses_inputs_out_of_range(self):
        with self.assertRaisesRegex(ValueError, 'service_level'):
            policy.handle(service_level=100.0)
        with self.assertRaisesRegex(ValueError, 'holding_rate'):
            policy.handle(holding_rate=0.0)
        with self.assertRaisesRegex(ValueError, 'order_cost'):
            policy.handle(order_cost=-1.0)

    def test_abc_curve(self):
        curve = abc_curve.handle()
        self.assertEqual(len(curve['x']), 50)
        classes = list(dict.fromkeys(curve['x'].index.get_level_values('id')))
        self.assertEqual(classes, ['Class A', 'Class B', 'Class C'])
        self.assertEqual((curve['x'].iloc[0], curve['x'].iloc[-1]), (2.0, 100.0))
        self.assertTrue(curve['y'].is_monotonic_increasing)
        self.assertAlmostEqual(curve['y'].iloc[-1], 100.0)
        stamps = curve['x'].index.get_level_values('timestamp')
        self.assertTrue((stamps == curve['y'].index.get_level_values('timestamp')).all())

    def test_simulate_the_selected_product(self):
        out = simulate.handle(sku='SKU-019')
        self.assertEqual(sorted(set(out['stock'].index.get_level_values('id'))),
                         ['Cordless drill 18 V on hand', 'Reorder point', 'Safety stock'])
        on_hand = out['stock'].xs('Cordless drill 18 V on hand', level='id')
        self.assertEqual(len(on_hand), 365)
        self.assertTrue((on_hand >= 0).all())
        summary = out['summary'].set_index('measure')['value']
        self.assertTrue(0 < summary['Fill rate (%)'] <= 100)
        # The drill sells most before Christmas, which the year's average policy doesn't cover
        self.assertGreater(summary['Days out of stock'], 0)
        self.assertEqual(summary['Cycle service level targeted (%)'], 95)
        self.assertLess(summary['Cycle service level achieved (%)'], 95)
        # Nothing selected: the product of highest annual value
        top = policy.handle()['product'].iloc[0]
        self.assertIn(f'{top} on hand', set(simulate.handle()['stock'].index.get_level_values('id')))
        with self.assertRaisesRegex(ValueError, 'no SKU'):
            simulate.handle(sku='SKU-999')

    def test_simulate_steady_and_short_demand(self):
        with patch.object(stock.read_csv, 'handle', return_value=demand([10] * 30)):
            out = simulate.handle('steady.csv', service_level=95.0, holding_rate=20.0, order_cost=10.0)
        summary = out['summary'].set_index('measure')['value']
        # No variance, so no safety stock, and the reorder point covers the lead time exactly
        self.assertEqual((summary['Safety stock (units)'], summary['Reorder point (units)']), (0.0, 20.0))
        self.assertEqual((summary['Fill rate (%)'], summary['Days out of stock']), (100.0, 0.0))
        quantity = summary['Order quantity, the EOQ (units)']
        self.assertEqual(quantity, round(math.sqrt(2 * 300 * 365 / 30 * 10 / (0.2 * 10))))
        on_hand = out['stock'].xs('SKU-1 on hand', level='id')
        self.assertEqual(on_hand.iloc[0], 20 + quantity - 10)

        # A day of 500 units empties the stock, with no safety stock at a service level of 50%
        units = [10] * 30
        units[10] = 500
        with patch.object(stock.read_csv, 'handle', return_value=demand(units)):
            out = simulate.handle('spike.csv', service_level=50.0, order_cost=1.0)
        summary = out['summary'].set_index('measure')['value']
        self.assertEqual(summary['Safety stock (units)'], 0.0)
        self.assertLess(summary['Fill rate (%)'], 100)
        self.assertGreaterEqual(summary['Days out of stock'], 1)

    def test_simulate_a_lead_time_of_0_days(self):
        # An order with no lead time arrives in time, as one of 1 day does, rather than never
        sample = stock.generate()
        summaries = {}
        for lead in (0, 1, None):
            with patch.object(stock.read_csv, 'handle', return_value=sample.assign(lead_time_days=lead)):
                out = simulate.handle('leads.csv', sku='SKU-019')
            stock._history.cache_clear()
            summaries[lead] = out['summary'].set_index('measure')['value']
        same_day, next_day, blank = summaries[0], summaries[1], summaries[None]
        self.assertEqual(same_day['Lead time (days)'], 0.0)
        self.assertGreater(same_day['Orders placed'], 1)
        self.assertGreaterEqual(same_day['Orders placed'], next_day['Orders placed'] - 2)
        self.assertGreater(same_day['Fill rate (%)'], 99)
        self.assertLessEqual(same_day['Days out of stock'], next_day['Days out of stock'] + 2)
        # A blank lead time counts as 0 days
        pd.testing.assert_series_equal(blank, same_day)

        with patch.object(stock.read_csv, 'handle', return_value=demand([10] * 30, lead=0)):
            out = simulate.handle('steady.csv', service_level=95.0)
        summary = out['summary'].set_index('measure')['value']
        # The reorder point covers the next day's demand
        self.assertEqual((summary['Reorder point (units)'], summary['Fill rate (%)']), (10.0, 100.0))
        self.assertEqual(summary['Days out of stock'], 0.0)

    def test_a_history_from_a_file(self):
        with patch.object(stock.read_csv, 'handle', return_value=demand([1, 2, 3])) as read:
            table = policy.handle('mine.csv')
        read.assert_called_once_with('mine.csv')
        self.assertEqual(table.loc[0, ['sku', 'product', 'class']].tolist(), ['SKU-1', 'SKU-1', 'A'])
        with patch.object(stock.read_csv, 'handle', return_value=pd.DataFrame({'date': ['2025-01-01']})):
            with self.assertRaisesRegex(KeyError, 'no column'):
                policy.handle('other.csv')


def erlang_c_by_sum(agents, erlangs):
    '''Erlang C from its definition, for the test.'''
    top = erlangs ** agents / math.factorial(agents) * agents / (agents - erlangs)
    return top / (sum(erlangs ** k / math.factorial(k) for k in range(agents)) + top)


class TestStaffing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.week = sample_week.handle()

    def test_erlang_c(self):
        for agents, erlangs in [(11, 10.0), (12, 10.0), (30, 25.5), (5, 0.5)]:
            self.assertAlmostEqual(erlang.erlang_c(agents, erlangs), erlang_c_by_sum(agents, erlangs), places=10)
        self.assertEqual(erlang.erlang_c(10, 10.0), 1.0)
        self.assertEqual(erlang.erlang_c(3, 0.0), 0.0)
        # The textbook case: 10 Erlangs, 180 s calls, 20 s to answer
        needed = erlang.needed(10.0, 180, 20, 80)
        self.assertGreaterEqual(erlang.service(needed, 10.0, 180, 20)[0], 80)
        self.assertLess(erlang.service(needed - 1, 10.0, 180, 20)[0], 80)
        self.assertEqual(erlang.service(10, 10.0, 180, 20), (0.0, math.inf, 100.0))

    def test_the_sample_week(self):
        self.assertEqual(list(self.week.columns), erlang.COLUMNS)
        self.assertEqual(len(self.week), 7 * 24)
        times = self.week['timestamp']
        self.assertEqual((times.min(), times.max()), (pd.Timestamp('2025-06-02 08:00', tz='UTC'),
                                                      pd.Timestamp('2025-06-08 19:30', tz='UTC')))
        calls = self.week.groupby(times.dt.weekday)['calls'].sum()
        self.assertEqual(calls.idxmax(), 0)  # Monday
        self.assertEqual(calls.idxmin(), 6)  # Sunday
        pd.testing.assert_frame_equal(self.week, sample_week.handle())

    def test_required_against_the_roster(self):
        out = required.handle(self.week)
        agents = out['agents'].unstack('id')
        self.assertEqual(list(agents.columns), ['Required', 'Rostered'])
        # Every half hour of the week, with 0 agents while the centre is closed
        self.assertEqual(len(agents), 6 * 48 + 24)
        closed = agents.index.hour.isin([20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue((agents[closed] == 0).all().all())
        agents = agents[~closed]
        self.assertEqual(agents['Rostered'].tolist(), self.week['rostered'].astype(float).tolist())
        first = self.week.iloc[0]
        on_phones = erlang.needed(first['calls'] * 300 / 1800, 300, 20, 80)
        self.assertEqual(agents['Required'].iloc[0], math.ceil(on_phones / 0.7))
        levels = out['service_level'].unstack('id')
        self.assertTrue((levels['Target'] == 80).all())
        self.assertTrue(((levels['With the roster'] >= 0) & (levels['With the roster'] <= 100)).all())
        # Where the roster has the agents required, it meets the target
        enough = agents['Rostered'] >= agents['Required']
        self.assertTrue((levels['With the roster'][enough] >= 80 - 1e-9).all())
        # More shrinkage needs more agents on the roster
        more = required.handle(self.week, shrinkage=40.0)['agents'].unstack('id')['Required']
        self.assertTrue((more.loc[agents.index] >= agents['Required']).all())
        with self.assertRaisesRegex(ValueError, 'aht'):
            required.handle(self.week, aht=0.0)
        with self.assertRaisesRegex(ValueError, 'service_level'):
            required.handle(self.week, service_level=100.0)
        with self.assertRaisesRegex(ValueError, 'shrinkage'):
            required.handle(self.week, shrinkage=100.0)
        with self.assertRaisesRegex(KeyError, 'no column'):
            required.handle(self.week.drop(columns='rostered'))

    def test_the_selected_day(self):
        monday = day.handle(self.week)
        self.assertEqual(len(monday), 24)
        self.assertEqual((monday['time'].iloc[0], monday['time'].iloc[-1]), ('Mon 08:00', 'Mon 19:30'))
        self.assertEqual(monday['calls'].sum(), self.week['calls'].iloc[:24].sum())
        self.assertEqual((monday['gap'] == monday['rostered'] - monday['required']).all(), True)
        # Short of agents on the phones, the queue grows: no call answered in time, and no average
        swamped = monday[monday['service_level'] == 0]
        self.assertGreater(len(swamped), 0)
        self.assertEqual(set(swamped['average_wait']), {'queue grows'})
        self.assertEqual(monday['average_wait'].iloc[0], '11.3 s')
        saturday = day.handle(self.week, datetime.datetime(2025, 6, 7, 15, 10, tzinfo=UTC))
        self.assertEqual(saturday['calls'].sum(), self.week['calls'].iloc[5 * 24:6 * 24].sum())
        self.assertEqual(len(day.handle(self.week, datetime.datetime(2025, 7, 1))), 0)

    def test_by_day(self):
        days = by_day.handle(self.week)
        self.assertEqual(list(days['day']), ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
        self.assertEqual(days['calls'].sum(), self.week['calls'].sum())
        self.assertEqual(days['rostered_hours'].iloc[0], self.week['rostered'].iloc[:24].sum() / 2)
        # Monday has more agent hours rostered than required, but at the wrong times
        monday = days.iloc[0]
        self.assertGreater(monday['rostered_hours'], monday['required_hours'])
        self.assertLess(monday['service_level'], 0.8)
        agents = required.handle(self.week)['agents'].unstack('id')
        self.assertEqual(days['short_intervals'].sum(), (agents['Rostered'] < agents['Required']).sum())
