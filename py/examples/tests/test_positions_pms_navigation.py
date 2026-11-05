import datetime
import inspect
import typing
import unittest

import numpy as np
import pandas as pd

from examples.navigation import df_as_nav, example_nav
from examples.pms import (filter_trades_by_position, get_daily_pnl, get_daily_pnl_within, get_pnl,
                          get_positions, get_trades, trades_to_ts)
from examples.positions import filter as positions_filter, label
from examples.utils.df import convert_to_ts, read_csv


UTC = datetime.timezone.utc


class EncodableMixin:
    def assertEncodable(self, value):
        """The checks of faasd-worker's encoder that these bricks used to fail: real
        numbers, string labels, unique indexes, and no stray 'index' column."""
        if isinstance(value, dict):
            for key, item in value.items():
                self.assertIsInstance(key, str)
                self.assertEncodable(item)
        elif isinstance(value, pd.DataFrame):
            self.assertTrue(all(isinstance(col, str) for col in value.columns), value.columns)
            self.assertNotIn('index', value.columns)
            self.assertTrue(value.index.is_unique)
        elif isinstance(value, pd.Series):
            self.assertTrue(value.index.is_unique)
        elif isinstance(value, list):
            for item in value:
                self.assertEncodable(item)
        else:
            self.assertIsInstance(value, (str, bool, int, float, np.integer, np.floating))


class TestPositionsFilter(EncodableMixin, unittest.TestCase):
    def setUp(self):
        self.raw = read_csv.handle('positions.csv')

    def test_manager_without_fund(self):
        manager = self.raw['manager'].iloc[0]
        before = self.raw.copy()
        out = positions_filter.handle(self.raw, '', manager, '', '')
        self.assertEncodable(out)
        self.assertEqual(len(out), (self.raw['manager'] == manager).sum())
        self.assertNotIn('manager', out.columns)
        self.assertIn('fund', out.columns)
        self.assertTrue(out.index.equals(pd.RangeIndex(len(out))))
        pd.testing.assert_frame_equal(self.raw, before)

    def test_every_filter(self):
        row = self.raw.iloc[0]
        out = positions_filter.handle(self.raw, row['fund'], row['manager'], row['strategy'], row['substrategy'])
        expected = ((self.raw['fund'] == row['fund']) & (self.raw['manager'] == row['manager'])
                    & (self.raw['strategy'] == row['strategy']) & (self.raw['substrategy'] == row['substrategy'])).sum()
        self.assertEqual(len(out), expected)
        self.assertEqual(list(out.columns), [c for c in self.raw.columns if c not in ('fund', 'manager', 'strategy', 'substrategy')])

    def test_no_filter(self):
        out = positions_filter.handle(self.raw, '', '', '', '')
        self.assertEqual(out.shape, self.raw.shape)

    def test_pms_positions(self):
        pos = get_positions.handle(datetime.datetime(2025, 3, 3, tzinfo=UTC))
        fund = pos.index.get_level_values('fund')[0]
        out = positions_filter.handle(pos, fund, '', '', '')
        self.assertEncodable(out)
        self.assertEqual(out.index.names, ['manager', 'strategy', 'substrategy', 'symbol'])
        self.assertEqual(len(out), (pos.index.get_level_values('fund') == fund).sum())
        self.assertEqual(out['quantity'].tolist(), pos.xs(fund, level='fund')['quantity'].tolist())

        manager = pos.index.get_level_values('manager')[0]
        substrategy = pos.index.get_level_values('substrategy')[-1]
        out = positions_filter.handle(pos, '', manager, '', substrategy)
        self.assertEncodable(out)
        self.assertEqual(out.index.names, ['fund', 'strategy', 'symbol'])
        self.assertEqual(len(out), ((pos.index.get_level_values('manager') == manager)
                                    & (pos.index.get_level_values('substrategy') == substrategy)).sum())

    def test_label(self):
        self.assertEqual(label.handle('F', 'M', '', ''), 'F / M')
        self.assertEqual(label.handle('', 'M', '', ''), 'M')
        self.assertEqual(label.handle('F', 'M', '', 'SS'), 'F / M / SS')
        self.assertEqual(label.handle('', '', '', ''), '')
        self.assertEqual(label.handle(None, 'M', 'S', None), 'M / S')


class TestPms(EncodableMixin, unittest.TestCase):
    def test_daily_pnl_weekend(self):
        out = get_daily_pnl.handle(datetime.datetime(2025, 3, 8, tzinfo=UTC), datetime.datetime(2025, 3, 9, tzinfo=UTC))
        self.assertEncodable(out)
        self.assertEqual(len(out), 0)
        self.assertEqual(list(out.columns), ['realized_pnl', 'unrealized_pnl'])
        self.assertEqual(out.index.name, 'date')

    def test_daily_pnl_running_totals(self):
        start = datetime.datetime(2025, 3, 3, 21, tzinfo=UTC)
        fund = get_pnl.handle(start).index.get_level_values('fund')[0]
        out = get_daily_pnl.handle(start, datetime.datetime(2025, 3, 9, tzinfo=UTC), fund=fund)
        self.assertEncodable(out)
        self.assertEqual(len(out), 5)   # Monday to Friday
        self.assertEqual(out.index.name, 'date')
        for n, (day, row) in enumerate(out.iterrows()):
            pnl = get_pnl.handle(start + datetime.timedelta(days=n)).xs(fund, level='fund')
            self.assertEqual(day.date(), (start + datetime.timedelta(days=n)).date())
            self.assertAlmostEqual(row['realized_pnl'], pnl['realized_pnl'].sum())
            self.assertAlmostEqual(row['unrealized_pnl'], pnl['unrealized_pnl'].sum())

    def test_daily_pnl_within_is_a_series(self):
        start, end = datetime.datetime(2025, 3, 3, tzinfo=UTC), datetime.datetime(2025, 3, 5, tzinfo=UTC)
        pnl = get_pnl.handle(start)
        funds = sorted(pnl.index.get_level_values('fund').unique())
        out = get_daily_pnl_within.handle(start, end)
        self.assertIsInstance(out, pd.Series)
        self.assertEncodable(out)
        self.assertEqual(out.index.names, ['timestamp', 'id'])
        self.assertEqual(sorted(out.index.get_level_values('id').unique()), funds)
        self.assertEqual(len(out), 3 * len(funds))
        first_day = out.xs(out.index.get_level_values('timestamp')[0], level='timestamp')
        self.assertAlmostEqual(first_day[funds[0]], pnl.xs(funds[0], level='fund')['realized_pnl'].sum())

        out = get_daily_pnl_within.handle(start, end, fund=funds[0])
        managers = sorted(pnl.xs(funds[0], level='fund').index.get_level_values('manager').unique())
        self.assertEqual(sorted(out.index.get_level_values('id').unique()), managers)

        out = get_daily_pnl_within.handle(datetime.datetime(2025, 3, 8, tzinfo=UTC), datetime.datetime(2025, 3, 9, tzinfo=UTC))
        self.assertEncodable(out)
        self.assertEqual(len(out), 0)
        self.assertEqual(out.index.names, ['timestamp', 'id'])

    def test_filter_trades_by_position(self):
        trades = get_trades.handle()
        before = trades.copy()
        fund, symbol = trades['fund'].iloc[0], trades['symbol'].iloc[0]
        out = filter_trades_by_position.handle(trades, fund=fund, symbol=symbol)
        self.assertEncodable(out)
        self.assertEqual(list(out.columns), list(trades.columns))
        self.assertEqual(len(out), ((trades['fund'] == fund) & (trades['symbol'] == symbol)).sum())
        self.assertTrue(out.index.equals(pd.RangeIndex(len(out))))
        self.assertEqual(len(filter_trades_by_position.handle(trades)), len(trades))
        pd.testing.assert_frame_equal(trades, before)

    def test_trades_to_ts(self):
        trades = filter_trades_by_position.input_fixtures['trades']
        before = trades.copy()
        out = trades_to_ts.handle(trades, 'qty')
        pd.testing.assert_frame_equal(trades, before)
        self.assertEncodable(out)
        self.assertEqual(out.index.names, ['timestamp', 'id'])
        self.assertEqual(out.tolist(), [100, -40, 25])

        signed = trades.copy()
        signed.loc[signed['direction'] == 'SELL', 'qty'] *= -1
        pd.testing.assert_series_equal(out, convert_to_ts.handle(signed, 'time', ['qty']))

    def test_docstrings_and_fixtures(self):
        for module in (filter_trades_by_position, get_daily_pnl, get_daily_pnl_within, get_pnl, get_positions,
                       get_trades, trades_to_ts):
            self.assertIn('synthetic', module.handle.__doc__, module.__name__)
            required = [p for p in inspect.signature(module.handle).parameters.values() if p.default is p.empty]
            self.assertTrue(all(p.name in getattr(module, 'input_fixtures', {}) for p in required), module.__name__)


class TestNavigation(EncodableMixin, unittest.TestCase):
    def declared(self, module):
        return set(typing.get_type_hints(typing.get_type_hints(module.handle)['return']))

    def test_example_nav_declares_its_outputs(self):
        cases = [
            pd.DataFrame({'portfolio': ['Market Movers']}),
            pd.DataFrame({'portfolio': ['Performance vs Benchmark']}),
            pd.DataFrame({'portfolio': ['Other']}),
            pd.DataFrame({'x': [1]}),
            pd.DataFrame(),
        ]
        targets = []
        for df in cases:
            out = example_nav.handle(df, 'test.mq')
            self.assertEncodable(out)
            self.assertLessEqual(set(out), self.declared(example_nav))
            targets.append(out['_target'])
        self.assertEqual(targets, ['test.mq/Market Movers', 'test.mq/Performance vs Benchmark'] + ['test.mq/Correlation Analysis'] * 3)

    def test_df_as_nav(self):
        df = pd.DataFrame({'symbol': ['AAPL', 'MSFT'], 'quantity': [100, 50]})
        out = df_as_nav.handle(df, 'test.mq', 'Detail')
        self.assertEncodable(out)
        self.assertEqual(out, {'symbol': 'AAPL', 'quantity': 100, '_target': 'test.mq/Detail'})

        out = df_as_nav.handle(df.set_index('symbol'), 'test.mq', 'Detail')
        self.assertEqual(out, {'symbol': 'AAPL', 'quantity': 100, '_target': 'test.mq/Detail'})

        self.assertEqual(df_as_nav.handle(df.iloc[0:0], 'test.mq', 'Detail'), {'_target': 'test.mq/Detail'})


if __name__ == '__main__':
    unittest.main()
