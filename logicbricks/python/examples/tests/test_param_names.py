"""Bricks whose parameter names a column or a frequency the input doesn't have say which parameter is wrong and
what the input has, instead of giving pandas' bare KeyError or its parser's message."""
import unittest

import pandas as pd

from examples.performance import aggregate_returns
from examples.pms import trades_to_ts
from examples.utils.df import convert_to_ts


class TestParamNames(unittest.TestCase):

    def test_trades_to_ts_names_the_missing_column(self):
        fixtures = trades_to_ts.input_fixtures
        with self.assertRaisesRegex(LookupError, r"^trades_to_ts: val_col is 'qtty', which is not a column of df; "
                                                 r"its columns are 'time', 'fund', .*'qty', 'position_after_trade'\.$"):
            trades_to_ts.handle(fixtures['df'], 'qtty')
        with self.assertRaisesRegex(LookupError, r"^trades_to_ts: df has no 'direction' column; it needs"):
            trades_to_ts.handle(fixtures['df'].drop(columns='direction'), 'qty')

    def test_convert_to_ts_names_the_missing_column(self):
        fixtures = convert_to_ts.input_fixtures
        df = fixtures['df']
        with self.assertRaisesRegex(LookupError, r"^convert_to_ts: ts_col is 'dat', which is neither a column nor an "
                                                 r"index level of df; its columns are 'date', 'AAPL', 'MSFT'\.$"):
            convert_to_ts.handle(df, 'dat', ['AAPL'])
        with self.assertRaisesRegex(LookupError, r"its columns are 'AAPL', 'MSFT', and its index levels 'date'\.$"):
            convert_to_ts.handle(df.set_index('date'), 'day', ['AAPL'])
        self.assertEqual(len(convert_to_ts.handle(df.set_index('date'), 'date', ['AAPL'])), 3)
        with self.assertRaisesRegex(LookupError, r"^convert_to_ts: val_cols names 'GOOG', which df has no column of"):
            convert_to_ts.handle(df, 'date', ['AAPL', 'GOOG'])

    def test_aggregate_returns_lists_the_frequencies(self):
        returns = aggregate_returns.input_fixtures['returns']
        with self.assertRaisesRegex(ValueError, r"^aggregate_returns: freq is 'monthly'; give a pandas frequency alias "
                                                r"such as 'ME' \(months\), 'QE' \(quarters\), 'YE' \(years\), "
                                                r"'W' \(weeks\) or '3D' \(three days\)\.$"):
            aggregate_returns.handle(returns, 'monthly')
        for freq in ('ME', 'M', 'QE', 'W', '3D'):
            with self.subTest(freq=freq):
                self.assertIsInstance(aggregate_returns.handle(returns, freq), pd.Series)


if __name__ == '__main__':
    unittest.main()
