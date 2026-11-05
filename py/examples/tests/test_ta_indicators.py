import inspect
import unittest

import numpy as np
import pandas as pd
from ta.trend import macd
from ta.volatility import bollinger_hband, bollinger_lband

from examples.ta.demark_indicator import td_setup_count
from .test_ta_per_ticker import BRICKS, brick, prices, worker_ts

# Leading NaN bars of each output with the default parameters, as the docstrings state. The key None is the
# indicator of a brick indexed by (timestamp, id); other keys are the fields a brick adds next to its input fields.
WARM_UP = {
    'avg_directional_movement': ({}, {None: 27}),
    'avg_true_range': ({}, {None: 13}),
    'demark_indicator': ({}, {None: 4}),
    'exponential_moving_avg': ({}, {'EMA': 11}),
    'force_index': ({}, {None: 13}),
    'macd': ({}, {'MACD': 25, 'MACD Signal': 33, 'MACD Histogram': 33}),
    'money_flow_index': ({}, {None: 13}),
    'ohlc_with_bollinger_bands': ({}, {'BB High': 19, 'BB Low': 19, 'BB Middle': 19}),
    'on_balance_volume': ({}, {None: 0}),
    'rate_of_change': ({}, {None: 12}),
    'relative_strength_index': ({}, {None: 13}),
    'simple_moving_avg': ({}, {'SMA': 11}),
    'stochastic_rsi': ({}, {None: 26}),
    'true_strength_index': ({}, {None: 37}),
    'ulcer_index': ({}, {None: 13}),
    'volume_price_trend': ({}, {None: 1}),
}
# The same with other parameters, to check the docstrings' formulas
WARM_UP_CUSTOM = {
    'avg_directional_movement': ({'window': 5}, {None: 9}),
    'avg_true_range': ({'window': 5}, {None: 4}),
    'exponential_moving_avg': ({'window': 5}, {'EMA': 4}),
    'force_index': ({'window': 5}, {None: 5}),
    'macd': ({'window_slow': 10, 'window_fast': 4, 'window_sign': 3},
             {'MACD': 9, 'MACD Signal': 11, 'MACD Histogram': 11}),
    'money_flow_index': ({'window': 5}, {None: 4}),
    'ohlc_with_bollinger_bands': ({'window': 5, 'window_dev': 1.5}, {'BB High': 4, 'BB Low': 4, 'BB Middle': 4}),
    'rate_of_change': ({'window': 5}, {None: 5}),
    'relative_strength_index': ({'window': 5}, {None: 4}),
    'simple_moving_avg': ({'window': 5}, {'SMA': 4}),
    'stochastic_rsi': ({'window': 5}, {None: 8}),
    'true_strength_index': ({'window_slow': 6, 'window_fast': 3}, {None: 8}),
    'ulcer_index': ({'window': 5}, {None: 4}),
}


def values_of(result, ticker, field):
    """One ticker's indicator (field None) or added field from a ta brick's result, indexed by timestamp."""
    return result.xs(ticker if field is None else f'{ticker}.{field}', level='id')


def leading_nans(values):
    return int(values.isna().cummin().sum())


def reference_td_setup(close):
    """An independent TD setup count: +n for the n-th close in a row above the close 4 bars earlier, -n below it,
    restarting after 9."""
    buy = sell = 0
    counts = []
    for i in range(len(close)):
        if i >= 4 and close[i] < close[i - 4]:
            buy, sell = (buy % 9 + 1 if buy < 9 else 1), 0
        elif i >= 4 and close[i] > close[i - 4]:
            sell, buy = (sell % 9 + 1 if sell < 9 else 1), 0
        else:
            buy = sell = 0
        counts.append(sell - buy if i >= 4 else np.nan)
    return np.array(counts)


class TestTAIndicators(unittest.TestCase):

    def setUp(self):
        # VOD.L has a dot in its ticker; CCC is ragged; DDD and EEE are shorter than some warm-ups
        self.frames = {
            'AAA': prices(1, 120),
            'VOD.L': prices(2, 120),
            'CCC': prices(3, 80, start='2024-02-26'),
            'DDD': prices(4, 20, start='2024-05-20'),
            'EEE': prices(5, 3, start='2024-06-10'),
        }
        self.ts = worker_ts(self.frames)

    def test_docstrings(self):
        for name in BRICKS:
            with self.subTest(brick=name):
                handle = brick(name).handle
                doc = inspect.getdoc(handle)
                self.assertTrue(doc)
                for section in ('Args:', 'Returns:', 'Needs the field', 'indexed by (timestamp, '):
                    self.assertIn(section, doc)
                for parameter in inspect.signature(handle).parameters:
                    self.assertIn(f'{parameter}: ', doc)

    def test_warm_up_bars_are_nan(self):
        for table in (WARM_UP, WARM_UP_CUSTOM):
            for name, (kwargs, warm_up) in table.items():
                result = brick(name).handle(self.ts, **kwargs)
                for ticker, frame in self.frames.items():
                    for field, bars in warm_up.items():
                        with self.subTest(brick=name, kwargs=kwargs, ticker=ticker, field=field):
                            values = values_of(result, ticker, field)
                            self.assertEqual(len(values), len(frame))
                            # a ticker shorter than the warm-up is NaN throughout
                            self.assertEqual(leading_nans(values), min(bars, len(frame)))
                            self.assertFalse(values.iloc[bars:].isna().any())

    def test_input_fields_are_unchanged(self):
        for name in ('exponential_moving_avg', 'macd', 'ohlc_with_bollinger_bands', 'simple_moving_avg'):
            result = brick(name).handle(self.ts)
            for ticker, frame in self.frames.items():
                for field in frame.columns:
                    with self.subTest(brick=name, ticker=ticker, field=field):
                        np.testing.assert_array_equal(values_of(result, ticker, field).to_numpy(),
                                                      frame[field].to_numpy())

    def test_no_bar_uses_later_bars(self):
        # Raising or lowering one bar must leave every earlier output as it was: a bar early on, one in the middle and
        # the last, raised and lowered in turn. Each ticker's output is its own (test_ta_per_ticker), so one will do.
        frame = self.frames['AAA']
        base = {name: brick(name).handle(worker_ts({'AAA': frame}), **kwargs) for name, kwargs in BRICKS.items()}
        for bar, factor in [(30, 1.2), (80, 0.8), (119, 1.2), (119, 0.8)]:
            changed = frame.copy()
            changed.iloc[bar] *= [factor] * 4 + [factor ** 5]  # open, high, low, close, Volume
            ts = worker_ts({'AAA': changed})
            stamp = changed.index[bar]
            for name, kwargs in BRICKS.items():
                with self.subTest(brick=name, bar=bar, factor=factor):
                    result = brick(name).handle(ts, **kwargs)
                    earlier = result.index.get_level_values('timestamp') < stamp
                    self.assertGreater(earlier.sum(), 0)
                    before = base[name][base[name].index.get_level_values('timestamp') < stamp]
                    pd.testing.assert_series_equal(result[earlier], before)

    def test_demark_matches_a_td_setup_count(self):
        result = brick('demark_indicator').handle(self.ts)
        for ticker, frame in self.frames.items():
            with self.subTest(ticker=ticker):
                values = values_of(result, ticker, None)
                self.assertEqual(len(values), len(frame))
                np.testing.assert_array_equal(values.to_numpy(), reference_td_setup(frame['close'].to_numpy()))

    def test_demark_counts(self):
        # 14 rising closes, then 13 falling ones
        close = pd.Series([float(x) for x in list(range(10, 24)) + list(range(22, 9, -1))])
        expected = [np.nan] * 4 + [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 0] + [-1, -2, -3, -4, -5, -6, -7, -8, -9, -1, -2]
        np.testing.assert_array_equal(td_setup_count(close).to_numpy(), expected)
        # a missing close is NaN, and restarts the count
        close.iloc[10] = np.nan
        counts = td_setup_count(close).to_numpy()
        np.testing.assert_array_equal(counts[4:16], [1, 2, 3, 4, 5, 6, np.nan, 1, 2, 3, np.nan, 0])

    def test_macd_signal_and_histogram(self):
        result = brick('macd').handle(self.ts)
        for ticker in ('AAA', 'VOD.L', 'CCC'):
            with self.subTest(ticker=ticker):
                close = self.frames[ticker]['close']
                line = values_of(result, ticker, 'MACD')
                # the MACD line is today's, apart from the warm-up
                today = macd(close, window_slow=26, window_fast=12, fillna=True)
                np.testing.assert_allclose(line.iloc[25:].to_numpy(), today.iloc[25:].to_numpy())
                expected_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
                expected_line.iloc[:25] = np.nan
                expected_signal = expected_line.ewm(span=9, min_periods=9, adjust=False).mean()
                np.testing.assert_allclose(line.to_numpy(), expected_line.to_numpy())
                np.testing.assert_allclose(values_of(result, ticker, 'MACD Signal').to_numpy(),
                                           expected_signal.to_numpy())
                np.testing.assert_allclose(values_of(result, ticker, 'MACD Histogram').to_numpy(),
                                           (expected_line - expected_signal).to_numpy())

    def test_bollinger_parameters(self):
        default = brick('ohlc_with_bollinger_bands').handle(self.ts)
        custom = brick('ohlc_with_bollinger_bands').handle(self.ts, window=10, window_dev=1.5)
        for ticker in ('AAA', 'VOD.L', 'CCC'):
            with self.subTest(ticker=ticker):
                close = self.frames[ticker]['close']
                # the defaults give today's bands, apart from the warm-up
                np.testing.assert_allclose(values_of(default, ticker, 'BB High').iloc[19:].to_numpy(),
                                           bollinger_hband(close, fillna=True).iloc[19:].to_numpy())
                np.testing.assert_allclose(values_of(default, ticker, 'BB Low').iloc[19:].to_numpy(),
                                           bollinger_lband(close, fillna=True).iloc[19:].to_numpy())
                middle = close.rolling(10).mean()
                deviation = close.rolling(10).std(ddof=0)
                np.testing.assert_allclose(values_of(custom, ticker, 'BB Middle').to_numpy(), middle.to_numpy())
                np.testing.assert_allclose(values_of(custom, ticker, 'BB High').to_numpy(),
                                           (middle + 1.5 * deviation).to_numpy())
                np.testing.assert_allclose(values_of(custom, ticker, 'BB Low').to_numpy(),
                                           (middle - 1.5 * deviation).to_numpy())
