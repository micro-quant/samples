"""The ta and performance bricks, and the seeds, refuse a window, a period or a seed that can't work, naming
the brick and the parameter, instead of failing inside pandas or ta, or giving an empty or wrong line."""
import importlib
import os
import traceback
import unittest
import warnings

import examples

ROOT = os.path.dirname(os.path.abspath(examples.__file__))

# Each brick, its parameter, and the least value it takes
LEAST = [
    ('ta.avg_directional_movement', 'window', 2),
    ('ta.avg_true_range', 'window', 1),
    ('ta.exponential_moving_avg', 'window', 1),
    ('ta.force_index', 'window', 1),
    ('ta.macd', 'window_slow', 1),
    ('ta.macd', 'window_fast', 1),
    ('ta.macd', 'window_sign', 1),
    ('ta.money_flow_index', 'window', 1),
    ('ta.ohlc_with_bollinger_bands', 'window', 2),
    ('ta.ohlc_with_bollinger_bands', 'window_dev', 0),
    ('ta.rate_of_change', 'window', 1),
    ('ta.relative_strength_index', 'window', 1),
    ('ta.simple_moving_avg', 'window', 1),
    ('ta.stochastic_rsi', 'window', 2),
    ('ta.true_strength_index', 'window_slow', 1),
    ('ta.true_strength_index', 'window_fast', 1),
    ('ta.ulcer_index', 'window', 2),
    ('performance.rolling_sharpe', 'rolling_period', 2),
    ('performance.rolling_sharpe', 'periods_per_year', 1),
    ('performance.rolling_sortino', 'rolling_period', 2),
    ('performance.rolling_sortino', 'periods_per_year', 1),
    ('performance.rolling_volatility', 'rolling_period', 2),
    ('performance.rolling_volatility', 'periods_per_year', 1),
    ('performance.rolling_beta', 'rolling_period', 2),
    ('feeds.mock.sector_prices', 'seed', 0),
    ('regression.split', 'seed', 0),
]


def run(name, **params):
    module = importlib.import_module('examples.' + name)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return module.handle(**dict(module.input_fixtures, **params))


class TestWindowChecks(unittest.TestCase):

    def test_each_brick_names_the_parameter_below_its_least(self):
        for name, param, least in LEAST:
            for value in sorted(v for v in {least - 1, 0, -1} if v < least):
                with self.subTest(brick=name, param=param, value=value):
                    try:
                        run(name, **{param: value})
                        self.fail('no error')
                    except ValueError as e:
                        where = traceback.extract_tb(e.__traceback__)[-1].filename
                        message = str(e)
                    self.assertTrue(os.path.abspath(where).startswith(ROOT + os.sep), f'raised in {where}: {message}')
                    self.assertTrue(message.startswith(name.rsplit('.', 1)[-1] + ':') or
                                    message.startswith(name + ':'), message)
                    self.assertIn(f'{param} is {value};', message)

    def test_each_brick_runs_with_its_least(self):
        for name, param, least in LEAST:
            with self.subTest(brick=name, param=param):
                result = run(name, **{param: least})
                self.assertIsNotNone(result)

    def test_the_messages(self):
        with self.assertRaisesRegex(ValueError, r'^ta\.macd: window_fast is 0; give 1 or more bars\.$'):
            run('ta.macd', window_fast=0)
        with self.assertRaisesRegex(ValueError, r'^ta\.ulcer_index: window is 1; give 2 or more bars\.$'):
            run('ta.ulcer_index', window=1)
        with self.assertRaisesRegex(ValueError, r'^performance\.rolling_sharpe: periods_per_year is 0; give 1 or more'):
            run('performance.rolling_sharpe', periods_per_year=0)
        with self.assertRaisesRegex(ValueError, r'^ta\.ohlc_with_bollinger_bands: window_dev is -1; give 0 or more'):
            run('ta.ohlc_with_bollinger_bands', window_dev=-1)


if __name__ == '__main__':
    unittest.main()
